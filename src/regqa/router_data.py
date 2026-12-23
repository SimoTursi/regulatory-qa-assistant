"""Build the labelled question set for the question router (step 5a).

Each in-scope question is written by Claude Haiku from one real chunk, so it carries the topic
and document of that chunk (the label and the group used to split train/test by document).
Out-of-scope questions are handwritten in `data/router/questions_out_of_scope.csv`.

    python -m regqa.router_data generate --limit 2   # smoke run: 2 chunks per topic
    python -m regqa.router_data generate             # full run (asks for confirmation)
    python -m regqa.router_data report               # quality checks, no API calls

Why the quality checks matter: questions generated from a passage tend to reuse its words, which
makes topic classification look easier than it is with real users. The report measures that
(lexical overlap), finds near-duplicate questions (they would leak between train and test), and
flags questions too close to the answer-evaluation questions (gold_dev, unanswerable_dev), which
must stay unseen because step 5d re-runs that evaluation with the router in the loop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from regqa import generate
from regqa.evaluate import GOLD_DEV, git_commit
from regqa.evaluate_answers import UNANSWERABLE_DEV, cost_usd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.parquet"
ROUTER_DIR = PROJECT_ROOT / "data" / "router"
GENERATED = ROUTER_DIR / "questions_haiku.csv"
OUT_OF_SCOPE = ROUTER_DIR / "questions_out_of_scope.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "router"

SEED = 42
TOPICS = ("csv_di", "gcp", "gmp", "pv", "submissions")
OUT_OF_SCOPE_LABEL = "out_of_scope"
CHUNKS_PER_TOPIC = 50  # x 2 questions = about 100 questions per topic, whatever the number of docs
QUESTIONS_PER_CHUNK = 2
MIN_WORDS = 100  # shorter chunks are mostly headings, title pages or tables of contents
NEAR_DUPLICATE = 0.9  # TF-IDF cosine between two generated questions
TOO_CLOSE_TO_EVAL = 0.8  # TF-IDF cosine to an answer-evaluation question

# 1.0: first version.
# 1.1: after the 20-question smoke run of 1.0: situation questions ran long (median 41 words for a
#      15-35 limit), one question named the guideline code ("ICH Q10"), one added a procedure the
#      passage does not mention ("IND"), and two ended with the same stock phrase.
QGEN_PROMPT_VERSION = "1.1"
QGEN_SYSTEM_PROMPT = """You write realistic questions that regulatory affairs, quality assurance, \
pharmacovigilance and clinical operations specialists in the pharmaceutical industry ask a search \
assistant at work.

You receive one passage from a public guidance document. Write exactly two different questions \
that this passage answers, at least in part.

Rules:
1. Write the way a busy specialist types: use your own words, not the passage's. Do not copy \
distinctive phrases, and use synonyms or common abbreviations where natural.
2. Do not name the document, its issuer, its guideline code (such as "ICH Q10" or "Annex 11"), \
its section numbers or the word "passage". The specialist does not know which document holds the \
answer.
3. Do not add facts, procedures, regions or regulators that the passage does not mention.
4. The first question is short (at most 12 words). The second describes a work situation in one \
sentence and then asks, in 35 words at most in total.
5. Vary how questions end; do not close with phrases like "What does the guidance say?".
6. Each question must make sense on its own, in English.
"""


class GeneratedQuestion(BaseModel):
    text: str = Field(description="The question, as a specialist would type it")


class QuestionPair(BaseModel):
    questions: list[GeneratedQuestion] = Field(
        description="Exactly two questions: first short, then a work situation"
    )


STYLES = ("short", "situation")


# --- Chunk sampling ---------------------------------------------------------------------------------
def looks_like_contents(text: str) -> bool:
    """Tables of contents: many dot leaders ("....") or many lines ending with a page number."""
    return text.count("....") >= 3 or len(re.findall(r"\s\d{1,3}\s*$", text, re.M)) >= 8


def eligible_chunks(chunks: pd.DataFrame) -> pd.DataFrame:
    # The first chunk of each document is its cover page (issuer, reference number, legal basis).
    cover = chunks["chunk_id"].str.endswith("::0000")
    keep = (chunks["n_words"] >= MIN_WORDS) & ~cover & ~chunks["text"].map(looks_like_contents)
    return chunks[keep & chunks["topic"].isin(TOPICS)]


def sample_chunks(
    chunks: pd.DataFrame, per_topic: int = CHUNKS_PER_TOPIC, seed: int = SEED
) -> pd.DataFrame:
    """Same number of chunks per topic, spread evenly over the topic's documents.

    Topics have 4 to 8 documents: sampling per topic (not per document) keeps the classes
    balanced, and spreading over documents keeps every document in the grouped split.
    """
    pool = eligible_chunks(chunks)
    picked = []
    for topic in TOPICS:
        docs = sorted(pool.loc[pool["topic"] == topic, "doc_id"].unique())
        if not docs:
            continue
        # Exactly per_topic chunks: an even share per document, the remainder to documents
        # drawn at random (seeded). Rounding up instead would favour topics with many documents.
        base, extra = divmod(per_topic, len(docs))
        lucky = set(random.Random(f"{seed}-{topic}").sample(docs, extra))
        for doc in docs:
            doc_chunks = pool[pool["doc_id"] == doc]
            n = min(base + (doc in lucky), len(doc_chunks))
            if n:
                picked.append(doc_chunks.sample(n=n, random_state=seed))
    return pd.concat(picked).sort_values("chunk_id").reset_index(drop=True)


# --- Generation -------------------------------------------------------------------------------------
def build_qgen_prompt(chunk) -> str:
    # No title, issuer or section in the prompt: the model cannot leak them into the questions.
    return f"<passage>\n{chunk.text}\n</passage>"


def qgen_prompt_sha256() -> str:
    return hashlib.sha256(QGEN_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def questions_from_chunk(chunk, backend) -> list[dict]:
    """One API call -> up to two rows. A failed call gives one row with the error, no question."""
    base = {
        "label": chunk.topic,
        "doc_id": chunk.doc_id,
        "chunk_id": chunk.chunk_id,
        "source": "haiku",
        "author": "claude-haiku",
    }
    try:
        result = backend.generate(QGEN_SYSTEM_PROMPT, build_qgen_prompt(chunk), QuestionPair)
    except Exception as exc:  # network, auth, rate limit
        return [{**base, "style": "", "question": "", "error": repr(exc)}]
    usage = {
        "model": result.model,
        "request_id": result.request_id,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }
    if result.answer is None:
        return [{**base, **usage, "style": "", "question": "", "error": result.error}]
    rows = []
    for style, q in zip(STYLES, result.answer.questions, strict=False):  # extra ones are dropped
        rows.append({**base, **usage, "style": style, "question": q.text.strip(), "error": ""})
    if len(rows) < QUESTIONS_PER_CHUNK:
        rows.append({**base, **usage, "style": "", "question": "", "error": "fewer than 2"})
    return rows


def generate_questions(sample: pd.DataFrame, backend, workers: int = 4) -> pd.DataFrame:
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(lambda c: questions_from_chunk(c, backend), list(sample.itertuples()))
        for i, chunk_rows in enumerate(jobs, start=1):
            rows.extend(chunk_rows)
            print(f"  [{i}/{len(sample)}] {chunk_rows[0]['chunk_id']}")
    out = pd.DataFrame(rows)
    out.insert(0, "qid", [f"hq-{i:04d}" for i in range(1, len(out) + 1)])
    return out


def estimate_cost(n_chunks: int, model: str) -> float | None:
    # Assumed per call: ~400 tokens of rules + ~350 of passage in; ~400 out incl. thinking.
    return cost_usd(model, n_chunks * 750, n_chunks * 400)


# --- Quality checks (no API) ------------------------------------------------------------------------
_WORD = re.compile(r"[a-z][a-z0-9\-]+")


def content_words(text: str) -> set[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS}


def lexical_overlap(question: str, passage: str) -> float:
    """Share of the question's content words that also appear in its source passage."""
    words = content_words(question)
    return len(words & content_words(passage)) / len(words) if words else 0.0


def near_duplicate_pairs(texts: list[str], threshold: float = NEAR_DUPLICATE) -> list[tuple]:
    """Pairs (i, j, cosine) of questions with TF-IDF cosine >= threshold."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if len(texts) < 2:
        return []
    m = TfidfVectorizer().fit_transform(texts)
    sim = (m @ m.T).toarray()
    return [
        (i, j, round(float(sim[i, j]), 3))
        for i in range(len(texts))
        for j in range(i + 1, len(texts))
        if sim[i, j] >= threshold
    ]


def closest_to(texts: list[str], references: list[str]) -> list[float]:
    """For each text, the highest TF-IDF cosine to any reference text."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not texts or not references:
        return [0.0] * len(texts)
    vec = TfidfVectorizer().fit(texts + references)
    sim = vec.transform(texts) @ vec.transform(references).T
    return [round(float(x), 3) for x in sim.max(axis=1).toarray().ravel()]


# Codes of the documents in the corpus. A question that names one gives the router its answer
# (e.g. "Annex 11" -> csv_di), so it is dropped from the dataset; the raw file keeps it for the
# record. The prompt forbids them too, but the smoke runs showed the model still copies codes that
# appear in the passage. Terms that are not document codes stay: SmPC, E2B, MedDRA, IND, CBE.
GUIDELINE_CODE = re.compile(
    r"\b(?:ICH\s*)?(?:E6|E8|E9|E2A|E2D|Q7|Q9|Q10|M4E?)(?:\s*\(R\d\))?(?![\w(])"
    r"|\bAnnex\s*(?:11|22)\b|\bChapter\s*4\b|\b(?:21\s*CFR\s*)?Part\s*11\b"
    r"|\bGVP\b|\bModule\s*(?:VI|IX)\b",
    re.IGNORECASE,
)


def guideline_code(text: str) -> str:
    """The first corpus document code named in the text, or "" if none."""
    match = GUIDELINE_CODE.search(text)
    return match.group(0) if match else ""


def usable_generated(generated: pd.DataFrame) -> pd.DataFrame:
    """Generated rows kept for the router: call succeeded and no document code in the question."""
    ok = generated[(generated["error"] == "") & (generated["question"] != "")]
    return ok[ok["question"].map(guideline_code) == ""]


def load_dataset(
    generated: Path = GENERATED,
    out_of_scope: Path = OUT_OF_SCOPE,
    exclude_close_to_eval: bool = True,
) -> pd.DataFrame:
    """Usable questions from both files, with the columns the router needs.

    Questions too close to an answer-evaluation question are excluded by default: step 5d re-runs
    that evaluation with the router in the loop, so the router must not have trained on them.
    """
    parts = []
    if generated.exists():
        g = pd.read_csv(generated, dtype=str, keep_default_na=False)
        parts.append(usable_generated(g))
    if out_of_scope.exists():
        parts.append(pd.read_csv(out_of_scope, dtype=str, keep_default_na=False))
    cols = ["qid", "question", "label", "doc_id", "source"]
    if not parts:
        return pd.DataFrame(columns=cols)
    data = pd.concat([p[cols] for p in parts], ignore_index=True)
    if exclude_close_to_eval:
        closeness = closest_to(data["question"].tolist(), eval_questions())
        data = data[[c < TOO_CLOSE_TO_EVAL for c in closeness]].reset_index(drop=True)
    return data


def eval_questions() -> list[str]:
    qs = []
    for path in (GOLD_DEV, UNANSWERABLE_DEV):
        if path.exists():
            qs += pd.read_csv(path)["question"].tolist()
    return qs


def gold_overlap_reference(chunks: pd.DataFrame, gold_path: Path = GOLD_DEV) -> float | None:
    """Median overlap of the gold dev questions with their evidence chunk: a reference point."""
    from regqa.evaluate import is_relevant, load_gold

    if not gold_path.exists():
        return None
    values = []
    for q in load_gold(gold_path).itertuples():
        texts = chunks.loc[chunks["doc_id"] == q.doc_id, "text"]
        hits = [t for t in texts if is_relevant(q.doc_id, t, q.doc_id, q.evidence)]
        if hits:
            values.append(max(lexical_overlap(q.question, t) for t in hits))
    return round(float(pd.Series(values).median()), 3) if values else None


def quality_report(generated: pd.DataFrame, chunks: pd.DataFrame, dataset: pd.DataFrame) -> dict:
    ok = generated[(generated["error"] == "") & (generated["question"] != "")].copy()
    text_of = dict(zip(chunks["chunk_id"], chunks["text"], strict=True))
    ok["overlap"] = [
        lexical_overlap(q, text_of.get(c, ""))
        for q, c in zip(ok["question"], ok["chunk_id"], strict=True)
    ]
    dups = near_duplicate_pairs(dataset["question"].tolist())
    qids = dataset["qid"].tolist()
    closeness = closest_to(dataset["question"].tolist(), eval_questions())
    too_close = [
        {"qid": qid, "cosine": c}
        for qid, c in zip(qids, closeness, strict=True)
        if c >= TOO_CLOSE_TO_EVAL
    ]
    return {
        "n_calls_failed": int(generated.loc[generated["error"] != "", "chunk_id"].nunique()),
        "n_questions": int(len(dataset)),
        "dropped_guideline_code": [
            {"qid": q, "code": guideline_code(text)}
            for q, text in zip(ok["qid"], ok["question"], strict=True)
            if guideline_code(text)
        ],
        "by_label": dataset["label"].value_counts().sort_index().to_dict(),
        "docs_by_label": dataset.groupby("label")["doc_id"].nunique().to_dict(),
        "by_doc": dataset["doc_id"].value_counts().sort_index().to_dict(),
        "overlap_median": round(float(ok["overlap"].median()), 3) if len(ok) else None,
        "overlap_by_style": ok.groupby("style")["overlap"].median().round(3).to_dict(),
        "overlap_gold_dev_reference": gold_overlap_reference(chunks),
        "overlap_by_question": dict(zip(ok["qid"], ok["overlap"].round(3), strict=True)),
        "share_overlap_over_0_8": round(float((ok["overlap"] > 0.8).mean()), 3)
        if len(ok)
        else None,
        "near_duplicates": [{"a": qids[i], "b": qids[j], "cosine": s} for i, j, s in dups],
        "too_close_to_eval": too_close,
        "words_median": float(dataset["question"].str.split().str.len().median()),
    }


def report_markdown(r: dict, meta: dict, figures: list[str] | None = None) -> str:
    lines = [
        "# Router question set · quality report",
        "",
        *[f"{f}\n" for f in (figures or [])],
        f"Generated questions: `{meta['generated']}` · out-of-scope: `{meta['out_of_scope']}` · "
        f"commit `{meta['git_commit']}`.",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Usable questions (after both filters) | "
        f"{r['n_questions'] - len(r['too_close_to_eval'])} |",
        f"| Dropped: question names a corpus document code | {len(r['dropped_guideline_code'])} |",
        f"| Failed generation calls | {r['n_calls_failed']} |",
        f"| Median question length (words) | {r['words_median']:.0f} |",
        f"| Median lexical overlap with source passage | {r['overlap_median']} |",
        f"| Same measure on the gold dev questions (reference) | "
        f"{r['overlap_gold_dev_reference']} |",
        f"| Questions with overlap > 0.8 | {r['share_overlap_over_0_8']} |",
        f"| Near-duplicate pairs (cosine >= {NEAR_DUPLICATE}) | {len(r['near_duplicates'])} |",
        f"| Dropped: too close to an evaluation question (cosine >= {TOO_CLOSE_TO_EVAL}) | "
        f"{len(r['too_close_to_eval'])} |",
        "",
        "Lexical overlap = share of a question's content words that also appear in the passage it "
        "was written from (1.0 = every word copied). High overlap makes the router's job "
        "unrealistically easy.",
        "",
        "| Label | Questions | Documents |",
        "|---|---|---|",
    ]
    for label, n in r["by_label"].items():
        lines.append(f"| {label} | {n} | {r['docs_by_label'].get(label, 0)} |")
    lines += ["", f"Overlap by style (median): {r['overlap_by_style']}"]
    for key, title in (
        ("dropped_guideline_code", "Dropped for a document code"),
        ("near_duplicates", "Near-duplicates"),
        ("too_close_to_eval", "Dropped as too close to an evaluation question"),
    ):
        if r[key]:
            lines += ["", f"{title}: " + ", ".join(json.dumps(x) for x in r[key][:20])]
    return "\n".join(lines) + "\n"


def smoke_listing(generated: pd.DataFrame, chunks: pd.DataFrame, width: int = 100) -> str:
    """Readable list for a smoke run: one block per chunk, wrapped questions, words and overlap."""
    import textwrap

    text_of = dict(zip(chunks["chunk_id"], chunks["text"], strict=True))
    lines = []
    for chunk_id, rows in generated.groupby("chunk_id", sort=False):
        lines += ["", f"[{rows['label'].iloc[0]}] {chunk_id}"]
        for r in rows.itertuples():
            if r.error:
                lines.append(f"  ERROR: {r.error}")
                continue
            words = len(r.question.split())
            overlap = lexical_overlap(r.question, text_of.get(chunk_id, ""))
            head = f"  {r.style:<9} ({words} words, overlap {overlap:.2f}) "
            body = textwrap.wrap(r.question, width=width - len(head))
            lines.append(head + body[0])
            lines += [" " * len(head) + b for b in body[1:]]
    return "\n".join(lines)


# --- CLI --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Labelled questions for the router.")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write questions with the LLM (API calls)")
    g.add_argument("--limit", type=int, default=0, help="chunks per topic (smoke run)")
    g.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    g.add_argument("--force", action="store_true", help="overwrite an existing file")
    sub.add_parser("report", help="quality checks on the question set (no API calls)")
    args = parser.parse_args(argv)

    chunks = pd.read_parquet(CHUNKS)
    smoke = args.command == "generate" and args.limit > 0
    # Smoke files are cheap and kept per prompt version, so prompt changes can be compared.
    smoke_name = f"questions_haiku_smoke_p{QGEN_PROMPT_VERSION}.csv"
    generated_path = GENERATED.with_name(smoke_name) if smoke else GENERATED

    if args.command == "generate":
        if not smoke and generated_path.exists() and not args.force:
            print(f"{generated_path} exists: not regenerated (use --force to pay for a new run).")
            return 1
        sample = sample_chunks(chunks, per_topic=args.limit or CHUNKS_PER_TOPIC)
        backend = generate.AnthropicBackend(effort="low", max_tokens=2000)
        est = estimate_cost(len(sample), backend.model)
        est_txt = "unknown" if est is None else f"about ${est:.2f} at assumed prices"
        print(f"{len(sample)} chunks -> {len(sample) * QUESTIONS_PER_CHUNK} questions, {est_txt}.")
        if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
            print("Stopped, nothing sent.")
            return 1
        out = generate_questions(sample, backend)
        ROUTER_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(generated_path, index=False)
        spent = cost_usd(
            backend.model,
            int(pd.to_numeric(out.get("input_tokens"), errors="coerce").fillna(0).sum()),
            int(pd.to_numeric(out.get("output_tokens"), errors="coerce").fillna(0).sum()),
        )
        meta = {
            "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": git_commit(),
            "model": backend.model,
            "settings": backend.settings,
            "prompt_version": QGEN_PROMPT_VERSION,
            "prompt_sha256": qgen_prompt_sha256(),
            "seed": SEED,
            "chunks_per_topic": args.limit or CHUNKS_PER_TOPIC,
            "n_chunks": len(sample),
            "cost_usd_assumed_prices": None if spent is None else round(spent, 4),
        }
        generated_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), "utf-8")
        failed = out.loc[out["error"] != "", "chunk_id"].nunique()
        print(
            f"Wrote {generated_path} ({(out['error'] == '').sum()} questions, "
            f"{failed} failed calls, cost {meta['cost_usd_assumed_prices']} $)."
        )
        if smoke:
            print(smoke_listing(out, chunks))
            return 0

    if not GENERATED.exists():
        print(f"{GENERATED} not found: run `make router-data` first.")
        return 1
    generated = pd.read_csv(GENERATED, dtype=str, keep_default_na=False)
    # The report sees the set before the closeness filter, so it can list what that filter drops.
    dataset = load_dataset(exclude_close_to_eval=False)
    r = quality_report(generated, chunks, dataset)
    meta = {
        "generated": GENERATED.relative_to(PROJECT_ROOT).as_posix(),
        "out_of_scope": OUT_OF_SCOPE.relative_to(PROJECT_ROOT).as_posix(),
        "git_commit": git_commit(),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "dataset_report.json").write_text(json.dumps(r, indent=2), "utf-8")
    from regqa import plots, router_plots

    figs = router_plots.make_dataset_figures(r)
    alts = ["Questions per label", "Lexical overlap of generated questions"]
    images = [plots.md_image(f, REPORT_DIR, a) for f, a in zip(figs, alts, strict=True)]
    md = report_markdown(r, meta, images)
    (REPORT_DIR / "dataset_report.md").write_text(md, "utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
