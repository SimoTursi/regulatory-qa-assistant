"""Generate the questions that measure the search.

Usage:
    python -m regqa.measure.question_generator      # API calls: shows the cost and asks first

An LLM writes two questions from each of about 250 real passages, so the right
passage of every question is known.

Two filters keep the test honest: questions that name a guideline (it would make the search too easy)
and questions almost identical to one used to evaluate the answers are left out.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from regqa.answer import generate
from regqa.common import PROJECT_ROOT, git_commit
from regqa.measure.evaluate import GOLD_DEV
from regqa.measure.evaluate_answers import UNANSWERABLE_DEV, cost_usd

CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.parquet"
GENERATED = PROJECT_ROOT / "data" / "eval" / "generated_questions.csv"

SEED = 42
TOPICS = ("csv_di", "gcp", "gmp", "pv", "submissions")
CHUNKS_PER_TOPIC = 50  # x 2 questions = about 100 questions per topic, whatever the number of docs
QUESTIONS_PER_CHUNK = 2
MIN_WORDS = 100  # shorter chunks are mostly headings, title pages or tables of contents
TOO_CLOSE_TO_EVAL = 0.8  # TF-IDF cosine to an answer-evaluation question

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

    Topics have 4 to 8 documents: sampling per topic keeps the topics balanced, and spreading over
    documents means that every document is tested.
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


# --- Filters (no API) ------------------------------------------------------------------------
def closest_to(texts: list[str], references: list[str]) -> list[float]:
    """For each text, the highest TF-IDF cosine to any reference text."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not texts or not references:
        return [0.0] * len(texts)
    vec = TfidfVectorizer().fit(texts + references)
    sim = vec.transform(texts) @ vec.transform(references).T
    return [round(float(x), 3) for x in sim.max(axis=1).toarray().ravel()]


# Codes of the documents in the corpus. A question that names one tells the search where to look,
# so it is left out; the raw file keeps it for the record. The prompt forbids them too, but the model still copies codes that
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


def usable_questions(path: Path = GENERATED) -> pd.DataFrame:
    """The generated questions that pass the filters: no failed call, no document code, and not
    almost identical to a question used to evaluate the answers."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    ok = raw[(raw["error"] == "") & (raw["question"] != "")]
    ok = ok[ok["question"].map(guideline_code) == ""]
    closeness = closest_to(ok["question"].tolist(), eval_questions())
    return ok[[c < TOO_CLOSE_TO_EVAL for c in closeness]].reset_index(drop=True)


def eval_questions() -> list[str]:
    qs = []
    for path in (GOLD_DEV, UNANSWERABLE_DEV):
        if path.exists():
            qs += pd.read_csv(path)["question"].tolist()
    return qs


# --- Run -------------------------------------------------------------------------------------------
def main() -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    if GENERATED.exists():
        print(f"{GENERATED.name} already exists: delete it first to pay for a new run.")
        return 0
    sample = sample_chunks(pd.read_parquet(CHUNKS))
    backend = generate.AnthropicBackend(effort="low", max_tokens=2000)
    estimate = estimate_cost(len(sample), backend.model)
    cost = "unknown cost" if estimate is None else f"about ${estimate:.2f} at assumed prices"
    print(f"{len(sample)} passages -> {len(sample) * QUESTIONS_PER_CHUNK} questions, {cost}.")
    if input("Continue? [y/N] ").strip().lower() != "y":
        print("Stopped, nothing sent.")
        return 1
    out = generate_questions(sample, backend)
    out.to_csv(GENERATED, index=False)
    meta = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "model": backend.model,
        "settings": backend.settings,
        "prompt_version": QGEN_PROMPT_VERSION,
        "prompt_sha256": qgen_prompt_sha256(),
        "seed": SEED,
        "n_chunks": len(sample),
    }
    GENERATED.with_suffix(".json").write_text(json.dumps(meta, indent=2), "utf-8")
    print(f"Wrote {GENERATED.name}: {(out['error'] == '').sum()} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
