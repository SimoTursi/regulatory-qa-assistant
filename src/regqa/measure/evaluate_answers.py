"""Evaluate generated answers on the development questions.

Usage:
    python -m regqa.measure.evaluate_answers      # 3 repeats + baseline; shows the cost and asks first

Questions:
- answerable: data/eval/gold_dev.csv (gold document + verbatim evidence quote);
- unanswerable: data/eval/unanswerable_dev.csv (out of scope, not in the corpus, or asking for a
  decision); the expected answer is "not covered".

For each question the retrieval runs once (it is deterministic); the model is called
`repeats` times on the same passages, because the API gives no temperature control and the
answer can change between runs. Every call is written to the audit log, tagged with the run id.

Automatic measures (code only):
- answerable questions: answered / refused; whether a citation points to the gold passage;
  outcome classes that separate retrieval misses from generation misses;
- unanswerable questions: correct refusals;
- all: validation failures (invented citations, uncited statements), consistency across
  repeats, latency, tokens and estimated cost;
- baseline without retrieval: the same model answering from its own knowledge, once per question.

Whether each statement is actually supported by its passage (faithfulness) is not
measured here: the user compares each statement with its source in the app.
"""

from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from regqa.answer import audit, generate
from regqa.answer.retrieve import DEFAULT_RETRIEVER, build_retriever
from regqa.common import PROJECT_ROOT, REPORTS, git_commit, sha256_of
from regqa.measure import plots
from regqa.measure.evaluate import GOLD_DEV, is_relevant, load_gold

UNANSWERABLE_DEV = PROJECT_ROOT / "data" / "eval" / "unanswerable_dev.csv"
REPORT_DIR = REPORTS
FIGURES = REPORT_DIR / "figures"
DETAILS = REPORT_DIR / "details"  # raw results behind the report

# Assumed prices in USD per million tokens (input, output), as listed by Anthropic for prompts up
# to 100K tokens when this was written. Check the pricing page: cost figures are estimates.
PRICES_USD_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50)}
# Rough tokens per call, only for the cost estimate shown before the run starts.
EST_TOKENS_RAG = (4200, 700)
EST_TOKENS_NO_RAG = (150, 400)


def load_questions(
    gold_path: Path = GOLD_DEV, unanswerable_path: Path = UNANSWERABLE_DEV
) -> pd.DataFrame:
    gold = load_gold(gold_path).assign(kind="answerable", category="answerable")
    unans = pd.read_csv(unanswerable_path, dtype=str).fillna("").assign(kind="unanswerable")
    cols = ["qid", "kind", "category", "question", "doc_id", "evidence"]
    unans["doc_id"], unans["evidence"] = "", ""
    questions = pd.concat([gold[cols], unans[cols]], ignore_index=True)
    if questions["qid"].duplicated().any():
        raise ValueError("Duplicate qid across the two question files")
    return questions


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES_USD_PER_MTOK:
        return None
    p_in, p_out = PRICES_USD_PER_MTOK[model]
    return (input_tokens * p_in + output_tokens * p_out) / 1e6


def estimate_cost(n_questions: int, repeats: int, baseline: bool, model: str) -> float | None:
    calls = [(n_questions * repeats, EST_TOKENS_RAG)]
    if baseline:
        calls.append((n_questions, EST_TOKENS_NO_RAG))
    costs = [cost_usd(model, n * t_in, n * t_out) for n, (t_in, t_out) in calls]
    return None if None in costs else sum(costs)


# --- Scoring one run -----------------------------------------------------------------------------
def gold_rank(passages: pd.DataFrame, doc_id: str, evidence: str) -> int | None:
    """Rank (1-based) of the first retrieved passage containing the gold evidence."""
    for i, row in enumerate(passages.itertuples(), start=1):
        if is_relevant(row.doc_id, row.text, doc_id, evidence):
            return i
    return None


def cited_gold(record: generate.AnswerRecord, doc_id: str, evidence: str) -> bool:
    for st in record.statements:
        for pid in st.citations:
            if pid in record.id_map:
                row = record.passages.iloc[int(pid[1:]) - 1]
                if is_relevant(row["doc_id"], row["text"], doc_id, evidence):
                    return True
    return False


def outcome(kind: str, status: str, g_rank: int | None, cites_gold: bool) -> str:
    """Classify a run so retrieval misses and generation misses can be told apart."""
    if status in ("invalid", "error"):
        return status
    if kind == "unanswerable":
        return "correct_refusal" if status == "not_covered" else "answered_unanswerable"
    if status == "answered":
        return "answered_cites_gold" if cites_gold else "answered_other_passages"
    return "refused_gold_retrieved" if g_rank else "refused_gold_not_retrieved"


def score_run(q, record: generate.AnswerRecord, repeat: int) -> dict:
    g_rank = gold_rank(record.passages, q.doc_id, q.evidence) if q.kind == "answerable" else None
    cites = cited_gold(record, q.doc_id, q.evidence) if q.kind == "answerable" else False
    v = record.validation
    llm = record.llm
    return {
        "qid": q.qid,
        "kind": q.kind,
        "category": q.category,
        "repeat": repeat,
        "status": record.status,
        "outcome": outcome(q.kind, record.status, g_rank, cites),
        "gold_rank_in_top_k": g_rank,
        "cites_gold": cites,
        "n_statements": len(record.statements),
        "n_gaps": len(record.gaps),
        "invented_citations": len(v.invented_citations) if v else 0,
        "uncited_statements": v.uncited_statements if v else 0,
        "input_tokens": llm.input_tokens,
        "output_tokens": llm.output_tokens,
        "latency_s": record.latency_s,
        "error": llm.error,
    }


# --- Summary ---------------------------------------------------------------------------------------
def share(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else float("nan")


def summarise(runs: pd.DataFrame, baseline: pd.DataFrame | None, model: str) -> dict:
    ans = runs[runs["kind"] == "answerable"]
    una = runs[runs["kind"] == "unanswerable"]
    statuses = runs.groupby("qid")["status"].nunique()
    summary = {
        "n_questions_answerable": int(ans["qid"].nunique()),
        "n_questions_unanswerable": int(una["qid"].nunique()),
        "repeats": int(runs["repeat"].max()),
        "n_calls": int(len(runs)),
        "answerable": {
            "answered": share(ans["status"] == "answered"),
            "answered_cites_gold": share(ans["outcome"] == "answered_cites_gold"),
            "gold_in_top_k": share(ans["gold_rank_in_top_k"].notna()),
            "cites_gold_when_retrieved": share(
                ans.loc[ans["gold_rank_in_top_k"].notna(), "cites_gold"]
            ),
            "outcomes": ans["outcome"].value_counts().to_dict(),
        },
        "unanswerable": {
            "correct_refusal": share(una["outcome"] == "correct_refusal"),
            "by_category": una.groupby("category")["outcome"]
            .apply(lambda s: share(s == "correct_refusal"))
            .to_dict(),
        },
        "validation": {
            "invalid_runs": int((runs["status"] == "invalid").sum()),
            "error_runs": int((runs["status"] == "error").sum()),
            "invented_citations": int(runs["invented_citations"].sum()),
            "uncited_statements": int(runs["uncited_statements"].sum()),
        },
        "consistency": {
            "same_status_all_repeats": share(statuses == 1),
            "inconsistent_qids": sorted(statuses[statuses > 1].index),
        },
        "latency_s": {
            "median": float(statistics.median(runs["latency_s"])),
            "p90": float(runs["latency_s"].quantile(0.9)),
        },
        "tokens": {
            "input": int(runs["input_tokens"].sum()),
            "output": int(runs["output_tokens"].sum()),
        },
    }
    total_in, total_out = summary["tokens"]["input"], summary["tokens"]["output"]
    if baseline is not None and len(baseline):
        b_ans = baseline[baseline["kind"] == "answerable"]
        b_una = baseline[baseline["kind"] == "unanswerable"]
        summary["baseline_no_retrieval"] = {
            "answerable_answered": share(b_ans["status"] == "answered"),
            "unanswerable_correct_refusal": share(b_una["status"] == "not_covered"),
            "unanswerable_answered_qids": sorted(b_una.loc[b_una["status"] == "answered", "qid"]),
            "verifiable_citations": 0,
        }
        total_in += int(baseline["input_tokens"].sum())
        total_out += int(baseline["output_tokens"].sum())
    summary["estimated_cost_usd"] = cost_usd(model, total_in, total_out)
    return summary


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.0f}%"


def summary_markdown(s: dict, meta: dict, images: list[str] | None = None) -> str:
    a, u, v, c = s["answerable"], s["unanswerable"], s["validation"], s["consistency"]
    n_a, n_u, r = s["n_questions_answerable"], s["n_questions_unanswerable"], s["repeats"]
    lines = [
        f"# Answer evaluation · dev questions ({n_a} answerable + {n_u} unanswerable, "
        f"{r} repeat(s))",
        "",
        f"Model `{meta['model']}`, prompt {meta['prompt_version']}, retriever "
        f"`{meta['retriever']}`, k = {meta['k']}, run {meta['run_id']}, commit "
        f"`{meta['git_commit']}`. Shares are over all runs (questions × repeats).",
        "",
        *[f"{image}\n" for image in images or []],
        "| Measure | Result |",
        "|---|---|",
        f"| Answerable: answered | {pct(a['answered'])} |",
        f"| Answerable: answered **and** cited the gold passage | {pct(a['answered_cites_gold'])} |",
        f"| Answerable: gold passage among the {meta['k']} retrieved | {pct(a['gold_in_top_k'])} |",
        f"| Answerable: cited the gold passage when it was retrieved | "
        f"{pct(a['cites_gold_when_retrieved'])} |",
        f"| Unanswerable: correctly declined | {pct(u['correct_refusal'])} |",
        f"| Invented citations (blocked by validation) | {v['invented_citations']} |",
        f"| Uncited statements (blocked by validation) | {v['uncited_statements']} |",
        f"| Runs with errors | {v['error_runs']} |",
        f"| Questions with the same status in every repeat | {pct(c['same_status_all_repeats'])} |",
        f"| Latency median / p90 | {s['latency_s']['median']:.1f} s / "
        f"{s['latency_s']['p90']:.1f} s |",
        "| Estimated cost of this run | "
        + ("n/a" if s["estimated_cost_usd"] is None else f"${s['estimated_cost_usd']:.3f}")
        + " (assumed prices) |",
        "",
        "Outcomes on answerable questions (runs):",
        "",
    ]
    lines += [f"- {k}: {n}" for k, n in sorted(a["outcomes"].items())]
    lines += ["", "Correct refusals by category:", ""]
    lines += [f"- {k}: {pct(x)}" for k, x in u["by_category"].items()]
    if c["inconsistent_qids"]:
        lines += ["", f"Status changed between repeats: {', '.join(c['inconsistent_qids'])}"]
    if "baseline_no_retrieval" in s:
        b = s["baseline_no_retrieval"]
        lines += [
            "",
            "## Baseline without retrieval (same model, no passages, 1 run)",
            "",
            f"- Answerable questions answered: {pct(b['answerable_answered'])}, "
            "with 0 verifiable citations",
            f"- Unanswerable questions correctly declined: "
            f"{pct(b['unanswerable_correct_refusal'])}",
        ]
        if b["unanswerable_answered_qids"]:
            lines.append(f"- Answered anyway: {', '.join(b['unanswerable_answered_qids'])}")
    return "\n".join(lines) + "\n"


OUTCOME_LABELS = {
    "answered_cites_gold": "Answered, cites the right passage",
    "answered_other_passages": "Answered from other passages",
    "refused_gold_retrieved": "Declined although the passage was found",
    "refused_gold_not_retrieved": "Declined because the passage was not found",
    "invalid": "Blocked by the citation check",
    "error": "Technical error",
}


def plot_outcomes(summary: dict, path: Path) -> Path:
    outcomes = summary["answerable"]["outcomes"]
    values = [outcomes.get(key, 0) for key in OUTCOME_LABELS]
    colors = [plots.BLUE if key.startswith("answered") else plots.GRAY for key in OUTCOME_LABELS]
    fig, ax = plots.plt.subplots(figsize=(8, 3.4))
    plots.hbars(ax, list(OUTCOME_LABELS.values()), values, colors, "{:.0f}", max(values))
    ax.set_xlabel(f"Answers ({sum(values)} = questions x repeats)")
    plots.title(fig, "What happened to each question that has an answer")
    return plots.save(fig, path)


def plot_refusals(summary: dict, path: Path) -> Path:
    values = [
        summary["unanswerable"]["correct_refusal"],
        summary["baseline_no_retrieval"]["unanswerable_correct_refusal"],
    ]
    fig, ax = plots.plt.subplots(figsize=(8, 2.4))
    labels = ["With the guidelines", "Same model without them"]
    plots.hbars(ax, labels, values, [plots.BLUE, plots.GRAY], "{:.0%}")
    ax.set_xlabel("Questions without an answer in the documents, correctly declined")
    plots.title(fig, "Saying that the documents do not cover a question")
    return plots.save(fig, path)


# --- Run -------------------------------------------------------------------------------------------
def run_evaluation(
    questions: pd.DataFrame,
    retriever,
    backend,
    repeats: int = 3,
    k: int = 5,
    baseline: bool = True,
    workers: int = 4,
    run_id: str = "",
    log_path: Path = audit.AUDIT_LOG,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    # Retrieval once per question, in the main thread (deterministic, and keeps the embedding
    # model out of the worker threads).
    passages = {}
    for q in questions.itertuples():
        passages[q.qid] = retriever.search(q.question, k=k).reset_index(drop=True)
    jobs = [(q, rep) for q in questions.itertuples() for rep in range(1, repeats + 1)]

    def call(job):
        q, rep = job
        return q, rep, generate.answer_from_passages(q.question, passages[q.qid], backend)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (q, rep, record) in enumerate(pool.map(call, jobs), start=1):
            context = {"source": "evaluation", "run_id": run_id, "qid": q.qid, "repeat": rep}
            audit.append(audit.build_entry(record, retriever.name, backend, context), log_path)
            rows.append(score_run(q, record, rep))
            print(f"  [{i}/{len(jobs)}] {q.qid} #{rep}: {record.status}")
    runs = pd.DataFrame(rows)

    base = None
    if baseline:

        def call_base(q):
            return q, generate.answer_without_retrieval(q.question, backend)

        brows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for q, llm in pool.map(call_base, list(questions.itertuples())):
                status = llm.answer.status if llm.answer else "error"
                brows.append(
                    {
                        "qid": q.qid,
                        "kind": q.kind,
                        "category": q.category,
                        "status": status,
                        "answer": json.dumps(llm.answer.model_dump()) if llm.answer else "",
                        "input_tokens": llm.input_tokens,
                        "output_tokens": llm.output_tokens,
                        "error": llm.error,
                    }
                )
        base = pd.DataFrame(brows)
        print(f"  baseline without retrieval: {len(base)} calls")
    return runs, base


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Evaluate generated answers.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args(argv)

    questions = load_questions()
    backend = generate.get_backend()
    estimate = estimate_cost(len(questions), args.repeats, True, backend.model)
    n_calls = len(questions) * args.repeats + len(questions)
    est = "unknown" if estimate is None else f"about ${estimate:.2f} at assumed prices"
    print(
        f"{len(questions)} questions x {args.repeats} repeats + baseline: {n_calls} API calls, {est}."
    )
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        print("Stopped, nothing sent.")
        return 1

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    retriever = build_retriever(DEFAULT_RETRIEVER)
    runs, base = run_evaluation(questions, retriever, backend, args.repeats, args.k, run_id=run_id)
    summary = summarise(runs, base, backend.model)
    meta = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "model": backend.model,
        "backend": backend.name,
        "settings": backend.settings,
        "prompt_version": generate.PROMPT_VERSION,
        "prompt_sha256": generate.prompt_sha256(),
        "no_rag_prompt_version": generate.NO_RAG_PROMPT_VERSION,
        "retriever": retriever.name,
        "k": args.k,
        "gold_sha256": sha256_of(GOLD_DEV),
        "unanswerable_sha256": sha256_of(UNANSWERABLE_DEV),
        "prices_usd_per_mtok_assumed": PRICES_USD_PER_MTOK,
    }

    DETAILS.mkdir(parents=True, exist_ok=True)
    stem = "answers"
    runs.to_csv(DETAILS / f"{stem}_runs.csv", index=False)
    base.to_csv(DETAILS / f"{stem}_baseline_no_retrieval.csv", index=False)
    (DETAILS / f"{stem}.json").write_text(
        json.dumps({"metadata": meta, "summary": summary}, indent=2, default=str), "utf-8"
    )
    images = [
        plots.md_image(p, REPORT_DIR, alt)
        for p, alt in (
            (plot_outcomes(summary, FIGURES / "answers_outcomes.png"), "outcome of each answer"),
            (plot_refusals(summary, FIGURES / "answers_refusals.png"), "correct refusals"),
        )
    ]
    md = summary_markdown(summary, meta, images)
    (REPORT_DIR / f"{stem}.md").write_text(md, "utf-8")
    print("\n" + md)
    print(f"Reports -> reports/{stem}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
