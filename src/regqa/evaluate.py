"""Evaluate retrieval on the gold set: hit@k and MRR.

Usage:
    python -m regqa.evaluate --retriever bm25          # dev gold set (default)
    python -m regqa.evaluate --retriever all           # bm25, embeddings, hybrid + comparison

A retrieved chunk is **relevant** if it belongs to the gold document and contains the
gold evidence quote (after normalising quotes, dashes, case and spaces). The gold set
stores quotes, not chunk IDs, so it stays valid when the chunking changes.

Metrics (k = number of passages shown to the user):
- hit@k: share of questions with at least one relevant chunk in the top k;
- MRR@10: mean of 1/rank of the first relevant chunk (0 if none in the top 10);
- doc_hit@5: share of questions with the right *document* in the top 5 (a looser measure).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from regqa.retrieve import CHUNKS_PATH, RETRIEVERS, build_retrievers, load_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_DEV = PROJECT_ROOT / "data" / "eval" / "gold_dev.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "retrieval"
KS = (1, 3, 5, 10)
MAX_K = max(KS)

_TRANSLATE = str.maketrans(
    {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00ad": ""}
)


def normalise(text: str) -> str:
    """Lowercase, unify typographic quotes/dashes, collapse whitespace."""
    return " ".join(text.translate(_TRANSLATE).lower().split())


def is_relevant(chunk_doc_id: str, chunk_text: str, gold_doc_id: str, evidence: str) -> bool:
    return chunk_doc_id == gold_doc_id and normalise(evidence) in normalise(chunk_text)


def load_gold(path: Path = GOLD_DEV) -> pd.DataFrame:
    gold = pd.read_csv(path, dtype=str).fillna("")
    if gold["qid"].duplicated().any():
        raise ValueError(f"Duplicate qid in {path.name}")
    return gold


def validate_gold(gold: pd.DataFrame, chunks: pd.DataFrame) -> list[str]:
    """Every gold evidence quote must be found in at least one chunk of its document.

    If not, the gold item is wrong (typo in the quote, wrong document) or the chunking lost
    the text; either way the metric would be meaningless for that question.
    """
    problems = []
    for g in gold.itertuples():
        doc_chunks = chunks[chunks["doc_id"] == g.doc_id]
        if doc_chunks.empty:
            problems.append(f"{g.qid}: unknown doc_id {g.doc_id!r}")
        elif not any(is_relevant(g.doc_id, t, g.doc_id, g.evidence) for t in doc_chunks["text"]):
            problems.append(f"{g.qid}: evidence not found in {g.doc_id}")
    return problems


def evaluate_retriever(retriever, gold: pd.DataFrame, k: int = MAX_K) -> pd.DataFrame:
    """Run every gold question; return one row per question with the rank of the first hit."""
    rows = []
    for g in gold.itertuples():
        results = retriever.search(g.question, k=k)
        relevant_ranks = [
            int(r.rank)
            for r in results.itertuples()
            if is_relevant(r.doc_id, r.text, g.doc_id, g.evidence)
        ]
        doc_ranks = [int(r.rank) for r in results.itertuples() if r.doc_id == g.doc_id]
        rows.append(
            {
                "qid": g.qid,
                "topic": g.topic,
                "doc_id": g.doc_id,
                "question": g.question,
                "first_relevant_rank": relevant_ranks[0] if relevant_ranks else None,
                "first_doc_rank": doc_ranks[0] if doc_ranks else None,
                "top1_chunk": results.iloc[0]["chunk_id"] if len(results) else "",
                "top_docs": " | ".join(results["doc_id"].head(5)),
            }
        )
    return pd.DataFrame(rows)


def summarise(per_question: pd.DataFrame, ks: tuple[int, ...] = KS) -> dict[str, float]:
    ranks = per_question["first_relevant_rank"]
    summary = {f"hit@{k}": float((ranks <= k).mean()) for k in ks}
    summary[f"mrr@{MAX_K}"] = float(ranks.map(lambda r: 1 / r if pd.notna(r) else 0.0).mean())
    summary["doc_hit@5"] = float((per_question["first_doc_rank"] <= 5).mean())
    summary["n_questions"] = int(len(per_question))
    return summary


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        )  # fmt: skip
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "src"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_metadata(retriever_name: str, gold_path: Path, chunks: pd.DataFrame) -> dict:
    """Everything needed to reproduce or audit this evaluation run (NFR-04)."""
    libraries = ["rank-bm25", "numpy", "pandas"]
    if "embeddings" in retriever_name:
        libraries += ["sentence-transformers", "transformers", "torch"]
    return {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "retriever": retriever_name,
        "gold_file": gold_path.name,
        "gold_sha256": sha256_of(gold_path),
        "chunks_sha256": sha256_of(CHUNKS_PATH) if CHUNKS_PATH.exists() else "",
        "chunker_version": str(chunks["chunker_version"].iloc[0]),
        "n_chunks": int(len(chunks)),
        "python": platform.python_version(),
        "libraries": {lib: version(lib) for lib in libraries},
    }


def compare_ranks(per_question: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per question, one column per retriever: rank of the first relevant chunk."""
    first = next(iter(per_question.values()))
    table = first[["qid", "topic", "question"]].copy()
    for name, df in per_question.items():
        table[name] = df["first_relevant_rank"].astype("Int64").values
    return table


def comparison_markdown(
    summaries: dict[str, dict], ranks: pd.DataFrame, names: dict[str, str], gold_name: str
) -> str:
    n = next(iter(summaries.values()))["n_questions"]
    metrics = [m for m in next(iter(summaries.values())) if m != "n_questions"]
    lines = [
        f"# Retrieval comparison · {gold_name} ({n} questions)",
        "",
        "| Retriever | " + " | ".join(metrics) + " | right passage in top 5 |",
        "|---|" + "---|" * (len(metrics) + 1),
    ]
    for key, s in summaries.items():
        values = " | ".join(f"{s[m]:.3f}" for m in metrics)
        lines.append(f"| {names[key]} | {values} | {round(s['hit@5'] * n)} of {n} |")
    lines += [
        "",
        f"Rank of the first relevant chunk per question (empty = not in the top {MAX_K}):",
        "",
        "| qid | " + " | ".join(summaries) + " | question |",
        "|---|" + "---|" * (len(summaries) + 1),
    ]
    for row in ranks.itertuples(index=False):
        cells = " | ".join(
            "" if pd.isna(getattr(row, k)) else str(getattr(row, k)) for k in summaries
        )
        lines.append(f"| {row.qid} | {cells} | {row.question} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the gold set.")
    parser.add_argument("--retriever", default="bm25", choices=[*RETRIEVERS, "all"])
    parser.add_argument("--gold", type=Path, default=GOLD_DEV)
    args = parser.parse_args(argv)

    chunks = load_chunks()
    gold = load_gold(args.gold)
    problems = validate_gold(gold, chunks)
    if problems:
        print("Gold set problems (fix them before evaluating):")
        for p in problems:
            print(f"  - {p}")
        return 1

    names = list(RETRIEVERS) if args.retriever == "all" else [args.retriever]
    retrievers = build_retrievers(names, chunks)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    per_question_all, summaries = {}, {}

    for key, retriever in retrievers.items():
        per_question = evaluate_retriever(retriever, gold)
        summary = summarise(per_question)
        meta = run_metadata(retriever.name, args.gold, chunks)
        per_question_all[key], summaries[key] = per_question, summary

        stem = f"{key}_{args.gold.stem}"
        per_question.to_csv(REPORT_DIR / f"{stem}_per_question.csv", index=False)
        (REPORT_DIR / f"{stem}.json").write_text(
            json.dumps({"metadata": meta, "metrics": summary}, indent=2), encoding="utf-8"
        )

        n = summary["n_questions"]
        print(f"\nRetriever: {retriever.name} · gold: {args.gold.name} ({n} questions)")
        for metric, value in summary.items():
            if metric != "n_questions":
                print(f"  {metric:<10} {value:.3f}")
        hits5 = int(round(summary["hit@5"] * n))
        print(f"In {hits5} of {n} questions the right passage was among the top 5 shown.")
        missed = per_question[per_question["first_relevant_rank"].isna()]
        if len(missed):
            print(f"Not found in the top {MAX_K}: {', '.join(missed['qid'])}")

    if len(retrievers) > 1:
        ranks = compare_ranks(per_question_all)
        display = {key: r.name for key, r in retrievers.items()}
        out = REPORT_DIR / f"comparison_{args.gold.stem}.md"
        out.write_text(comparison_markdown(summaries, ranks, display, args.gold.name), "utf-8")
        print(f"\nComparison -> {out.relative_to(PROJECT_ROOT)}")
        from regqa import report_figures  # figures embedded in the comparison reports

        report_figures.retrieval_figures()
    print(f"Per-question details -> {REPORT_DIR.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
