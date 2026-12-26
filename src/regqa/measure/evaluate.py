"""Measure the search: is the right passage among the first k results?

Usage:
    python -m regqa.measure.evaluate                    # development questions (curated + generated)
    python -m regqa.measure.evaluate --questions test   # final test: runs once, then refuses

Three searches are compared: keywords (BM25), embeddings, and the hybrid used in the app.

A passage is **right** if it belongs to the expected document and contains the expected quote.
The questions store quotes, not passage IDs, so they stay valid when the splitting changes.

- hit@k: share of questions with a right passage in the first k results;
- MRR@10: mean of 1/position of the first right passage (0 if it is not in the first 10).
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from regqa.answer.retrieve import CHUNKS_PATH, RETRIEVERS, build_retrievers, load_chunks
from regqa.common import PROJECT_ROOT, REPORTS, git_commit, sha256_of
from regqa.measure import plots

GOLD_DEV = PROJECT_ROOT / "data" / "eval" / "gold_dev.csv"
REPORT_DIR = REPORTS
KS = (1, 5, 10)
MAX_K = max(KS)
LABELS = {"bm25": "Keywords (BM25)", "embeddings": "Embeddings", "hybrid": "Hybrid (in the app)"}
SET_NAMES = {
    "curated": "Curated questions (development)",
    "generated": "Generated questions (development)",
    "test": "Final test",
}

_TRANSLATE = str.maketrans(
    {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00ad": ""}
)


# --- Relevance and questions -----------------------------------------------------------------------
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
    """Every expected quote must exist in its document, or the metric would be meaningless."""
    problems = []
    for g in gold.itertuples():
        doc_chunks = chunks[chunks["doc_id"] == g.doc_id]
        if doc_chunks.empty:
            problems.append(f"{g.qid}: unknown doc_id {g.doc_id!r}")
        elif not any(is_relevant(g.doc_id, t, g.doc_id, g.evidence) for t in doc_chunks["text"]):
            problems.append(f"{g.qid}: evidence not found in {g.doc_id}")
    return problems


# --- Metrics ---------------------------------------------------------------------------------------
def evaluate_retriever(retriever, questions: pd.DataFrame, k: int = MAX_K) -> pd.DataFrame:
    """One row per question with the position of the first right passage (empty if not found)."""
    rows = []
    for q in questions.itertuples():
        results = retriever.search(q.question, k=k)
        ranks = [
            int(r.rank)
            for r in results.itertuples()
            if is_relevant(r.doc_id, r.text, q.doc_id, q.evidence)
        ]
        rows.append({"qid": q.qid, "topic": q.topic, "rank": ranks[0] if ranks else None})
    return pd.DataFrame(rows)


def summarise(per_question: pd.DataFrame) -> dict[str, float]:
    ranks = pd.to_numeric(per_question["rank"])
    summary = {f"hit@{k}": float((ranks <= k).mean()) for k in KS}
    summary[f"mrr@{MAX_K}"] = float((1 / ranks).fillna(0).mean())
    summary["n_questions"] = int(len(per_question))
    return summary


def interval(hits: int, n: int) -> tuple[float, float]:
    """95% Wilson interval: the range of true shares compatible with this result."""
    ci = binomtest(hits, n).proportion_ci(confidence_level=0.95, method="wilson")
    return float(ci.low), float(ci.high)


# --- Traceability ----------------------------------------------------------------------------------
def run_metadata(question_files: list[Path], chunks: pd.DataFrame) -> dict:
    """Everything needed to reproduce or audit this evaluation run."""
    libraries = ("rank-bm25", "numpy", "pandas", "sentence-transformers", "torch")
    return {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "questions_sha256": {p.name: sha256_of(p) for p in question_files},
        "chunks_sha256": sha256_of(CHUNKS_PATH) if CHUNKS_PATH.exists() else "",
        "n_chunks": int(len(chunks)),
        "python": platform.python_version(),
        "libraries": {lib: version(lib) for lib in libraries},
    }


# --- Report ----------------------------------------------------------------------------------------
def plot_hits(results: dict[str, dict], path: Path) -> Path:
    fig, axes = plots.plt.subplots(
        1, len(results), figsize=(5 * len(results), 2.6), squeeze=False, sharey=True
    )
    for ax, (name, metrics) in zip(axes[0], results.items(), strict=True):
        colors = [plots.BLUE if key == "hybrid" else plots.GRAY for key in metrics]
        plots.hbars(
            ax, [LABELS[key] for key in metrics], [m["hit@5"] for m in metrics.values()], colors
        )
        n = metrics["hybrid"]["n_questions"]
        ax.set_title(f"{SET_NAMES[name]}, n = {n}", fontsize=10)
    plots.title(fig, "Share of questions with the right passage in the top 5")
    return plots.save(fig, path)


def report_markdown(results: dict[str, dict], image: str) -> str:
    lines = ["# Search results", "", image]
    for name, metrics in results.items():
        n = metrics["hybrid"]["n_questions"]
        hits = round(metrics["hybrid"]["hit@5"] * n)
        low, high = interval(hits, n)
        lines += [
            "",
            f"## {SET_NAMES[name]}: {n}",
            "",
            f"The search in the app put the right passage in the top 5 for **{hits} of {n}** "
            f"questions ({hits / n:.0%}, 95% interval {low:.0%} to {high:.0%}). Target: 80%.",
            "",
            "| Search | top 1 | top 5 | top 10 | MRR@10 |",
            "|---|---|---|---|---|",
        ]
        for key, m in metrics.items():
            counts = " | ".join(f"{round(m[f'hit@{k}'] * n)} ({m[f'hit@{k}']:.0%})" for k in KS)
            lines.append(f"| {LABELS[key]} | {counts} | {m['mrr@10']:.3f} |")
    lines += [
        "",
        "## Limits",
        "",
        "- Generated questions were written by an LLM from one passage each, two per passage. Only "
        "that passage counts as right, so another passage that also answers is counted as a miss.",
        "- No question comes from a real specialist.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    from regqa.measure.eval_questions import SPLIT_PATH, load_generated

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Measure the search.")
    parser.add_argument("--questions", choices=["dev", "test"], default="dev")
    args = parser.parse_args(argv)

    stem = "search_final_test" if args.questions == "test" else "search_development"
    details = REPORT_DIR / "details"  # raw results behind the report
    out = details / f"{stem}.json"
    if args.questions == "test" and out.exists():
        # Repeating the test and changing the system in between would make it a development set.
        print(f"The final test was already run: see {stem}.md. It is not repeated.")
        return 0

    chunks = load_chunks()
    if args.questions == "test":
        sets = {"test": load_generated("test", chunks)}
    else:
        sets = {"curated": load_gold(), "generated": load_generated("dev", chunks)}
    for questions in sets.values():
        if problems := validate_gold(questions, chunks):
            print("Question set problems:", *problems, sep="\n  - ")
            return 1

    retrievers = build_retrievers(list(RETRIEVERS), chunks)
    results: dict[str, dict] = {}
    details.mkdir(parents=True, exist_ok=True)
    for name, questions in sets.items():
        print(f"{SET_NAMES[name]}: {len(questions)} questions...")
        ranks = questions[["qid", "topic", "question"]].copy()
        results[name] = {}
        for key, retriever in retrievers.items():
            per_question = evaluate_retriever(retriever, questions)
            results[name][key] = summarise(per_question)
            ranks[key] = per_question["rank"].astype("Int64").to_numpy()
        ranks.to_csv(details / f"search_{name}_ranks.csv", index=False)

    figure = plot_hits(results, REPORT_DIR / "figures" / f"{stem}.png")
    report = report_markdown(results, plots.md_image(figure, REPORT_DIR, "right passage in top 5"))
    meta = run_metadata([GOLD_DEV, SPLIT_PATH], chunks)
    (REPORT_DIR / f"{stem}.md").write_text(report, "utf-8")
    out.write_text(json.dumps({"metadata": meta, "metrics": results}, indent=2), "utf-8")
    print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
