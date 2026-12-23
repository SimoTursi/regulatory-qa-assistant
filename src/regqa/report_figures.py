"""Figures for the retrieval (step 3) and answer (step 4) reports, drawn from saved results.

    python -m regqa.report_figures            # all areas
    python -m regqa.report_figures retrieval  # or: answers, judge

No model is loaded and no API is called: every figure reads the CSV/JSON files the evaluations
already wrote. Each figure is embedded in its report between two markers, so re-running replaces
the block instead of adding a copy. The evaluation scripts call this at the end of a run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regqa import plots
from regqa.plots import BLUE, GRAY, ORANGE, TEXT, clean, hbars, save, title

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS = PROJECT_ROOT / "reports"
RETRIEVAL = REPORTS / "retrieval"
ANSWERS = REPORTS / "answers"
AQUA = "#00b894"  # categorical slot 3

START, END = "<!-- figures:start -->", "<!-- figures:end -->"


# --- Embedding in markdown ----------------------------------------------------------------------
def embed(md_path: Path, images: list[str]) -> bool:
    """Put the images block after the report's first paragraph (or replace the existing block)."""
    if not md_path.exists():
        return False
    text = md_path.read_text("utf-8")
    block = "\n\n".join([START, *images, END])
    if START in text and END in text:
        before, rest = text.split(START, 1)
        text = before + block + rest.split(END, 1)[1]
    else:
        lines = text.split("\n")
        # After the H1 title, skip blank lines, then the first paragraph; insert at the next blank.
        i = 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        while i < len(lines) and lines[i].strip():
            i += 1
        lines[i:i] = ["", block]
        text = "\n".join(lines)
    md_path.write_text(text, "utf-8")
    return True


def image(path: Path, report_dir: Path, alt: str) -> str:
    return plots.md_image(path, report_dir, alt)


# --- Retrieval ------------------------------------------------------------------------------------
RETRIEVERS = {"bm25": ("BM25 (keywords)", ORANGE), "embeddings": ("Embeddings", AQUA),
              "hybrid": ("Hybrid (default)", BLUE)}  # fmt: skip
KS = (1, 3, 5, 10)


def plot_hit_at_k(metrics: dict[str, dict], path: Path, n_questions: int) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, (label, color) in RETRIEVERS.items():
        if name not in metrics:
            continue
        ys = [metrics[name][f"hit@{k}"] for k in KS]
        found = f"top 10: {ys[-1] * n_questions:.0f}/{n_questions}"
        ax.plot(KS, ys, color=color, linewidth=2, marker="o", markersize=7,
                label=f"{label} · {found}")  # fmt: skip
    ax.set_xticks(KS, [f"top {k}" for k in KS])
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Questions with the right passage found")
    ax.set_xlabel("How many passages are retrieved")
    ax.legend(frameon=False, loc="lower right")
    title(fig, f"Is the right passage among the first k results? ({n_questions} dev questions)")
    clean(ax, grid_axis="y")
    return save(fig, path)


def rank_buckets(per_question: pd.DataFrame) -> pd.Series:
    rank = per_question["first_relevant_rank"]
    labels = ["1st", "2nd-3rd", "4th-5th", "6th-10th", "not in top 10"]
    bucket = pd.cut(rank, bins=[0, 1, 3, 5, 10], labels=labels[:-1])
    return bucket.cat.add_categories(labels[-1]).fillna(labels[-1]).value_counts()[labels]


def plot_rank_buckets(per_question: dict[str, pd.DataFrame], path: Path) -> Path:
    data = {n: rank_buckets(df) for n, df in per_question.items()}
    labels = list(next(iter(data.values())).index)
    x = np.arange(len(labels))
    names = [n for n in RETRIEVERS if n in data]
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, name in enumerate(names):
        label, color = RETRIEVERS[name]
        xs = x + (i - (len(names) - 1) / 2) * width
        ax.bar(xs, data[name].values, width=width * 0.92, color=color, label=label)
        for xi, v in zip(xs, data[name].values, strict=True):
            ax.text(xi, v + 0.3, str(int(v)), ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Questions")
    ax.set_xlabel("Position of the first right passage")
    ax.legend(frameon=False)
    title(fig, "Where the right passage lands in the ranking")
    clean(ax, grid_axis="y")
    return save(fig, path)


def retrieval_figures() -> list[Path]:
    metrics, per_q = {}, {}
    for name in RETRIEVERS:
        js, csv = (
            RETRIEVAL / f"{name}_gold_dev.json",
            RETRIEVAL / f"{name}_gold_dev_per_question.csv",
        )
        if js.exists() and csv.exists():
            metrics[name] = json.loads(js.read_text("utf-8"))["metrics"]
            per_q[name] = pd.read_csv(csv)
    if not metrics:
        return []
    n = int(next(iter(metrics.values()))["n_questions"])
    figs = RETRIEVAL / "figures"
    a = plot_hit_at_k(metrics, figs / "retrieval_hit_at_k.png", n)
    b = plot_rank_buckets(per_q, figs / "retrieval_rank_buckets.png")
    images = [
        image(a, RETRIEVAL, "hit@k by retriever"),
        image(b, RETRIEVAL, "rank of the right passage"),
    ]
    for md in ("retrieval_comparison.md", "comparison_gold_dev.md"):
        embed(RETRIEVAL / md, images)
    return [a, b]


# --- Answers --------------------------------------------------------------------------------------
OUTCOME_LABELS = {
    "answered_cites_gold": "Answered, cites the right passage",
    "answered_other_passages": "Answered from other retrieved passages",
    "refused_gold_retrieved": "Declined although the right passage was retrieved",
    "refused_gold_not_retrieved": "Declined: right passage not retrieved (step 3 miss)",
    "invalid": "Blocked by the citation checks",
    "error": "Technical error",
}


def plot_outcomes(summary: dict, path: Path, prompt: str) -> Path:
    outcomes = summary["answerable"]["outcomes"]
    keys = list(OUTCOME_LABELS)
    values = [outcomes.get(k, 0) for k in keys]
    colors = [BLUE if k.startswith("answered") else GRAY for k in keys]
    n = sum(values)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    hbars(ax, [OUTCOME_LABELS[k] for k in keys], values, colors, fmt="{:.0f}", xmax=max(values))
    ax.set_xlabel(f"Runs ({n} = answerable questions × repeats)")
    title(fig, f"What happened to each answerable question (prompt {prompt})")
    return save(fig, path)


def plot_rag_vs_no_rag(summary: dict, path: Path) -> Path:
    base = summary["baseline_no_retrieval"]
    labels = [
        "With retrieval (RAG)",
        "Same model, no retrieval",
    ]
    values = [summary["unanswerable"]["correct_refusal"], base["unanswerable_correct_refusal"]]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    hbars(ax, labels, values, [BLUE, GRAY], fmt="{:.0%}")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(
        f"Unanswerable questions correctly declined ({summary['n_questions_unanswerable']} "
        f"questions)\nVerifiable citations without retrieval: {base['verifiable_citations']}"
    )
    title(fig, 'Saying "the documents do not cover this": what retrieval adds')
    return save(fig, path)


def plot_prompt_versions(s10: dict, s11: dict, path: Path) -> Path:
    n_q = s11["n_questions_answerable"] + s11["n_questions_unanswerable"]
    rows = [
        ("Answers blocked by the checks", s10["validation"]["invalid_runs"],
         s11["validation"]["invalid_runs"]),
        ("Questions with the same status in all repeats",
         round(s10["consistency"]["same_status_all_repeats"] * n_q),
         round(s11["consistency"]["same_status_all_repeats"] * n_q)),
        ("Answers citing the right passage", s10["answerable"]["outcomes"]["answered_cites_gold"],
         s11["answerable"]["outcomes"]["answered_cites_gold"]),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, (label, a, b) in zip(axes, rows, strict=True):
        ax.bar([0, 1], [a, b], color=[GRAY, BLUE], width=0.6)
        top = max(a, b, 1)
        for xi, v in zip([0, 1], [a, b], strict=True):
            ax.text(xi, v + top * 0.03, str(v), ha="center", va="bottom", color=TEXT)
        ax.set_xticks([0, 1], ["v1.0", "v1.1"])
        ax.set_ylim(0, top * 1.25)
        ax.set_yticks([])
        ax.set_title(label, fontsize=9.5, fontweight="normal", loc="center", wrap=True)
        clean(ax, grid_axis="y")
        ax.spines["left"].set_visible(False)
    title(fig, 'Prompt v1.0 → v1.1 (separate "gaps" list): same questions, same retrieval')
    return save(fig, path)


def answers_figures() -> list[Path]:
    runs = sorted(ANSWERS.glob("answers_dev_p*.json"))
    # Smoke runs and runs with the router (step 5d) are not prompt versions: kept out here.
    runs = [p for p in runs if "_smoke" not in p.name and "_router" not in p.name]
    if not runs:
        return []
    by_version = {p.stem.split("_p")[-1]: json.loads(p.read_text("utf-8"))["summary"] for p in runs}
    latest = max(by_version, key=lambda v: tuple(int(x) for x in v.split(".")))
    s = by_version[latest]
    figs = ANSWERS / "figures"
    out = [
        plot_outcomes(s, figs / f"answers_outcomes_p{latest}.png", latest),
        plot_rag_vs_no_rag(s, figs / f"answers_rag_vs_no_rag_p{latest}.png"),
    ]
    alts = ["outcomes of answerable questions", "refusals with and without retrieval"]
    if "1.0" in by_version and latest != "1.0":
        out.append(plot_prompt_versions(by_version["1.0"], s, figs / "answers_prompt_versions.png"))
        alts.append("prompt v1.0 vs v1.1")
    images = [image(p, ANSWERS, a) for p, a in zip(out, alts, strict=True)]
    embed(ANSWERS / f"answers_dev_p{latest}.md", images)
    return out


# --- Judge ----------------------------------------------------------------------------------------
def plot_judge(summary: dict, path: Path) -> Path:
    v = summary["statement_verdicts"]
    labels = ["Supported by the cited passage", "Partially supported", "Not supported"]
    values = [v.get("supported", 0), v.get("partially_supported", 0), v.get("not_supported", 0)]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    hbars(ax, labels, values, [BLUE, GRAY, GRAY], fmt="{:.0f}", xmax=max(values))
    n_all = round(summary["answers_all_supported"] * summary["n_answers"])
    ax.set_xlabel(
        f"Statements ({summary['n_statements']} in {summary['n_answers']} answers; every statement "
        f"supported in {n_all} answers)\nSame model as the writer: an upper bound until human review"
    )
    title(fig, "Does each statement say only what its cited passage says?")
    return save(fig, path)


def judge_figures() -> list[Path]:
    reports = sorted(p for p in ANSWERS.glob("judge_p*.json") if "agreement" not in p.name)
    out = []
    for p in reports:
        ver = p.stem.split("_p")[-1]
        fig = plot_judge(json.loads(p.read_text("utf-8"))["summary"],
                         ANSWERS / "figures" / f"judge_verdicts_p{ver}.png")  # fmt: skip
        embed(ANSWERS / f"judge_p{ver}.md", [image(fig, ANSWERS, "judge verdicts")])
        out.append(fig)
    return out


AREAS = {"retrieval": retrieval_figures, "answers": answers_figures, "judge": judge_figures}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw report figures from saved results.")
    parser.add_argument("area", nargs="?", choices=[*AREAS, "all"], default="all")
    args = parser.parse_args(argv)
    for name, draw in AREAS.items():
        if args.area in (name, "all"):
            for path in draw():
                print(f"Wrote {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
