"""Figures for the router results (steps 5b-5c), drawn from the saved reports: no retraining.

    python -m regqa.router_plots      # -> reports/router/figures/*.png

Static PNGs for the README and the validation docs. One hue for magnitude (blue ramp), gray for
reference values, text in neutral inks; numbers are written on the marks so nothing depends on
colour alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from regqa.plots import BLUE, BLUE_RAMP, DARK, GRAY, ORANGE, TEXT, TEXT_2, clean, hbars, save, title

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "router"
FIG_DIR = REPORT_DIR / "figures"
STEM = "router_tfidf_logreg"
STEMS = {"tfidf": "router_tfidf_logreg", "embeddings": "router_embeddings_logreg",
         "ensemble": "router_ensemble"}  # fmt: skip
# Colour follows the model, in every comparison figure.
MODEL_COLORS = {"tfidf": GRAY, "embeddings": BLUE, "ensemble": ORANGE}
MODEL_FIGURES = ("headline", "per_class", "confusion", "confidence")
FIGURES = {
    "dataset_labels": "dataset_questions_per_label.png",
    "dataset_overlap": "dataset_overlap.png",
    "comparison_headline": "router_comparison_headline.png",
    "comparison_per_class": "router_comparison_per_class.png",
    "routing_hits": "routing_retrieval_hits.png",
    "routing_filters": "routing_retrieval_filters.png",
}


def figure_path(stem: str, key: str, fig_dir: Path = FIG_DIR) -> Path:
    return fig_dir / f"{stem}_{key}.png"


def plot_headline(r: dict, path: Path) -> None:
    """Macro-F1: floor, cross-validation (unseen documents), external check (seen documents)."""
    name = r.get("short_name", "Router")
    n = r.get("meta", {}).get("n_questions", sum(v["n"] for v in r["per_class"].values()))
    labels = [
        "Majority class (floor)",
        f"{name} · documents never seen\n(grouped cross-validation, {n} q)",
        f"{name} · new questions, known documents\n"
        f"(gold dev + out-of-scope, {r['external']['n_scored']} q)",
    ]
    values = [r["majority"]["macro_f1"], r["cv"]["macro_f1"], r["external"]["macro_f1"]]
    fig, ax = plt.subplots(figsize=(8, 3))
    hbars(ax, labels, values, [GRAY, BLUE, BLUE])
    ax.set_xlabel("Macro-F1 (1.0 = every label right)")
    title(fig, "Router vs a model that always guesses the most frequent topic")
    save(fig, path)


def plot_per_class(r: dict, path: Path) -> None:
    pc = r["per_class"]
    order = sorted(pc, key=lambda k: pc[k]["f1-score"], reverse=True)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    hbars(
        ax,
        [f"{k}  (n={pc[k]['n']})" for k in order],
        [pc[k]["f1-score"] for k in order],
        BLUE,
    )
    ax.set_xlabel("F1 per topic (cross-validation, documents never seen)")
    ax.set_title("Which topics the router gets right")
    save(fig, path)


def plot_confusion(r: dict, path: Path) -> None:
    """Row-normalised: each row shows where the questions of one true topic went (sums to 100%)."""
    m = pd.DataFrame(r["confusion"])  # dict of columns -> rows
    labels = list(m.columns)
    m = m.loc[labels, labels]
    share = m.div(m.sum(axis=1), axis=0).to_numpy()
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            dark = share[i, j] > 0.45
            ax.text(
                j, i, f"{share[i, j]:.0%}\n({m.iat[i, j]})", ha="center", va="center",
                fontsize=8.5, color="white" if dark else TEXT,
            )  # fmt: skip
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted topic")
    ax.set_ylabel("True topic (document that holds the answer)")
    ax.set_title("Where the router sends each topic's questions")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, path)


def confidence_table(pred: pd.DataFrame, edges=(0, 0.2, 0.25, 0.3, 1.0)) -> pd.DataFrame:
    p = pred.assign(ok=pred["predicted"] == pred["label"])
    names = [
        f"{lo:.2f}–{hi:.2f}" if hi < 1 else f"≥ {lo:.2f}"
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    p["bin"] = pd.cut(p["confidence"], bins=list(edges), labels=names, include_lowest=True)
    t = p.groupby("bin", observed=False).agg(accuracy=("ok", "mean"), n=("ok", "size"))
    return t.fillna(0)


def plot_confidence(pred: pd.DataFrame, path: Path) -> None:
    t = confidence_table(pred)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(t))
    ax.bar(x, t["accuracy"], color=BLUE, width=0.6)
    for xi, (acc, n) in enumerate(zip(t["accuracy"], t["n"], strict=True)):
        ax.text(xi, acc + 0.02, f"{acc:.0%}\n{n} q", ha="center", va="bottom", color=TEXT)
    ax.set_xticks(x, t.index.astype(str))
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Router confidence (probability of the chosen topic)")
    ax.set_ylabel("Share of questions right")
    ax.set_title("When the router is more confident, it is right more often")
    clean(ax, grid_axis="y")
    save(fig, path)


def plot_dataset_labels(r: dict, path: Path) -> None:
    """Questions per label in the router set, with the number of source documents."""
    labels = sorted(r["by_label"], key=lambda k: r["by_label"][k], reverse=True)
    names = [f"{k}  ({r['docs_by_label'][k]} groups)" for k in labels]
    values = [r["by_label"][k] for k in labels]
    colors = [GRAY if k == "out_of_scope" else BLUE for k in labels]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    hbars(ax, names, values, colors, fmt="{:.0f}", xmax=max(values))
    ax.set_xlabel("Questions (gray: handwritten out-of-scope; blue: written by the LLM)")
    title(fig, "Router question set: balanced topics, split by source document")
    save(fig, path)


def plot_dataset_overlap(overlaps: pd.Series, gold_reference: float | None, path: Path) -> None:
    """How many words each generated question copies from its passage, vs the gold questions."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(overlaps, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor="white", linewidth=1)
    top = ax.get_ylim()[1] * 1.2  # headroom so the labels sit above the tallest bar
    ax.set_ylim(0, top)
    med = float(overlaps.median())
    ax.axvline(med, color=DARK, linewidth=2)
    ax.text(med - 0.01, top * 0.97, f"generated median {med:.2f}", ha="right", va="top",
            color=TEXT)  # fmt: skip
    if gold_reference is not None:
        ax.axvline(gold_reference, color=TEXT_2, linewidth=2, linestyle="--")
        ax.text(gold_reference + 0.01, top * 0.97, f"gold dev median {gold_reference:.2f}",
                ha="left", va="top", color=TEXT_2)  # fmt: skip
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of the question's content words copied from its source passage")
    ax.set_ylabel("Questions")
    title(fig, "Generated questions copy less wording than the gold questions")
    clean(ax, grid_axis="y")
    save(fig, path)


def make_dataset_figures(r: dict, fig_dir: Path = FIG_DIR) -> list[Path]:
    overlaps = pd.Series(r["overlap_by_question"], dtype=float)
    a = fig_dir / FIGURES["dataset_labels"]
    b = fig_dir / FIGURES["dataset_overlap"]
    plot_dataset_labels(r, a)
    plot_dataset_overlap(overlaps, r.get("overlap_gold_dev_reference"), b)
    return [a, b]


def make_all(
    stem: str = STEM, report_dir: Path = REPORT_DIR, fig_dir: Path | None = None
) -> list[Path]:
    """The four figures of one model, in MODEL_FIGURES order."""
    fig_dir = fig_dir or report_dir / "figures"
    r = json.loads((report_dir / f"{stem}.json").read_text("utf-8"))
    pred = pd.read_csv(report_dir / f"{stem}_predictions.csv")
    draw = {
        "headline": lambda p: plot_headline(r, p),
        "per_class": lambda p: plot_per_class(r, p),
        "confusion": lambda p: plot_confusion(r, p),
        "confidence": lambda p: plot_confidence(pred, p),
    }
    out = []
    for key in MODEL_FIGURES:
        path = figure_path(stem, key, fig_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        draw[key](path)
        out.append(path)
    return out


def plot_comparison_headline(results: dict[str, dict], path: Path) -> Path:
    """Macro-F1 of each model, on unseen documents and on the external questions."""
    groups = ["Documents never seen\n(cross-validation)",
              "New questions, known documents\n(external check)"]  # fmt: skip
    keys = [k for k in MODEL_COLORS if k in results]
    width = 0.8 / len(keys)
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, key in enumerate(keys):
        r = results[key]
        vals = [r["cv"]["macro_f1"], r["external"]["macro_f1"]]
        xs = x + (i - (len(keys) - 1) / 2) * width
        ax.bar(xs, vals, width=width * 0.92, color=MODEL_COLORS[key], label=r["short_name"])
        for xi, v in zip(xs, vals, strict=True):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro-F1")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(keys))
    title(fig, "Router comparison (same folds, same questions)")
    clean(ax, grid_axis="y")
    return save(fig, path)


def plot_comparison_per_class(results: dict[str, dict], path: Path) -> Path:
    keys = [k for k in MODEL_COLORS if k in results]
    labels = list(results[keys[0]]["per_class"])
    y = np.arange(len(labels))[::-1]
    height = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(7.5, 1.0 + 0.75 * len(labels)))
    for i, key in enumerate(keys):
        pc = results[key]["per_class"]
        vals = [pc[k]["f1-score"] for k in labels]
        ys = y + ((len(keys) - 1) / 2 - i) * height
        ax.barh(ys, vals, height=height * 0.92, color=MODEL_COLORS[key],
                label=results[key]["short_name"])  # fmt: skip
        for yi, v in zip(ys, vals, strict=True):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.12)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("F1 per topic (cross-validation, documents never seen)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(keys))
    title(fig, "Which topics each router gets right")
    clean(ax)
    return save(fig, path)


def make_comparison(results: dict[str, dict], fig_dir: Path = FIG_DIR) -> list[Path]:
    return [
        plot_comparison_headline(results, fig_dir / FIGURES["comparison_headline"]),
        plot_comparison_per_class(results, fig_dir / FIGURES["comparison_per_class"]),
    ]


def plot_routing_hits(summary: dict, path: Path) -> Path:
    """Gold questions whose right passage is found, without vs with the router (step 5d)."""
    t = summary["threshold"]
    without, with_ = summary["without_router"], summary[f"threshold_{t}"]
    n = summary["n_questions"]
    groups = ["In 1st place", "In the top 5\n(what the model reads)", "In the top 10"]
    keys = ["hit@1", "hit@5", "hit@10"]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (vals, color, label) in enumerate(
        [(without, GRAY, "Without router"), (with_, BLUE, f"With router (confidence >= {t})")]
    ):
        xs = x + (i - 0.5) * 0.4
        ys = [vals[k] for k in keys]
        ax.bar(xs, ys, width=0.37, color=color, label=label)
        for xi, v in zip(xs, ys, strict=True):
            ax.text(xi, v + n * 0.015, str(v), ha="center", va="bottom", color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, n * 1.12)
    ax.set_ylabel(f"Gold questions (of {n})")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    title(fig, "Is the right passage found? Hybrid search without vs with the router")
    clean(ax, grid_axis="y")
    return save(fig, path)


def plot_routing_filters(summary: dict, path: Path) -> Path:
    """What the router did to the search, at the chosen threshold."""
    t = summary["threshold"]
    v = summary[f"threshold_{t}"]
    n = summary["n_questions"]
    labels = [
        "Searched all documents\n(router not sure enough)",
        "Limited to the right topic",
        "Limited to a WRONG topic\n(right passage hidden)",
    ]
    values = [n - v["filtered"], v["filtered_right_topic"], v["filtered_wrong_topic"]]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    hbars(ax, labels, values, [GRAY, BLUE, ORANGE], fmt="{:.0f}", xmax=n)
    ax.set_xlim(0, n * 1.1)
    ax.set_xlabel(f"Gold questions (of {n})")
    title(fig, f"What the router did to the search (threshold {t})")
    clean(ax)
    return save(fig, path)


def make_routing_figures(summary: dict, fig_dir: Path = FIG_DIR) -> list[Path]:
    return [
        plot_routing_hits(summary, fig_dir / FIGURES["routing_hits"]),
        plot_routing_filters(summary, fig_dir / FIGURES["routing_filters"]),
    ]


def main() -> int:
    results = {}
    for key, stem in STEMS.items():
        if (REPORT_DIR / f"{stem}.json").exists():
            for path in make_all(stem):
                print(f"Wrote {path.relative_to(PROJECT_ROOT)}")
            results[key] = json.loads((REPORT_DIR / f"{stem}.json").read_text("utf-8"))
    if {"tfidf", "embeddings"} <= set(results):
        for path in make_comparison(results):
            print(f"Wrote {path.relative_to(PROJECT_ROOT)}")
    routing = REPORT_DIR / "routing_retrieval.json"
    if routing.exists():
        for path in make_routing_figures(json.loads(routing.read_text("utf-8"))["summary"]):
            print(f"Wrote {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
