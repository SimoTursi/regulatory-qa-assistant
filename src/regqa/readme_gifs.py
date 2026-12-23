"""Animated GIFs for the README, drawn from the saved reports (no model, no API).

    python -m regqa.readme_gifs        # -> reports/readme/*.gif

1. how_it_works.gif   one real question travelling through the pipeline, step by step
2. search.gif         right passage found in the top k: BM25 vs embeddings vs hybrid
3. honesty.gif        unanswerable questions declined with vs without the guidelines
4. router.gif         topic router: majority floor vs TF-IDF vs embeddings vs both
5. answers.gif        what happened to the 129 answerable runs

Same colours and rules as the static figures (src/regqa/plots.py): blue = our system, gray =
reference, orange only for a second series; values written on the marks. Each animation plays
once into a long hold on the final frame, so the result can be read.
"""

from __future__ import annotations

import io
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from regqa.plots import BLUE, GRAY, GRID, ORANGE, TEXT, TEXT_2, clean, plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS = PROJECT_ROOT / "reports"
OUT_DIR = REPORTS / "readme"
SIZE = (8.0, 4.2)  # inches; at 100 dpi -> 800 x 420 px, light enough for GitHub
DPI = 100
GROW = 14  # frames for a bar or line to grow
STEP_MS = 70
HOLD_MS = 3500
INK = "#14213d"
GREEN = "#2e9e6b"

# One real run (answer evaluation, prompt v1.1, question csv-12, first repeat): question, router
# decision from reports/router/routing_retrieval_per_question.csv, the 5 retrieved passages and
# the model's statements, copied verbatim from the audit log.
EXAMPLE = {
    "question": "Can generative AI or LLMs be used in critical GMP applications under the "
    "draft Annex 22?",
    "topic": "Computerised systems & data integrity (confidence 0.84)",
    "passages": [
        ("P1", "EU GMP Annex 22 (draft), section 10, pp. 1-2", True),
        ("P2", "EU GMP Annex 22 (draft), section 10, p. 2", True),
        ("P3", "EU GMP Annex 11, pp. 1-2", False),
        ("P4", "EMA AI Reflection Paper, section 2.3.6-2.3.7, pp. 7-8", False),
        ("P5", "FDA AI Regulatory Decision-Making (draft), section C, pp. 22-23", False),
    ],
    "statements": [
        (
            "Draft Annex 22 does not apply to Generative AI and Large Language Models (LLMs), and "
            "such models should not be used in critical GMP applications.",
            "P1, P2",
        ),
        (
            "Critical GMP applications are those with direct impact on patient safety, product "
            "quality or data integrity.",
            "P1, P2",
        ),
        (
            "In non-critical GMP applications, qualified and trained personnel should always be "
            "responsible for the outputs (human-in-the-loop).",
            "P2",
        ),
    ],  # fmt: skip
}


# --- Frame helpers ---------------------------------------------------------------------------------
def to_image(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames: list[Image.Image], durations: list[int], path: Path) -> Path:
    """Shared palette across frames keeps colours stable and the file small."""
    path.parent.mkdir(parents=True, exist_ok=True)
    from regqa.demo_gif import shared_palette

    palette = shared_palette(frames, 64)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(path, save_all=True, append_images=quantized[1:], duration=durations,
                      loop=0, optimize=True, disposal=1)  # fmt: skip
    return path


def ease(t: float) -> float:
    """Ease-out: fast start, gentle stop."""
    return 1 - (1 - t) ** 3


def growth(n: int = GROW) -> list[float]:
    return [ease((i + 1) / n) for i in range(n)]


def figure(title: str, subtitle: str = ""):
    fig, ax = plt.subplots(figsize=SIZE)
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.02, 0.885, subtitle, ha="left", fontsize=9.5, color=TEXT_2)
    return fig, ax


def _read(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


# --- 1. How it works -------------------------------------------------------------------------------
STAGES = ["Question", "Topic\nrouter", "Hybrid\nsearch", "Language\nmodel", "Code\ncheck", "Answer"]


def _pipeline(ax, active: int) -> None:
    xs = np.linspace(0.085, 0.915, len(STAGES))
    for i, (x, name) in enumerate(zip(xs, STAGES, strict=True)):
        done, now = i < active, i == active
        face = BLUE if now else ("#dbe8f8" if done else "#f1f5fa")
        edge = BLUE if (now or done) else "#c9d5e4"
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
            (x - 0.066, 0.78), 0.132, 0.16, boxstyle="round,pad=0.006,rounding_size=0.02",
            transform=ax.transAxes, facecolor=face, edgecolor=edge, linewidth=1.2))  # fmt: skip
        ax.text(x, 0.86, name, linespacing=1.1, transform=ax.transAxes, ha="center", va="center", fontsize=9,
                color="white" if now else INK, fontweight="bold" if now else "normal")  # fmt: skip
        if i < len(STAGES) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.072, 0.86), xytext=(x + 0.072, 0.86),
                        xycoords=ax.transAxes, arrowprops={"arrowstyle": "-|>", "lw": 1.1,
                        "color": BLUE if i < active else "#c9d5e4"})  # fmt: skip


def _panel(ax, heading: str, lines: list[tuple[str, str]]) -> None:
    """lines: (text, style) with style in {'body', 'cited', 'muted', 'ok', 'mark'}."""
    ax.text(0.02, 0.68, heading, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=INK, va="top")  # fmt: skip
    y = 0.58
    for text, style in lines:
        color = {"muted": TEXT_2, "ok": GREEN, "cited": INK}.get(style, TEXT)
        weight = "bold" if style in ("cited", "ok") else "normal"
        for j, chunk in enumerate(textwrap.wrap(text, 100)):
            bbox = ({"facecolor": "#fff1b8", "edgecolor": "none", "pad": 1.5}
                    if style == "mark" else None)  # fmt: skip
            ax.text(0.035 if j else 0.02, y, chunk, transform=ax.transAxes, fontsize=9.3,
                    color=color, fontweight=weight, va="top", bbox=bbox)  # fmt: skip
            y -= 0.075
        y -= 0.02


def how_it_works_frames() -> tuple[list[Image.Image], list[int]]:
    ex = EXAMPLE
    panels = [
        ("A specialist asks, in their own words", [(ex["question"], "body")]),
        ("A small ML model labels the topic (and warns if the question looks off-topic)",
         [(f"Topic: {ex['topic']}", "body"),
          ("Embeddings + logistic regression, trained on 547 labelled questions", "muted")]),
        ("Keyword + semantic search picks 5 of 1,378 guideline passages",
         [(f"{pid}  {label}", "body") for pid, label, _ in ex["passages"]]),
        ("Claude Haiku answers only from those passages, citing each statement",
         [(f"{text}  [{refs}]", "body") for text, refs in ex["statements"]]),
        ("Our code checks the model before anything is shown",
         [("Every citation is one of P1-P5: yes", "ok"), ("Every statement has a citation: yes",
          "ok"), ("Status consistent with the statements: yes", "ok"),
          ("Otherwise the answer is blocked. Every answer is written to an audit log.", "muted")]),
        ("The specialist reads a cited answer and verifies the source",
         [(f"{ex['statements'][0][0]}", "mark"),
          ("EU GMP Annex 22 (draft), section 10, pp. 1-2 and p. 2: open the PDF at the page",
           "cited"),
          ("The decision stays with the specialist.", "muted")]),
    ]  # fmt: skip
    frames, durations = [], []
    for i, (heading, lines) in enumerate(panels):
        fig, ax = plt.subplots(figsize=SIZE)
        ax.set_axis_off()
        fig.suptitle("How one question flows through the assistant", x=0.02, ha="left",
                     fontsize=13, fontweight="bold", color=INK)  # fmt: skip
        _pipeline(ax, i)
        _panel(ax, heading, lines)
        frames.append(to_image(fig))
        durations.append(HOLD_MS + 1500 if i == len(panels) - 1 else 2600)
    return frames, durations


# --- 2. Search ---------------------------------------------------------------------------------------
SEARCH = [("bm25", "Keywords (BM25)", GRAY), ("embeddings", "Embeddings", ORANGE),
          ("hybrid", "Hybrid (kept)", BLUE)]  # fmt: skip


def hit_curve(per_question: pd.DataFrame, max_k: int = 10) -> np.ndarray:
    ranks = per_question["first_relevant_rank"]
    return np.array([int((ranks <= k).sum()) for k in range(1, max_k + 1)])


def search_frames(reports: Path = REPORTS):
    curves = {key: hit_curve(pd.read_csv(reports / "retrieval" / f"{key}_gold_dev_per_question.csv"))
              for key, _, _ in SEARCH}  # fmt: skip
    n = len(pd.read_csv(reports / "retrieval" / "hybrid_gold_dev_per_question.csv"))
    ks = np.arange(1, 11)
    frames, durations = [], []
    steps = list(np.linspace(1, 10, 19)) + [10]
    for s in steps:
        fig, ax = figure(
            "Is the right guideline passage found?",
            f"{n} development questions · share with the right passage in the top k",
        )
        for key, label, color in SEARCH:
            mask = ks <= s
            ax.plot(ks[mask], curves[key][mask] / n, color=color, lw=2.4 if key == "hybrid" else 1.8,
                    marker="o", ms=4, label=f"{label}: top 10 = {curves[key][-1]}/{n}")  # fmt: skip
        ax.axvline(5, color=GRID, lw=1, zorder=0)
        ax.text(5.1, 0.975, "the model reads the top 5", color=TEXT_2, fontsize=8.5, va="top")
        ax.set_xlim(0.6, 10.4)
        ax.set_ylim(0.3, 1.0)
        ax.set_xticks(ks)
        ax.set_xlabel("k (passages kept)")
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax.legend(frameon=False, loc="lower right", fontsize=9)
        clean(ax, grid_axis="y")
        fig.subplots_adjust(top=0.82, bottom=0.14, left=0.08, right=0.97)
        frames.append(to_image(fig))
        durations.append(STEP_MS * 2)
    durations[-1] = HOLD_MS
    return frames, durations


# --- Bar animations (3, 4, 5) ------------------------------------------------------------------------
def bar_frames(title, subtitle, labels, values, colors, fmt, xmax, xlabel, note="", xpct=False):
    frames, durations = [], []
    for g in growth():
        fig, ax = figure(title, subtitle)
        y = np.arange(len(labels))[::-1]
        ax.barh(y, [v * g for v in values], color=colors, height=0.58)
        for yi, v in zip(y, values, strict=True):
            ax.text(v * g + xmax * 0.012, yi, fmt(v * g), va="center", color=TEXT, fontsize=11)  # fmt: skip
        ax.set_yticks(y, labels, fontsize=10)
        ax.set_xlim(0, xmax * 1.12)
        ax.set_xlabel(xlabel)
        clean(ax)
        if note:
            fig.text(0.02, 0.03, note, fontsize=9, color=TEXT_2)
        fig.subplots_adjust(top=0.80, bottom=0.2 if note else 0.14, left=0.41, right=0.97)
        if xpct:
            ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        frames.append(to_image(fig))
        durations.append(STEP_MS)
    durations[-1] = HOLD_MS
    return frames, durations


def honesty_frames(reports: Path = REPORTS):
    s = _read(reports / "answers" / "answers_dev_p1.1.json")["summary"]
    with_docs = s["unanswerable"]["correct_refusal"]
    without = s["baseline_no_retrieval"]["unanswerable_correct_refusal"]
    return bar_frames(
        'Does it say "not covered" when it should?',
        f"{s['n_questions_unanswerable']} unanswerable questions (off-topic, not in the documents, "
        "asking for a decision)",
        ["Same model, no documents", "Assistant with the guidelines"],
        [without, with_docs],
        [GRAY, BLUE],
        lambda v: f"{v:.0%}",
        1.0,
        "Correctly declined",
        note=f"Invented citations: {s['validation']['invented_citations']} in {s['n_calls']} "
        f"answers. Uncited statements: {s['validation']['uncited_statements']}.",
        xpct=True,
    )


def router_frames(reports: Path = REPORTS):
    r = {k: _read(reports / "router" / f"{k}.json") for k in
         ("router_tfidf_logreg", "router_embeddings_logreg", "router_ensemble")}  # fmt: skip
    t, e, b = r["router_tfidf_logreg"], r["router_embeddings_logreg"], r["router_ensemble"]
    n = e["meta"]["n_questions"] if "meta" in e and "n_questions" in e["meta"] else 547
    return bar_frames(
        "Topic router: which model labels questions best?",
        f"Macro-F1 on guidelines never seen in training (grouped cross-validation, {n} questions)",
        ["Always the most frequent topic", "TF-IDF + logistic regression",
         "Average of both", "Embeddings + logistic regression (kept)"],
        [t["majority"]["macro_f1"], t["cv"]["macro_f1"], b["cv"]["macro_f1"], e["cv"]["macro_f1"]],
        [GRAY, GRAY, GRAY, BLUE], lambda v: f"{v:.3f}", 1.0, "Macro-F1 (1.0 = every label right)",
        note=f"Valid questions wrongly flagged off-topic: TF-IDF {t['in_scope_flagged']}, "
        f"embeddings {e['in_scope_flagged']}.",
    )  # fmt: skip


def answers_frames(reports: Path = REPORTS):
    s = _read(reports / "answers" / "answers_dev_p1.1.json")["summary"]
    o = s["answerable"]["outcomes"]
    total = sum(o.values())
    return bar_frames(
        "What happened to the answerable questions?",
        f"{s['n_questions_answerable']} questions x {s['repeats']} repeats = {total} answers",
        ["Answered, citing the right passage", "Answered from other passages",
         "Declined: right passage not retrieved"],
        [o.get("answered_cites_gold", 0), o.get("answered_other_passages", 0),
         o.get("refused_gold_not_retrieved", 0)],
        [BLUE, GRAY, ORANGE], lambda v: f"{v:.0f}", total, "Answers",
        note="Every refusal came after a search miss: the model never cites a passage it was not "
        "given.",
    )  # fmt: skip


GIFS = {
    "how_it_works": how_it_works_frames,
    "search": search_frames,
    "honesty": honesty_frames,
    "router": router_frames,
    "answers": answers_frames,
}


def make_all(out_dir: Path = OUT_DIR) -> list[Path]:
    paths = []
    for name, build in GIFS.items():
        frames, durations = build()
        paths.append(save_gif(frames, durations, out_dir / f"{name}.gif"))
    return paths


def main() -> int:
    for path in make_all():
        kb = path.stat().st_size / 1024
        print(f"Wrote {path.relative_to(PROJECT_ROOT)} ({kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
