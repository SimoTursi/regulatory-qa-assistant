"""Shared look for every report figure: one style, so all charts in the project read the same.

Rules (from the data-viz method used here): one hue for magnitude (blue ramp), gray for reference
values, a second fixed hue only when two series must be told apart; text in neutral inks; values
written on the marks so nothing depends on colour alone; thin grid, no top/right frame.
Static PNGs only (README, docs): no interactivity needed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE = "#257de0"  # categorical slot 1
ORANGE = "#f47230"  # categorical slot 2 (only for a second series)
GRAY = "#b3b3b3"  # reference values (floors, baselines)
DARK = "#191919"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
             "#0e3d7e"]  # fmt: skip

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "figure.dpi": 150,
    }
)


def clean(ax, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbars(ax, labels, values, colors, fmt="{:.2f}", xmax=1.0) -> None:
    """Horizontal bars, first label on top, value written at the end of each bar."""
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.6)
    for yi, v in zip(y, values, strict=True):
        ax.text(v + xmax * 0.01, yi, fmt.format(v), va="center", color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax * 1.12)
    ax.tick_params(axis="y", length=0)
    clean(ax)


def title(fig, text: str) -> None:
    """Title aligned with the figure's left edge (long tick labels push the axes right)."""
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold")


def save(fig, path: Path) -> Path:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def md_image(path: Path, relative_to: Path, alt: str) -> str:
    """Markdown image link relative to the report that embeds it (renders on GitHub)."""
    return f"![{alt}]({path.relative_to(relative_to).as_posix()})"
