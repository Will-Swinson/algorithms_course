"""Shared matplotlib style for every experiment chart.

* **Categorical colours**, assigned in a fixed order and never cycled.
  The order was validated for colour-vision deficiency: adjacent ΔE ≥ 11.8
  in OKLab ×100, normal-vision ΔE ≥ 20.5.
* A **single-hue blue ramp** for magnitude (heatmaps).
* Thin marks: 2 px lines, ≥ 8 px markers that differ per series as a
  secondary encoding.
* Solid hairline grids, no top/right spines, and a legend whenever two
  or more series are shown.

Several light categorical slots sit below 3:1 contrast on white, so every
chart has a matching table in ``analysis/tables``.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = [
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)


def apply_style() -> None:
    """Install the house style into matplotlib's rcParams."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#bdbdbd",
            "axes.linewidth": 0.8,
            "axes.labelcolor": TEXT,
            "axes.titlesize": 11.5,
            "axes.titleweight": "semibold",
            "axes.titlecolor": TEXT,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": matplotlib.cycler(color=SERIES),
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 6.5,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        }
    )


def series(i: int) -> dict[str, str]:
    """Colour and marker of categorical slot ``i`` (0-based, at most 7)."""
    if not 0 <= i < len(SERIES):
        raise ValueError("more than 8 series: fold into 'Other' or facet")
    return {"color": SERIES[i], "marker": MARKERS[i]}


def save(fig: plt.Figure, path: str, note: str | None = None) -> str:
    """Save a figure as PNG (and close it).

    Args:
        fig: The figure.
        path: Output path (``.png``).
        note: Optional footnote (data source / conditions) at bottom left.

    Returns:
        The path written.
    """
    if note:  # below the axes area, so it never collides with an x-axis label
        fig.text(0.01, -0.01, note, fontsize=7.5, color=TEXT_2, ha="left", va="top")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
