"""Shared style for the manual's figures (doc/figures), made by the notebooks here.

Colors are assigned by what they stand for, and the same thing has the same
color in every figure: each reading of a sampled spectrum has its own. The
palette is the categorical reference palette of the dataviz guidelines, in
its fixed order; text and axes stay in neutral inks.
"""

from pathlib import Path

import matplotlib as mpl

__all__ = ["COLORS", "FIGURES", "GRAY", "READING_COLORS", "TEXT", "TEXT2", "save", "setup"]

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# the categorical palette, in its fixed order (light surface)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# one color per reading, in every figure
READING_COLORS = {"bandlimited": COLORS[0], "cubic": COLORS[1], "linear": COLORS[2],
                  "constant": COLORS[3], "bandlimited-average": COLORS[4]}
# neutral inks: text, secondary text, and the truth or reference curves
TEXT, TEXT2, GRAY = "#191919", "#666666", "#9c9c9c"


def setup():
    """Matplotlib settings for every figure: thin lines, recessive grid and axes."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.5,
        "lines.markersize": 4,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": "#ececec",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
    })


def save(fig, name):
    """Write ``fig`` to doc/figures/``name``."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight")
