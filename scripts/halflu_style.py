"""Shared figure theme for the halfLU project page and README.

The colours are the design tokens of docs/index.html, so figures and page match
in both the light and the dark theme. Import this module from any new plotting
script instead of setting colours locally.
"""

import matplotlib as mpl

THEMES = {
    "light": dict(paper="#FBFAF7", ink="#243B53", muted="#5d6f80", grid="#dfe3e6",
                  DP="#2A6CA8", GP="#2E7D32", ScaP="#C2801A", neutral="#5d6f80",
                  empty="#e6e9ec", fill="#2A6CA8", on_fill="#ffffff"),
    "dark": dict(paper="#141d27", ink="#e7edf3", muted="#9fb0c0", grid="#2b3743",
                 DP="#5A9BD8", GP="#3FA37A", ScaP="#C98A2B", neutral="#9fb0c0",
                 empty="#26323e", fill="#5A9BD8", on_fill="#0f1822"),
}

# Marker shape repeats the identity that colour carries.
MARKERS = {"DP": "s", "GP": "D", "ScaP": "^", "PP": "o", "ScPP": "v", "RP": "P", "CP": "X"}


def apply(theme):
    """Set matplotlib defaults for one theme and return its colours."""
    c = THEMES[theme]
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 10,
        "figure.facecolor": c["paper"], "axes.facecolor": c["paper"],
        "savefig.facecolor": c["paper"],
        "text.color": c["ink"], "axes.titlecolor": c["ink"],
        "axes.labelcolor": c["muted"], "xtick.color": c["muted"], "ytick.color": c["muted"],
        "axes.edgecolor": c["grid"], "axes.linewidth": 1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": c["grid"],
        "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "lines.linewidth": 2, "lines.markersize": 7.5,
        "lines.markeredgecolor": c["paper"], "lines.markeredgewidth": 1.4,
        "legend.frameon": True, "legend.facecolor": c["paper"], "legend.edgecolor": c["paper"],
        "legend.framealpha": 1, "legend.fontsize": 10,
        "svg.fonttype": "path", "svg.hashsalt": "halflu",
    })
    return c
