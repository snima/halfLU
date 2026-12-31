"""Shared figure style for the halfLU project page, the README and the paper correction.

    import halflu_style as S
    c = S.apply("light")            # "light" or "dark" for the page, "print" for the paper (white background)
    fig, ax = plt.subplots(figsize=(S.WIDTH, 2.6))
    S.save(fig, "name", "light")    # name-light.svg / name-dark.svg / name.pdf

One font everywhere: Libertinus Serif, the successor of the Linux Libertine that acmart uses, with matching math ($\\theta$).
One size everywhere: draw at S.WIDTH, the text width of acmsmall (5.47 in); body text is 8 pt, never below 7 pt.
The three-colour order and the sequential ramp are readable with colour-vision deficiency; markers repeat what the colour says.
"""
import os
import re
import matplotlib as mpl
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

WIDTH = 5.47                                   # inches, \textwidth of acmsmall
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
for _f in ("Regular", "Italic", "SemiBold", "Bold"):
    fm.fontManager.addfont(os.path.join(_DIR, f"LibertinusSerif-{_f}.ttf"))

THEMES = {
    "light": dict(paper="#FBFAF7", ink="#243B53", muted="#52646f", grid="#dfe3e6",
                  DP="#2A6CA8", GP="#2E7D32", ScaP="#C2801A", neutral="#5d6f80",
                  empty="#eceae5", fill="#2A6CA8", on_fill="#ffffff"),
    "dark": dict(paper="#141d27", ink="#e7edf3", muted="#a9b8c6", grid="#2b3743",
                 DP="#5A9BD8", GP="#3FA37A", ScaP="#C98A2B", neutral="#9fb0c0",
                 empty="#1e2935", fill="#5A9BD8", on_fill="#0f1822"),
}
THEMES["print"] = dict(THEMES["light"], paper="#ffffff", ink="#1a1a1a", muted="#404a52", empty="#f0f0ee")

# Marker shape repeats the identity that colour carries.
MARKERS = {"DP": "s", "GP": "D", "ScaP": "^", "PP": "o", "ScPP": "v", "RP": "P", "CP": "X"}
# One hue, lightness strictly monotone: small values recede into the background, large values stand out.
RAMP = {"light": ["#e6eff7", "#9dc0de", "#4f8cc0", "#235a90", "#0c2c4e"],
        "dark": ["#22384d", "#34648f", "#5590c6", "#94c2ea", "#e6f2fc"]}
RAMP["print"] = RAMP["light"]


def apply(theme):
    """Set matplotlib defaults for one theme and return its colours."""
    c = THEMES[theme]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Libertinus Serif", "Linux Libertine O", "DejaVu Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "Libertinus Serif", "mathtext.it": "Libertinus Serif:italic",
        "mathtext.bf": "Libertinus Serif:bold", "mathtext.fallback": "stix",
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "normal", "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
        "axes.titlelocation": "left", "axes.titlepad": 5, "axes.labelpad": 3,
        "figure.facecolor": c["paper"], "axes.facecolor": c["paper"], "savefig.facecolor": c["paper"],
        "text.color": c["ink"], "axes.titlecolor": c["ink"], "axes.labelcolor": c["ink"],
        "xtick.color": c["muted"], "ytick.color": c["muted"], "axes.edgecolor": c["muted"], "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": c["grid"], "grid.linewidth": 0.5, "axes.axisbelow": True,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "lines.linewidth": 1.3, "lines.markersize": 4.6, "lines.markeredgecolor": c["paper"], "lines.markeredgewidth": 0.7,
        "legend.frameon": False, "hatch.linewidth": 0.5, "hatch.color": c["grid"],
        "svg.fonttype": "path", "svg.hashsalt": "halflu", "pdf.fonttype": 42, "axes.unicode_minus": True,
    })
    return c


def cmap(theme):
    """Sequential colour map for heatmaps."""
    m = LinearSegmentedColormap.from_list("halflu", RAMP[theme]); m.set_bad((0, 0, 0, 0)); return m


def ink_on(colour):
    """Black-ish or white text, whichever has the higher contrast on this fill."""
    L = sum(w * (v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4) for w, v in zip((.2126, .7152, .0722), colour))
    return "#ffffff" if 1.05 / (L + .05) >= (L + .05) / .0593 else "#14202c"


def save(fig, name, theme):
    if theme == "print": fig.savefig(f"{name}.pdf", metadata={"CreationDate": None})
    else:
        # plain drawings only: no metadata block and no comments in the file
        path = f"{name}-{theme}.svg"
        fig.savefig(path, metadata=dict.fromkeys(("Date", "Creator", "Format", "Type")))
        with open(path, encoding="utf-8") as f: text = f.read()
        with open(path, "w", encoding="utf-8") as f: f.write(re.sub(r"\s*<!--.*?-->|\s*<metadata>.*?</metadata>", "", text, flags=re.S))
