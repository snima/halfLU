#!/usr/bin/env python3
"""Draw the two figures of the sparse scaling experiment from data/sparse_scaling.csv.

Writes docs/assets/sparse-heatmap-{light,dark}.svg and sparse-sweep-{light,dark}.svg.
The heatmap uses the colour map and colour limits of Figure 4 of the paper, so a colour
means the same value in both. It is a new experiment, not Figure 4.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import halflu_style as S

ROOT = Path(__file__).resolve().parent.parent
MATRICES = ["b2_ss", "Chebyshev1", "Chebyshev2", "meg1", "orani678",
            "pores_2", "psmigr_1", "shermanACa", "west1505"]
RULES = ["DP", "GP", "ScaP", "PP", "ScPP", "RP", "CP"]
ERRORS = [("backward_error", "Backward", (-18.5, -3.66), range(-18, -3, 2)),
          ("forward_error", "Forward", (-14.4, 31.2), range(-10, 31, 10))]


def text_colour(rgb):
    linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb]
    luminance = np.dot((.2126, .7152, .0722), linear)
    return "#ffffff" if 1.05 / (luminance + .05) >= 2.6 else "#000000"


def heatmap(d, theme, c):
    dark = theme == "dark"
    empty, frame = ("#263340", c["muted"]) if dark else ("#eeeeee", "#000000")
    line, ink = (c["paper"], c["ink"]) if dark else ("#ffffff", "#000000")
    colours = matplotlib.colormaps["RdYlBu_r"]
    d = d[(d.set == "paper") & (d.theta == .5)]
    fig, axes = plt.subplots(2, 2, figsize=(S.WIDTH, 4.75))
    fig.subplots_adjust(left=.142, right=.888, top=.95, bottom=.112, wspace=.03, hspace=.22)
    for i, (column, title, (lo, hi), ticks) in enumerate(ERRORS):
        for j, (ds, label) in enumerate([("off", "FP16"), ("Alg5", "FP16+DS")]):
            ax = axes[i, j]
            table = d[d.ds == ds].pivot(index="matrix", columns="rule", values=column).loc[MATRICES, RULES]
            z = np.log10(table.clip(lower=1e-30)).to_numpy()
            ax.set_facecolor(empty)
            ax.grid(False)
            image = ax.pcolormesh(z, cmap=colours, vmin=lo, vmax=hi, zorder=1)
            for y in range(1, 9):
                ax.axhline(y, color=line, lw=.45, zorder=2)
            for x in range(1, 7):
                ax.axvline(x, color=line, lw=.45, zorder=2)
            for (y, x), v in np.ndenumerate(table.to_numpy()):
                if np.isfinite(v):
                    s = f"{v:.1e}"
                    ax.text(x + .5, y + .52, s, ha="center", va="center", zorder=3,
                            fontsize=6.1 if len(s) < 8 else 5.4,
                            color=text_colour(colours((np.clip(z[y, x], lo, hi) - lo) / (hi - lo))[:3]))
            ax.set(xlim=(0, 7), ylim=(9, 0))
            ax.set_xticks(np.arange(7) + .5, RULES)
            ax.set_yticks(np.arange(9) + .5, MATRICES if j == 0 else [""] * 9)
            ax.tick_params(length=2.2 if j == 0 else 0, width=.65, pad=2, color=frame, labelcolor=ink)
            ax.tick_params(axis="x", length=2.2)
            for spine in ax.spines.values():
                spine.set(visible=True, color=frame, linewidth=.8)
            ax.set_title(f"({'abcd'[2 * i + j]}) {title}: {label}" r", $\theta=0.5$", loc="center", color=ink)
            if i:
                ax.set_xlabel("Pivoting method", color=ink)
            if j == 0:
                ax.set_ylabel("Matrix", color=ink)
        box = axes[i, 1].get_position()
        bar = fig.colorbar(image, cax=fig.add_axes([box.x1 + .012, box.y0, .017, box.height]), ticks=list(ticks))
        bar.outline.set(linewidth=.8, edgecolor=frame)
        bar.ax.tick_params(length=2.2, width=.65, pad=2, color=frame, labelcolor=ink)
        bar.set_label("log10(value)", color=ink, labelpad=2)
    fig.text(.142, .008, "New experiment (December 2026), not Figure 4 of the paper. "
             "Grey: no finite result. FP16+DS: Algorithm 5.", fontsize=7, color=c["muted"], va="bottom")
    return fig


def sweep(d, theme, c):
    fig, axes = plt.subplots(1, 2, figsize=(S.WIDTH, 2.35), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.91, bottom=.285, wspace=.07)
    lines = [("off", "FP16, no DS", c["neutral"], "o", (0, (4, 2))),
             ("Alg4", "DS, diagonal trigger (Alg. 4)", c["ScaP"], "^", "-"),
             ("Alg5", "DS, pre-update guard (Alg. 5)", c["DP"], "s", "-")]
    panels = [("paper", "(a) the paper’s 9 matrices, 63 runs"), ("further", "(b) 170 further matrices, 1190 runs")]
    for ax, (name, title) in zip(axes, panels):
        ax.axvline(.1, color=c["muted"], lw=.6, ls=(0, (1, 2)), zorder=1)
        ax.text(.093, 2, r"suggested $\theta$", ha="right", va="bottom", fontsize=7, color=c["muted"])
        for ds, label, colour, marker, style in lines:
            s = d[(d.set == name) & (d.ds == ds)].groupby("theta").finite.mean() * 100
            ax.plot(s.index, s, color=colour, marker=marker, ls=style, label=label, zorder=3, clip_on=False)
        ax.set_xscale("log")
        ticks = [.002, .01, .05, .1, .25, .5, 1]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set(xlim=(.0017, 1.12), ylim=(0, 102), title=title, yticks=range(0, 101, 25))
        ax.set_xlabel(r"input scale $\theta$ (largest entry is 65504$\,\theta$)")
    axes[0].set_ylabel("finite refined solves (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, columnspacing=1.6,
               handlelength=2.2, bbox_to_anchor=(.52, -.015))
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=ROOT / "docs" / "assets")
    out = p.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "sparse_scaling.csv")
    data = data[data.input.str.startswith("theta")]
    data["theta"] = data.input.str.split("=").str[1].astype(float)
    data["finite"] = data.backward_error.notna()
    for theme in ("light", "dark"):
        colours = S.apply(theme)
        for name, draw in (("sparse-heatmap", heatmap), ("sparse-sweep", sweep)):
            fig = draw(data, theme, colours)
            S.save(fig, out / name, theme)
            plt.close(fig)
    print(f"Wrote 4 figures to {out}")
