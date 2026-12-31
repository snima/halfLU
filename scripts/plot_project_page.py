#!/usr/bin/env python3
"""Draw the figures of the project page and README from the CSV files in data/.

Every figure is written twice, for the light and the dark theme:
    docs/assets/<name>-light.svg, docs/assets/<name>-dark.svg
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import halflu_style

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def ki(n):
    return "512" if n == 512 else str(n) if n < 1024 else f"{n // 1024}Ki"


def overhead(c):
    d = pd.read_csv(DATA / "benchmark_results_custom_order.csv")
    x = range(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    panels = [("Proposed rules", ["DP", "GP", "ScaP"]), ("Classical rules", ["ScPP", "RP", "CP"])]
    dashes = {"ScPP": ":", "RP": "--", "CP": "-"}
    for ax, (title, rules) in zip(axes, panels):
        for m in rules:
            ax.plot(x, d[f"{m}_overhead_pct"], dashes.get(m, "-"), color=c.get(m, c["neutral"]),
                    marker=halflu_style.MARKERS[m], label=m,
                    markersize=9.5 if m in ("RP", "CP") else 7.5, clip_on=False)
        ax.set_title(title)
        ax.set_xticks(x, [ki(n) for n in d.n])
        ax.set_xlabel("Matrix order n")
        ax.set_ylim(0, 8)
        ax.legend(loc="upper right", ncols=3)
    axes[0].set_ylabel("Extra time over PP (%)")
    return fig


def throughput(c):
    d = pd.read_csv(DATA / "benchmark_results_custom_order.csv")
    fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
    bars = ax.bar(range(len(d)), d.pp_tflops, width=0.34, color=c["fill"])
    ax.bar_label(bars, [f"{v:.2f}" if v >= 1 else f"{v:.3f}" for v in d.pp_tflops],
                 padding=4, color=c["ink"])
    ax.set_xticks(range(len(d)), [ki(n) for n in d.n])
    ax.set_xlabel("Matrix order n")
    ax.set_ylabel("Partial pivoting (TFLOPS)")
    ax.set_ylim(0, 44)
    return fig


def range_completion(c):
    d = pd.read_csv(DATA / "nla_final_configurations.csv")
    d = d[d.family == "graded_wide"]
    old = d[d.variant == "oracle"].set_index("n").sort_index()
    new = d[d.variant == "predictive"].set_index("n").sort_index()
    rows = [("Check after each panel: run finishes", old.completed_count),
            ("Predictive guard: run finishes", new.completed_count),
            ("Predictive guard: residual below 1", new.accepted_count)]
    fig, ax = plt.subplots(figsize=(10, 2.7), layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("h", [c["empty"], c["fill"]])
    for i, (_, s) in enumerate(rows):
        for j, v in enumerate(s):
            ax.add_patch(plt.Rectangle((j - .47, i - .44), .94, .88, color=cmap(v / 3), lw=0))
            ax.text(j, i, f"{v}/3", ha="center", va="center",
                    color=c["on_fill"] if v >= 2 else c["ink"])
    ax.set_xlim(-.5, len(new) - .5)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_xticks(range(len(new)), [ki(n) for n in new.index])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", labelcolor=c["ink"])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Matrix order n")
    return fig


def precision(c):
    d = pd.read_csv(DATA / "nla_extension_configurations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (fam, title) in zip(axes, [("iid_random", "Random entries"),
                                       ("graded_wide", "Graded, wide range")]):
        for blocking, label, colour, mark in [
                ("blocked_fp16", "FP16 accumulation", c["ScaP"], "o"),
                ("blocked_fp32_accumulate", "FP32 accumulation", c["DP"], "s")]:
            s = d[(d.family == fam) & (d.blocking == blocking)].sort_values("n")
            ax.plot(s.n, s.fro_residual, color=colour, marker=mark, label=label)
        ax.axhline(1, color=c["muted"], lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.text(512, 1.12, "Residual as large as the matrix", color=c["muted"], fontsize=10)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ticks = [512, 2048, 8192, 20480, 61440]
        ax.set_xticks(ticks, [ki(n) for n in ticks])
        ax.set_title(title)
        ax.set_xlabel("Matrix order n")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Relative residual of the factors")
    return fig


def dp_sensitivity(c):
    d = pd.read_csv(DATA / "dp_sensitivity_full_summary.csv")
    t = d[d.w == 6].sort_values("tau")
    w = d[(d.tau - 1.01).abs() < 1e-4].sort_values("w")
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    a, b, e, f = ax.flat
    x = range(len(t))
    for col, label, colour, mark in [("trigger_pct", "Near tie found", c["DP"], "s"),
                                     ("sub_pct", "Column replaced", c["GP"], "D"),
                                     ("fallback_pct", "Fell back to PP", c["ScaP"], "^")]:
        a.plot(x, t[col], color=colour, marker=mark, label=label)
    a.set_title("How often DP acts")
    a.set_ylabel("Share of steps (%)")
    a.legend(loc="upper left")
    b.plot(x, t.avg_scans, color=c["DP"], marker="s")
    b.set_title("Extra columns scanned per step")
    f.plot(x, t.residual_gmean * 1e3, color=c["DP"], marker="s")
    f.set_ylim(0, 4)
    f.set_title("Factor residual, geometric mean (×10⁻³)")
    e.plot(range(len(w)), w.fallback_pct, color=c["ScaP"], marker="^")
    e.set_xticks(range(len(w)), w.w)
    e.set_ylim(0)
    e.set_xlabel("Lookahead depth w  (τ = 1.01)")
    e.set_title("Steps that fall back to PP (%)")
    for q in (a, b, f):
        q.set_xticks(x, [f"{v:g}" for v in t.tau])
        q.set_xlabel("Threshold τ  (w = 6)")
        q.axvline(list(t.tau.round(4)).index(1.01), color=c["muted"], lw=1.5, ls=(0, (6, 4)), zorder=1)
    e.axvline(list(w.w).index(6), color=c["muted"], lw=1.5, ls=(0, (6, 4)), zorder=1)
    return fig


FIGURES = {"overhead": overhead, "throughput": throughput, "range-completion": range_completion,
           "precision": precision, "dp-sensitivity": dp_sensitivity}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "docs" / "assets")
    out = p.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    for theme in halflu_style.THEMES:
        colours = halflu_style.apply(theme)
        for name, draw in FIGURES.items():
            fig = draw(colours)
            fig.savefig(out / f"{name}-{theme}.svg", metadata={"Date": None})
            plt.close(fig)
    print(f"Wrote {2 * len(FIGURES)} figures to {out}")
