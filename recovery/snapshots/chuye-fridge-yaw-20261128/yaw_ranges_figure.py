"""Range plot: per-row yaw rates of real human data vs. the inherited source yaw normalizer.

usage: python yaw_ranges_figure.py yaw_analysis.json out.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HZ = 60.0
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"            # reference palette slots 1-2 (light)
r2d = lambda x: float(np.rad2deg(x) * HZ)      # rad/row -> deg/s

a = json.load(open(sys.argv[1]))
rows = [  # label, color, q01, q99, min, max, center
    ("Fridge, head heading (raw)\n72 takes, 11-26", BLUE, a["raw"]["q01"], a["raw"]["q99"], a["raw"]["min"], a["raw"]["max"], None),
    ("Fridge, base-smoothing-style\n(0.5 Hz head heading)", BLUE, a["bs"]["q01"], a["bs"]["q99"], a["bs"]["min"], a["bs"]["max"], None),
    ("Cart target fit, 11-08\n97 recordings", BLUE, -0.009444447234272957, 0.010612942278385162, -0.04793645069003105, 0.042137667536735535, None),
    ("Inherited source normalizer\n(Cart BS fine-tune)", ORANGE, None, None, -0.2513849139213562, 0.29471123218536377, 0.021663665771484375),
]

fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), dpi=200, gridspec_kw=dict(height_ratios=[1, 1], hspace=0.7))
fig.subplots_adjust(top=0.83, bottom=0.15)
fig.patch.set_facecolor(SURFACE)
for ax, lim, ticks in [(axes[0], 1150, [-1000, -500, 0, 500, 1000]), (axes[1], 190, [-150, -100, -50, 0, 50, 100, 150])]:
    ax.set_facecolor(SURFACE)
    for i, (label, c, q1, q9, lo, hi, ctr) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([r2d(lo), r2d(hi)], [y, y], color=c, lw=2, solid_capstyle="round", zorder=3)
        if q1 is not None:
            ax.plot([r2d(q1), r2d(q9)], [y, y], color=c, lw=9, solid_capstyle="round", zorder=4)
        if ctr is not None:
            ax.scatter([r2d(ctr)], [y], s=60, color=c, edgecolors=SURFACE, linewidths=2, zorder=5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}".replace("-", "\u2212") for t in ticks])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5, color=TEXT)
    ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
    ax.axvline(0, color="#bdbdbd", lw=1, zorder=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="both", length=0, colors=TEXT2, labelsize=8.5)
    ax.tick_params(axis="y", colors=TEXT)
    ax.set_xlabel("yaw rate per 60 Hz row, deg/s", fontsize=8.5, color=TEXT2)

ax0, ax1 = axes
ax0.set_title("Full range: the inherited normalizer spans about ±1,000°/s", loc="left", fontsize=10, color=TEXT, pad=6)
ax0.annotate("min −864", (r2d(-0.2513849139213562), 0), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=TEXT2)
ax0.annotate("max +1,013", (r2d(0.29471123218536377), 0), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=TEXT2)
ax0.annotate("all real data sits here", (0, 2), xytext=(60, 14), textcoords="offset points", ha="left", fontsize=8, color=TEXT2,
             arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
ax1.set_title("Zoom to ±190°/s: real human turning", loc="left", fontsize=10, color=TEXT, pad=6)
ax1.annotate(f"normalized 0 = +{r2d(0.021663665771484375):.0f}°/s", (r2d(0.021663665771484375), 0), xytext=(8, 7),
             textcoords="offset points", ha="left", fontsize=8, color=TEXT2)
ax1.annotate(f"max |rate| {max(abs(r2d(a['raw']['min'])), abs(r2d(a['raw']['max']))):.0f}°/s", (r2d(a["raw"]["min"]), 3),
             xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8, color=TEXT2)

# encoding key (not a series legend: rows are labelled on the axis)
fig.text(0.125, 0.015, "Thick bar = 1st–99th percentile   ·   thin line = min–max   ·   dot = normalizer center (maps to normalized 0)",
         fontsize=8, color=TEXT2)
fig.suptitle("Per-row yaw: real human turning vs. the yaw normalizer the Cart fine-tune inherited",
             x=0.125, ha="left", y=0.99, fontsize=11.5, color=TEXT, fontweight="bold")
fig.text(0.125, 0.94, "A normalized error of 0.01 is 9.4°/s of rotation under the inherited scale, 0.36°/s under a fridge-fit scale.",
         fontsize=8.5, color=TEXT2)
fig.savefig(sys.argv[2], facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
print("saved", sys.argv[2])
