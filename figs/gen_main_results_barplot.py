"""
Generates figs/main_results_barplot.pdf (and .png)

LaTeX caption suggestion:
  Main experimental results across five configurations. DANN without augmentation
  maximizes MINDS-Libras Top-1, while DANN with standard augmentation is the most
  balanced configuration across MINDS-Libras and V-Librasil retrieval.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

# ── Data ──────────────────────────────────────────────────────────────────────
labels = ["CE", "Base", "Aug", "DANN", "DANN+Aug"]
n = len(labels)

data = {
    "MINDS Top-1":      [76.1, 90.2, 86.1, 89.5, 86.8],
    "V-Librasil R@1":   [ 1.9,  5.8,  6.0,  6.0,  6.9],
    "V-Librasil R@5":   [ 6.0, 15.1, 15.6, 14.8, 17.0],
}
errs = {
    "MINDS Top-1":      [2.3, 0.7, 0.8, 0.0, 1.0],
    "V-Librasil R@1":   [0.2, 0.7, 0.4, 0.5, 0.3],
    "V-Librasil R@5":   [0.4, 1.3, 0.8, 0.7, 0.7],
}

# best-in-metric index (used for subtle highlight)
best_idx = {
    "MINDS Top-1":    1,   # Baseline (no aug)
    "V-Librasil R@1": 4,   # DANN+Aug
    "V-Librasil R@5": 4,   # DANN+Aug
}

# ── Palette ───────────────────────────────────────────────────────────────────
# Neutral greys for CE / Base / Aug; accent for DANN and DANN+Aug
BASE_COLOR   = "#8fa8c8"   # steel blue-grey (baseline family)
CE_COLOR     = "#b0b8c1"   # light grey (CE only)
AUG_COLOR    = "#a8becc"   # slightly lighter blue-grey
DANN_COLOR   = "#4a7fb5"   # stronger blue (DANN)
DANNP_COLOR  = "#2a5f8f"   # deep blue (DANN+Aug — best overall)

bar_colors = [CE_COLOR, BASE_COLOR, AUG_COLOR, DANN_COLOR, DANNP_COLOR]
edge_colors = ["#6d7f8a"] * n

# ── Layout ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.0), dpi=150)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

x = np.arange(n)
bar_w = 0.58

for ax, (title, vals) in zip(axes, data.items()):
    err = errs[title]
    best = best_idx[title]

    bars = ax.bar(
        x, vals,
        width=bar_w,
        color=bar_colors,
        edgecolor=edge_colors,
        linewidth=0.6,
        yerr=err,
        error_kw=dict(elinewidth=1.0, ecolor="#444", capsize=3, capthick=1.0),
        zorder=3,
    )

    # subtle highlight: thicker edge + slight hatch on best bar
    bars[best].set_edgecolor("#1a3f60")
    bars[best].set_linewidth(1.6)

    # value labels above each bar
    for i, (bar, v, e) in enumerate(zip(bars, vals, err)):
        ypos = v + e + (0.6 if title == "MINDS Top-1" else 0.15)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            ypos,
            f"{v:.1f}",
            ha="center", va="bottom",
            fontsize=7.2,
            color="#1a1a1a",
            fontweight="bold" if i == best else "normal",
        )

    # axes formatting
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=4)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#cccccc", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)

    # y limits: start slightly below min, end with room for labels
    vmin = min(vals)
    vmax = max(v + e for v, e in zip(vals, err))
    margin_top = (vmax - vmin) * 0.30
    margin_bottom = (vmax - vmin) * 0.08
    ylo = max(0, vmin - margin_bottom)
    ax.set_ylim(ylo, vmax + margin_top)

    # y label only on leftmost
    if ax is axes[0]:
        ax.set_ylabel("Accuracy (%)", fontsize=8.0)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_patches = [
    mpatches.Patch(facecolor=CE_COLOR,   edgecolor="#6d7f8a", label="CE only"),
    mpatches.Patch(facecolor=BASE_COLOR, edgecolor="#6d7f8a", label="Baseline"),
    mpatches.Patch(facecolor=AUG_COLOR,  edgecolor="#6d7f8a", label="+ Std Aug"),
    mpatches.Patch(facecolor=DANN_COLOR, edgecolor="#1a3f60", linewidth=1.6, label="+ DANN"),
    mpatches.Patch(facecolor=DANNP_COLOR,edgecolor="#1a3f60", linewidth=1.6, label="DANN + Aug"),
]
fig.legend(
    handles=legend_patches,
    loc="lower center",
    ncol=5,
    fontsize=7.5,
    frameon=False,
    bbox_to_anchor=(0.5, -0.08),
    handlelength=1.2,
    handleheight=0.9,
    columnspacing=1.0,
)

plt.tight_layout(rect=[0, 0.06, 1, 1])

# ── Save ──────────────────────────────────────────────────────────────────────
out_dir = Path(__file__).parent
pdf_path = out_dir / "main_results_barplot.pdf"
png_path = out_dir / "main_results_barplot.png"

fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
fig.savefig(png_path, bbox_inches="tight", dpi=300)
print(f"Saved: {pdf_path}")
print(f"Saved: {png_path}")
