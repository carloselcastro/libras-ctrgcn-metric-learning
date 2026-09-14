#!/usr/bin/env python3
"""
Generates figs/realtime_eval.pdf (+ .png) from the real measurements in
results/analysis/realtime/ (benchmark_realtime_videos.py).

Empirical real-time evidence on real MINDS videos. Three clean panels:
  (a) per-frame latency vs the 30 fps budget  -> proves it keeps up live
  (b) a few real-time test examples (true -> pred)
  (c) distribution of the real-time factor over all videos

English labels (the paper is in English). Uses constrained_layout to avoid
any overlap.

Usage: python figs/realtime_eval.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results/analysis/realtime"
df = pd.read_csv(DATA / "per_video.csv")
S = json.loads((DATA / "summary.json").read_text())

mp_ms   = S["mp_per_frame_ms"]["mean"]
mp_std  = S["mp_per_frame_ms"]["std"]
inf_ms  = S["inference_ms"]["mean"]
rtf     = S["realtime_factor"]
N       = S["n_videos"]
acc     = S["accuracy_closedset"]
BUDGET  = 1000.0 / 30.0          # 33.3 ms per frame at 30 fps
# inference is run once per 60-frame window -> amortized cost per frame
inf_amort = inf_ms / 60.0

# palette
C_MP, C_INF, C_BUD = "#4a7fb5", "#e0a458", "#555555"
C_OK, C_ERR, C_HIST = "#2e7d32", "#c62828", "#6f9fcd"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                     "axes.titleweight": "bold"})

fig = plt.figure(figsize=(12, 3.6), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.0])

# ── (a) per-frame latency vs 30 fps budget ────────────────────────────────────
ax = fig.add_subplot(gs[0])
ax.barh(0, mp_ms, color=C_MP, height=0.46, label="MediaPipe (pose + hands)",
        xerr=mp_std, error_kw=dict(ecolor="#27496b", capsize=3, lw=1))
ax.barh(0, inf_amort, left=mp_ms, color=C_INF, height=0.46,
        label="Model (amortized)")
ax.axvline(BUDGET, color=C_BUD, ls="--", lw=1.4)
ax.annotate("30 fps budget\n33.3 ms", xy=(BUDGET, 0.30), xytext=(BUDGET + 1.5, 0.34),
            fontsize=8, color=C_BUD, va="center", fontweight="bold")
used = mp_ms + inf_amort
ax.text(used + 0.6, 0, f"{used:.0f} ms/frame", va="center", fontsize=8.5,
        fontweight="bold")
ax.set_xlim(0, 40); ax.set_ylim(-0.6, 0.7)
ax.set_yticks([]); ax.set_xlabel("milliseconds per frame")
ax.set_title("(a) Per-frame latency vs real-time budget")
ax.legend(fontsize=7.5, loc="lower right", framealpha=0.95)

# ── (b) real-time test examples ───────────────────────────────────────────────
ax = fig.add_subplot(gs[1]); ax.axis("off")
ax.set_title("(b) Real-time test examples", loc="center")
ok = df[df["correct"]]; err = df[~df["correct"]]
ex = []
if len(ok): ex.append(ok.iloc[0])
if len(ok) > 1: ex.append(ok.iloc[len(ok) // 2])
if len(err): ex.append(err.iloc[0])
while len(ex) < 3 and len(df) > len(ex):
    ex.append(df.iloc[len(ex)])
ys = [0.80, 0.48, 0.16]
for r, y in zip(ex[:3], ys):
    col = C_OK if r["correct"] else C_ERR
    mark = "✓" if r["correct"] else "✗"
    ax.text(0.04, y, mark, color=col, fontsize=15, fontweight="bold", va="center")
    ax.text(0.15, y + 0.045, f"{r['true']}  →  {r['pred']}", fontsize=10,
            va="center", color=col, fontweight="bold")
    ax.text(0.15, y - 0.055,
            f"{r['n_frames']} frames  ·  {r['duration_s']:.1f} s  ·  "
            f"{r['realtime_factor']:.2f}× RT  ·  {r['inference_ms']:.0f} ms infer",
            fontsize=7.5, va="center", color="#444")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)

# ── (c) real-time factor distribution ─────────────────────────────────────────
ax = fig.add_subplot(gs[2])
ax.hist(df["realtime_factor"], bins=12, color=C_HIST, edgecolor="white")
ymax = ax.get_ylim()[1]
ax.axvline(1.0, color="k", ls="--", lw=1.4)
ax.annotate("real time", xy=(1.0, ymax * 0.96), xytext=(0.905, ymax * 0.96),
            fontsize=8, va="top", fontweight="bold",
            arrowprops=dict(arrowstyle="->", lw=1))
ax.axvline(rtf["mean"], color=C_ERR, lw=1.6)
ax.text(rtf["mean"] + 0.004, ymax * 0.60, f"mean {rtf['mean']:.2f}×",
        fontsize=8, color=C_ERR, fontweight="bold")
ax.set_xlabel("real-time factor  (sign duration / processing time)")
ax.set_ylabel("number of videos")
ax.set_title(f"(c) Real-time factor (N={N})")

fig.suptitle(
    f"Real-time evaluation on {N} real MINDS videos (1080p, laptop RTX 3050)   |   "
    f"MediaPipe {mp_ms:.0f}±{mp_std:.0f} ms/frame · model {inf_ms:.0f} ms · "
    f"closed-set acc {acc*100:.0f}%",
    fontsize=9, fontweight="bold")

for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"figs/realtime_eval.{ext}", dpi=160, bbox_inches="tight")
print("Saved figs/realtime_eval.pdf and .png")
