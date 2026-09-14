"""
Generates figs/realtime_demo.pdf (and .png)

LaTeX caption suggestion:
  Real-time demonstrator built on the same MediaPipe-only representation used
  in the experiments. The system consumes only pose and hand landmarks, maintains
  a sliding temporal window, performs live prediction, and returns responses
  within the timescale of a single isolated sign, without requiring RGB-D sensors
  or heavy offline preprocessing.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from pathlib import Path

# ── Constants ─────────────────────────────────────────────────────────────────
D_POSE = 69; D_FACE = 1434; D_HL = 63; D_HR = 63
F_END  = D_POSE + D_FACE          # 1503
HL_END = F_END  + D_HL            # 1566

# ── MediaPipe skeleton connections ────────────────────────────────────────────
# Pose: upper-body only (indices 0–22)
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),          # right eye / ear
    (0,4),(4,5),(5,6),(6,8),          # left eye / ear
    (9,10),                           # mouth
    (11,12),                          # shoulders
    (11,13),(13,15),(15,17),(15,19),(15,21),(17,19),  # right arm
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),  # left arm
    (11,23),(12,24),                  # hip stubs (will clip if > 22)
]
POSE_CONNECTIONS = [(a,b) for a,b in POSE_CONNECTIONS if a<23 and b<23]

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),           # thumb
    (0,5),(5,6),(6,7),(7,8),           # index
    (0,9),(9,10),(10,11),(11,12),      # middle
    (0,13),(13,14),(14,15),(15,16),    # ring
    (0,17),(17,18),(18,19),(19,20),    # pinky
    (5,9),(9,13),(13,17),              # palm
]

# ── Colours ───────────────────────────────────────────────────────────────────
C_POSE_NODE  = "#4a7fb5"
C_POSE_EDGE  = "#7aaed4"
C_HL_NODE    = "#d4793a"
C_HL_EDGE    = "#e8a97a"
C_HR_NODE    = "#4aaa72"
C_HR_EDGE    = "#7acca0"
C_FRAME_BG   = "#f7f9fc"
C_ACCENT     = "#2a5f8f"
C_LIGHT      = "#dce8f5"
C_GREY       = "#888888"
C_DARK       = "#222222"

# ── Load landmarks ────────────────────────────────────────────────────────────
lm_file = Path(__file__).parent.parent / "landmarks/minds-libras/Aluno_Sinalizador12-1.npy"
arr  = np.load(lm_file)
T    = arr.shape[0]
pose_all = arr[:, :D_POSE].reshape(T, 23, 3)
hl_all   = arr[:, F_END:HL_END].reshape(T, 21, 3)
hr_all   = arr[:, HL_END:].reshape(T, 21, 3)

# pick 4 evenly spaced frames (exclude last to avoid OOB)
frame_idxs = [int(T * i / 3) for i in range(3)] + [T - 1]

def _flip_y(pts):
    """Flip y so image-space (y down) maps to plot-space (y up)."""
    out = pts.copy()
    out[:, 1] = 1.0 - out[:, 1]
    return out

def draw_skeleton(ax, pose, hl, hr, alpha=1.0):
    """Draw pose + hand skeleton on ax. Coords in [0,1]."""
    # --- pose edges ---
    for a, b in POSE_CONNECTIONS:
        x = [pose[a, 0], pose[b, 0]]
        y = [pose[a, 1], pose[b, 1]]
        ax.plot(x, y, color=C_POSE_EDGE, lw=1.0, alpha=alpha, solid_capstyle="round")

    # --- hand edges ---
    for pts, ec, nc in [(hl, C_HL_EDGE, C_HL_NODE), (hr, C_HR_EDGE, C_HR_NODE)]:
        if np.isnan(pts).any():
            continue
        for a, b in HAND_CONNECTIONS:
            ax.plot([pts[a,0], pts[b,0]], [pts[a,1], pts[b,1]],
                    color=ec, lw=0.9, alpha=alpha, solid_capstyle="round")

    # --- nodes ---
    ax.scatter(pose[:,0], pose[:,1], s=7, c=C_POSE_NODE, zorder=5,
               linewidths=0, alpha=alpha)
    for pts, nc in [(hl, C_HL_NODE), (hr, C_HR_NODE)]:
        if np.isnan(pts).any():
            continue
        ax.scatter(pts[:,0], pts[:,1], s=5, c=nc, zorder=5,
                   linewidths=0, alpha=alpha)


# ── Figure layout ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size":   8.5,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.spines.bottom": False,
    "axes.spines.left":   False,
})

# ── Real inference for panel (c) ──────────────────────────────────────────────
# No hardcoded predictions: run the MINDS 20-class checkpoint on the loaded
# sample and read the genuine softmax(T=4) top-3. Fails loudly rather than
# fabricating numbers, so the figure can never drift from the real model.
import sys, torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.skeleton_dataset import canonical_normalize, build_multistream, _resample_temporal
from models.graph import get_adjacency, N_NODES
from models.ctr_gcn import CTRGCN
from models.heads import ArcFaceHead

_ck = torch.load(ROOT / "results/ctrgcn_minds_only/best.pt",
                 map_location="cpu", weights_only=False)
_a = _ck["args"]; _lm = _ck["label_map"]; _idx2 = {v: k for k, v in _lm.items()}
_bb = CTRGCN(in_channels=12, adjacency=get_adjacency(),
             base_ch=_a.get("base_ch", 64)); _bb.load_state_dict(_ck["backbone"]); _bb.eval()
_ah = ArcFaceHead(_bb.out_dim, len(_lm), s=_a.get("arc_scale", 30.0),
                  m=_a.get("arc_margin", 0.2)); _ah.load_state_dict(_ck["arc_head"]); _ah.eval()

_rows = np.full((arr.shape[0], 195), np.nan, dtype=np.float32)
_rows[:, :D_POSE]          = arr[:, :D_POSE]
_rows[:, D_POSE:D_POSE+63] = arr[:, F_END:HL_END]
_rows[:, D_POSE+63:]       = arr[:, HL_END:]
_x = np.nan_to_num(_rows, nan=0.0).reshape(len(_rows), N_NODES, 3)
_x = build_multistream(_resample_temporal(canonical_normalize(_x), 60))
with torch.no_grad():
    _p = F.softmax(_ah(_bb(torch.from_numpy(_x).unsqueeze(0))) / 4.0, dim=-1)[0]
_top = torch.topk(_p, 3)
PRED_TOP3 = [(_idx2[i], float(s)) for s, i in zip(_top.values.tolist(), _top.indices.tolist())]
PRED_NAME, PRED_CONF = PRED_TOP3[0]
print(f"[realtime_demo] real inference (softmax T=4): "
      + ", ".join(f"{n} {s*100:.1f}%" for n, s in PRED_TOP3))

fig = plt.figure(figsize=(10.5, 3.6), dpi=150, facecolor="white")

# grid: [panel_a | panel_b | panel_c | panel_d]
# panel_a is wide (4 sub-frames), rest each 1 unit
gs = fig.add_gridspec(1, 4, left=0.01, right=0.99, top=0.88, bottom=0.10,
                      wspace=0.08,
                      width_ratios=[3.6, 2.0, 2.0, 2.6])

# ────────────────────────────────────────────────────────────────────────────
# (a) Live landmark input — 4 frames
# ────────────────────────────────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0])
ax_a.set_xlim(0, 1); ax_a.set_ylim(0, 1)
ax_a.set_aspect("equal")
ax_a.set_xticks([]); ax_a.set_yticks([])
ax_a.set_facecolor("white")

# draw 4 mini-frames inside ax_a side by side
n_frames = 4
margin = 0.015
slot_w = (1.0 - margin * (n_frames + 1)) / n_frames

for k, fidx in enumerate(frame_idxs):
    xlo = margin + k * (slot_w + margin)
    xhi = xlo + slot_w

    # background rect
    rect = mpatches.FancyBboxPatch(
        (xlo, 0.03), slot_w, 0.94,
        boxstyle="round,pad=0.005",
        fc=C_FRAME_BG, ec="#cccccc", lw=0.7, zorder=1,
        transform=ax_a.transData,
    )
    ax_a.add_patch(rect)

    # create a sub-axes in figure coords for the skeleton
    # get ax_a position in figure
    pos_a = ax_a.get_position()  # may not be set yet; use transform approach instead

    # normalise skeleton into slot [xlo+pad, xhi-pad] × [0.08, 0.98]
    pose_f = _flip_y(pose_all[fidx])
    hl_f   = _flip_y(hl_all[fidx])
    hr_f   = _flip_y(hr_all[fidx])

    # compute bounding box — use only upper-body pose (pts 11-22) + hands for tight crop
    upper_idx = list(range(11, 23))
    upper_pts = [pose_f[upper_idx, :2]]
    if not np.isnan(hl_f).any(): upper_pts.append(hl_f[:, :2])
    if not np.isnan(hr_f).any(): upper_pts.append(hr_f[:, :2])
    crop_pts = np.vstack(upper_pts)
    xmin, ymin = crop_pts.min(0)
    xmax, ymax = crop_pts.max(0)
    # add a small margin around the crop
    pad_frac = 0.12
    dx = (xmax - xmin) * pad_frac; dy = (ymax - ymin) * pad_frac
    xmin -= dx; xmax += dx; ymin -= dy; ymax += dy
    span_x = xmax - xmin; span_y = ymax - ymin

    pad = 0.02
    avail_w = slot_w - 2 * pad
    avail_h = 0.90
    scale = min(avail_w / max(span_x, 1e-3), avail_h / max(span_y, 1e-3))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    ox = xlo + slot_w / 2
    oy = 0.50

    def transform(pts):
        p = pts.copy()
        p[:, 0] = ox + (p[:, 0] - cx) * scale
        p[:, 1] = oy + (p[:, 1] - cy) * scale
        return p

    pose_t = transform(pose_f)
    hl_t   = transform(hl_f)   if not np.isnan(hl_f).any() else hl_f
    hr_t   = transform(hr_f)   if not np.isnan(hr_f).any() else hr_f

    draw_skeleton(ax_a, pose_t, hl_t, hr_t)

    # frame label
    ax_a.text(xlo + slot_w/2, 0.01, f"t={fidx}", ha="center", va="bottom",
              fontsize=6.5, color=C_GREY)

ax_a.set_title("(a) Live landmark input", fontsize=8.5, fontweight="bold",
               color=C_DARK, pad=3)


# ────────────────────────────────────────────────────────────────────────────
# (b) Temporal buffer / sliding window
# ────────────────────────────────────────────────────────────────────────────
ax_b = fig.add_subplot(gs[1])
ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1)
ax_b.set_xticks([]); ax_b.set_yticks([])
ax_b.set_facecolor("white")

# draw a horizontal strip of mini skeleton thumbnails
n_slots = 7
slot_h = 0.18
y_strip = 0.54
x0 = 0.05; x1 = 0.95
slot_w_b = (x1 - x0) / n_slots

for i in range(n_slots):
    xlo = x0 + i * slot_w_b
    alpha_v = 0.35 + 0.65 * (i / (n_slots - 1))
    color = C_LIGHT if i < n_slots - 1 else C_ACCENT
    ec = "#aabbcc" if i < n_slots - 1 else C_ACCENT
    lw = 0.6 if i < n_slots - 1 else 1.4

    rect = mpatches.FancyBboxPatch(
        (xlo + 0.005, y_strip - slot_h/2), slot_w_b - 0.010, slot_h,
        boxstyle="round,pad=0.005", fc=color, ec=ec, lw=lw, zorder=2,
    )
    ax_b.add_patch(rect)

    # tiny skeleton icon (simplified stick figure)
    cx = xlo + slot_w_b / 2
    cy = y_strip
    sc = slot_h * 0.34
    ax_b.plot([cx, cx], [cy - sc*0.1, cy + sc*0.5], color="white", lw=0.8, alpha=alpha_v)
    ax_b.plot([cx - sc*0.5, cx + sc*0.5], [cy + sc*0.2, cy + sc*0.2],
              color="white", lw=0.8, alpha=alpha_v)
    ax_b.plot([cx - sc*0.3, cx], [cy - sc*0.1, cy + sc*0.2],
              color="white", lw=0.7, alpha=alpha_v)
    ax_b.plot([cx + sc*0.3, cx], [cy - sc*0.1, cy + sc*0.2],
              color="white", lw=0.7, alpha=alpha_v)

# sliding window bracket
ax_b.annotate("", xy=(x1, y_strip - slot_h/2 - 0.04),
              xytext=(x0, y_strip - slot_h/2 - 0.04),
              arrowprops=dict(arrowstyle="<->", color=C_ACCENT, lw=1.0))
ax_b.text(0.50, y_strip - slot_h/2 - 0.10, "T = 60 frames",
          ha="center", va="top", fontsize=7.5, color=C_ACCENT, fontweight="bold")

# labels above strip
ax_b.text(0.50, y_strip + slot_h/2 + 0.06, "Sliding window",
          ha="center", fontsize=7.5, color=C_DARK, fontweight="bold")

# 4-stream encoding legend.
# These are the four derived input channels (NOT body parts), so they use a
# single coherent blue ramp rather than the skeleton's per-limb colours, to
# avoid clashing with panel (a). 2x2 layout keeps labels off the swatches.
ax_b.text(0.50, 0.30, "4-stream encoding", ha="center", fontsize=7.0,
          color=C_GREY, style="italic")
stream_items = [
    ("Joint",        "#2a5f8f"),
    ("Bone",         "#5a8fbf"),
    ("Joint-motion", "#7aaed4"),
    ("Bone-motion",  "#a9cce6"),
]
for j, (label, color) in enumerate(stream_items):
    col = j % 2
    row = j // 2
    xpos = 0.12 + col * 0.46
    ypos = 0.19 - row * 0.10
    ax_b.add_patch(mpatches.Rectangle((xpos, ypos), 0.05, 0.05,
                                       fc=color, ec="#cccccc", lw=0.4))
    ax_b.text(xpos + 0.07, ypos + 0.025, label, va="center",
              fontsize=6.0, color=C_DARK)

ax_b.set_title("(b) Temporal buffer", fontsize=8.5, fontweight="bold",
               color=C_DARK, pad=3)


# ────────────────────────────────────────────────────────────────────────────
# (c) Real-time prediction output
# ────────────────────────────────────────────────────────────────────────────
ax_c = fig.add_subplot(gs[2])
ax_c.set_xlim(0, 1); ax_c.set_ylim(0, 1)
ax_c.set_xticks([]); ax_c.set_yticks([])
ax_c.set_facecolor("white")

# outer box
outer = FancyBboxPatch((0.05, 0.06), 0.90, 0.84,
                        boxstyle="round,pad=0.015",
                        fc="white", ec=C_ACCENT, lw=1.2)
ax_c.add_patch(outer)

# header
hdr = FancyBboxPatch((0.05, 0.76), 0.90, 0.14,
                      boxstyle="round,pad=0.010",
                      fc=C_ACCENT, ec=C_ACCENT, lw=0)
ax_c.add_patch(hdr)
ax_c.text(0.50, 0.83, "Predicted sign", ha="center", va="center",
          fontsize=7.5, color="white", fontweight="bold")

# predicted sign name (from real inference)
ax_c.text(0.50, 0.67, f'"{PRED_NAME}"', ha="center", va="center",
          fontsize=13, color=C_ACCENT, fontweight="bold",
          fontfamily="DejaVu Sans")

# confidence bar (value sits to the right of the track, dark, never on the bar)
conf_val = PRED_CONF
ax_c.text(0.12, 0.56, "Confidence", fontsize=6.8, va="center", color=C_DARK)
ax_c.add_patch(mpatches.Rectangle((0.12, 0.50), 0.62, 0.04, fc="#e8eef4", ec="none"))
ax_c.add_patch(mpatches.Rectangle((0.12, 0.50), 0.62 * conf_val, 0.04,
                                    fc=C_ACCENT, ec="none"))
ax_c.text(0.78, 0.52, f"{conf_val*100:.0f}%", ha="left", va="center",
          fontsize=7.0, color=C_DARK, fontweight="bold")

# top-3 (from real inference); percentage printed on white to the right of the track
ax_c.text(0.12, 0.44, "Top-3 candidates:", fontsize=6.8, va="top",
          color=C_DARK, fontweight="bold")
candidates = [(f"{i+1}.  {n}", s) for i, (n, s) in enumerate(PRED_TOP3)]
for i, (name, score) in enumerate(candidates):
    y = 0.37 - i * 0.09
    ax_c.text(0.13, y, name, fontsize=6.5, va="center", color=C_DARK)
    ax_c.add_patch(mpatches.Rectangle((0.58, y - 0.018), 0.18, 0.036,
                                       fc="#e8eef4", ec="none"))
    ax_c.add_patch(mpatches.Rectangle((0.58, y - 0.018), 0.18 * score, 0.036,
                                       fc=C_ACCENT if i == 0 else "#7aaed4", ec="none"))
    ax_c.text(0.79, y, f"{score:.0%}", fontsize=6.2, va="center",
              ha="left", color=C_DARK, fontweight="bold")

ax_c.set_title("(c) Real-time prediction", fontsize=8.5, fontweight="bold",
               color=C_DARK, pad=3)


# ────────────────────────────────────────────────────────────────────────────
# (d) Runtime profile
# ────────────────────────────────────────────────────────────────────────────
ax_d = fig.add_subplot(gs[3])
ax_d.set_facecolor("white")
ax_d.spines[["top", "right", "left"]].set_visible(False)
ax_d.spines["bottom"].set_linewidth(0.7)

# Measured on NVIDIA GeForce RTX 3050 6GB Laptop (benchmark_timing.py):
#   MediaPipe 25.0 ms/frame x 60 = 1.50 s; model fwd 9.7 ms + 0.4 ms preproc ~ 0.01 s.
timings = [
    ("Sign duration",       2.00, "#cccccc"),
    ("Landmark extraction", 1.50, "#7aaed4"),
    ("Model inference",     0.01, C_ACCENT),
    ("Total response",      1.51, "#4aaa72"),
]

labels_d  = [t[0] for t in timings]
vals_d    = [t[1] for t in timings]
colors_d  = [t[2] for t in timings]
y_pos     = np.arange(len(timings))[::-1]

bars = ax_d.barh(y_pos, vals_d, color=colors_d, height=0.50,
                 edgecolor="white", linewidth=0.6)

# labels + values — long bars: label inside (white), value outside right
#                   short bars: label + value stacked above the bar in black
MIN_BAR_FOR_LABEL = 0.25
for bar, label, val, yp, color in zip(bars, labels_d, vals_d, y_pos, colors_d):
    if val >= MIN_BAR_FOR_LABEL:
        text_color = "white" if color not in ("#cccccc",) else "#444444"
        ax_d.text(0.03, yp, label, va="center", ha="left",
                  fontsize=6.8, color=text_color, fontweight="bold", zorder=5)
        ax_d.text(val + 0.03, yp, f"{val:.2f} s",
                  va="center", fontsize=7.0, color=C_DARK)
    else:
        # bar too short: label above bar, value below bar, both in dark
        ax_d.text(0.18, yp + 0.30, label,
                  va="bottom", ha="left",
                  fontsize=6.8, color=C_DARK, fontweight="bold", zorder=5)
        ax_d.text(val / 2, yp - 0.30, f"{val:.2f} s",
                  va="top", ha="center",
                  fontsize=6.8, color=C_DARK, zorder=5)

ax_d.set_yticks([])
ax_d.set_xlabel("Time (s)", fontsize=7.5)
ax_d.set_xlim(0, 2.30)
ax_d.tick_params(axis="x", labelsize=6.8)
ax_d.xaxis.grid(True, linestyle="--", lw=0.4, color="#dddddd", zorder=0)
ax_d.set_axisbelow(True)

# annotation: model << sign
ax_d.annotate("model ≪ sign\nduration",
              xy=(0.03, y_pos[2]), xytext=(0.65, y_pos[2] - 0.55),
              fontsize=6.0, color=C_ACCENT, ha="center",
              arrowprops=dict(arrowstyle="-|>", color=C_ACCENT,
                              lw=0.8, connectionstyle="arc3,rad=0.3"))

ax_d.set_title("(d) Runtime profile", fontsize=8.5, fontweight="bold",
               color=C_DARK, pad=3)


# ── Inter-panel arrows ────────────────────────────────────────────────────────
for ax_src, ax_dst in [(ax_a, ax_b), (ax_b, ax_c), (ax_c, ax_d)]:
    # arrow in figure coords between panel edges
    src_pos = ax_src.get_position()
    dst_pos = ax_dst.get_position()
    xmid = (src_pos.x1 + dst_pos.x0) / 2
    ymid = (src_pos.y0 + src_pos.y1) / 2
    fig.patches.append(
        FancyArrowPatch(
            (src_pos.x1 + 0.002, ymid),
            (dst_pos.x0 - 0.002, ymid),
            transform=fig.transFigure,
            arrowstyle="-|>",
            color=C_GREY,
            lw=1.0,
            mutation_scale=8,
        )
    )

# ── Save ──────────────────────────────────────────────────────────────────────
plt.tight_layout(rect=[0, 0, 1, 1])

out_dir  = Path(__file__).parent
pdf_path = out_dir / "realtime_demo.pdf"
png_path = out_dir / "realtime_demo.png"

fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
fig.savefig(png_path, bbox_inches="tight", dpi=300)
print(f"Saved: {pdf_path}")
print(f"Saved: {png_path}")
