#!/usr/bin/env python3
"""
figs/make_demo_screenshot.py → figs/demo_screenshot.pdf

Inferência REAL — checkpoint DANN fold1:
  - 6 amostras de 6 classes do test set MINDS-Libras
  - Esqueleto real (frame central normalizado)
  - Top-5 probabilidades  softmax(logits / T=4) sobre 20 classes MINDS
  - Layout: 2 linhas × 3 colunas
    cada célula: skeleton em cima (square) + bar chart embaixo (full-width)
"""
from __future__ import annotations
import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from figs.style import NAVY, GOLD, GRAY, GOLD_LIGHT, SAVE_KW

OUT   = Path(__file__).parent / "demo_screenshot.pdf"
CKPT  = ROOT / "results/ctrgcn_dann_fold1/best.pt"
TEMP  = 4.0    # softmax temperature — suaviza a distribuição

TARGET_CLASSES = ["Acontecer", "Amarelo", "Banheiro", "Espelho", "Medo", "Sapo"]

N_POSE = 23
POSE_BONES = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
]
HAND_BONES = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]


def load_model(device):
    from models.graph import get_adjacency
    from models.ctr_gcn import CTRGCN
    from models.heads import ArcFaceHead
    ckpt  = torch.load(CKPT, map_location=device, weights_only=False)
    A     = get_adjacency()
    args  = ckpt["args"]
    model = CTRGCN(in_channels=12, adjacency=A, base_ch=args["base_ch"]).to(device)
    arc   = ArcFaceHead(model.out_dim, len(ckpt["label_map"]),
                        s=args["arc_scale"], m=args["arc_margin"]).to(device)
    model.load_state_dict(ckpt["backbone"])
    arc.load_state_dict(ckpt["arc_head"])
    model.eval(); arc.eval()
    return model, arc, ckpt["label_map"], args


@torch.no_grad()
def predict_top5_minds(model, arc, x_tensor, label_map, minds_classes, n=5):
    """Softmax(T=TEMP) sobre as classes MINDS → [(classe, prob)]."""
    logits       = arc(model(x_tensor.unsqueeze(0)))
    minds_idx    = torch.tensor([label_map[c] for c in minds_classes])
    logits_minds = logits[0, minds_idx]
    probs        = F.softmax(logits_minds / TEMP, dim=0)
    vals, idx    = probs.topk(n)
    return [(minds_classes[i.item()], v.item()) for i, v in zip(idx, vals)]


def get_midframe_xy(ds, i):
    row = ds.df.iloc[i]
    seq = ds._load_skeleton(row)
    mid = seq[seq.shape[0] // 2]
    return mid[:, :2]


def _auto_lim(xy, pad=0.4):
    valid = ~np.all(np.abs(xy) < 1e-6, axis=1)
    if valid.sum() < 4:
        return (-1.8, 1.8), (1.8, -1.8)
    xv, yv = xy[valid, 0], xy[valid, 1]
    return ((xv.min() - pad, xv.max() + pad),
            (yv.max() + pad, yv.min() - pad))


def draw_skeleton(ax, xy65, true_label, correct):
    ax.set_facecolor("#0c0c1a")
    (xl0, xl1), (yl0, yl1) = _auto_lim(xy65)
    ax.set_xlim(xl0, xl1); ax.set_ylim(yl0, yl1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    pose = xy65[:N_POSE]
    hl   = xy65[N_POSE:N_POSE+21]
    hr   = xy65[N_POSE+21:]

    for a, b in POSE_BONES:
        if a < N_POSE and b < N_POSE:
            ax.plot([pose[a,0], pose[b,0]], [pose[a,1], pose[b,1]],
                    color="#5566bb", lw=1.0, alpha=0.7, zorder=1)
    for hand in [hl, hr]:
        for a, b in HAND_BONES:
            ax.plot([hand[a,0], hand[b,0]], [hand[a,1], hand[b,1]],
                    color="#4488ff", lw=0.9, alpha=0.8, zorder=2)

    ax.scatter(pose[:,0], pose[:,1], s=14, c=NAVY, zorder=4, edgecolors="none")
    for hand in [hl, hr]:
        ax.scatter(hand[:,0], hand[:,1], s=10, c=GOLD, zorder=4, edgecolors="none")

    col  = "#44cc77" if correct else "#ee5544"
    mark = "✓" if correct else "✗"
    ax.text(0.5, 0.97, f"{mark} {true_label}", transform=ax.transAxes,
            ha="center", va="top", fontsize=9.5, color=col, fontweight="bold")


def draw_bar(ax, top5, true_label):
    """Barras horizontais full-width. Nomes na esquerda, % na direita."""
    labels = [t[0] for t in top5]
    probs  = [t[1] for t in top5]
    max_p  = max(probs)
    colors = [GOLD if lbl == true_label else NAVY for lbl in labels]

    ranks = list(range(len(labels) - 1, -1, -1))
    bars  = ax.barh(ranks, probs, color=colors, edgecolor="none", height=0.6)

    # Nomes das classes no eixo y — na mesma ordem das barras (top-1 no topo)
    ax.set_yticks(ranks)
    ax.set_yticklabels(labels, fontsize=8)
    for tick, lbl in zip(ax.get_yticklabels(), labels):
        tick.set_color(GOLD if lbl == true_label else GRAY)
        tick.set_fontweight("bold" if lbl == true_label else "normal")

    # Percentagem à direita de cada barra
    for rank, p, lbl in zip(ranks, probs, labels):
        ax.text(p + max_p * 0.02, rank, f"{p:.0%}",
                va="center", ha="left", fontsize=8,
                color=GOLD if lbl == true_label else GRAY,
                fontweight="bold" if lbl == true_label else "normal")

    ax.set_xlim(0, max_p * 1.45)
    ax.set_xticks([])
    ax.set_ylim(-0.6, len(labels) - 0.4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)


def main():
    if not CKPT.exists():
        print(f"[demo] Checkpoint não encontrado: {CKPT}"); return

    print("Carregando modelo DANN fold1...")
    device = torch.device("cpu")
    model, arc, label_map, args = load_model(device)

    from data.skeleton_dataset import SkeletonDataset
    df_test  = pd.read_csv(ROOT / "splits/loo/fold1/test.csv")
    df_minds = df_test[df_test["dataset"] == "minds-libras"].reset_index(drop=True)
    ds = SkeletonDataset(df_minds, label_map, ROOT / "landmarks", T_fix=args["t_fix"])
    minds_classes = sorted(df_minds["class"].unique())

    samples = []
    for cls in TARGET_CLASSES:
        idxs = df_minds.index[df_minds["class"] == cls].tolist()
        if not idxs:
            print(f"  Aviso: '{cls}' não encontrada"); continue
        samples.append((cls, idxs[0]))

    # Figura: 2 linhas × 3 colunas
    # Cada célula = [skeleton (top) | bar (bottom)]
    N_COLS = 3
    N_ROWS = (len(samples) + N_COLS - 1) // N_COLS
    fig = plt.figure(figsize=(11.0, 4.6 * N_ROWS))
    outer = gridspec.GridSpec(N_ROWS, N_COLS, figure=fig,
                              hspace=0.22, wspace=0.42)

    for plot_i, (true_label, ds_idx) in enumerate(samples):
        row_i, col_i = divmod(plot_i, N_COLS)
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[row_i, col_i],
            height_ratios=[1.8, 1.0], hspace=0.12)
        ax_skel = fig.add_subplot(inner[0])
        ax_bar  = fig.add_subplot(inner[1])

        x_tensor, y, *_ = ds[ds_idx]
        top5       = predict_top5_minds(model, arc, x_tensor,
                                        label_map, minds_classes, n=5)
        pred_label = top5[0][0]
        correct    = (pred_label == true_label)
        top3 = ", ".join(f"{t[0]} {t[1]:.0%}" for t in top5[:3])
        print(f"  {true_label:12s} → {pred_label:12s} {'✓' if correct else '✗'}  [{top3}]")

        xy65 = get_midframe_xy(ds, ds_idx)
        draw_skeleton(ax_skel, xy65, true_label, correct)
        draw_bar(ax_bar, top5, true_label)

    fig.suptitle(
        "DANN fold 1 — real inference on MINDS-Libras test set   "
        r"(softmax $T=4$ over 20 MINDS classes)",
        fontsize=9.5, y=1.01, color=GRAY)

    fig.savefig(OUT, **SAVE_KW)
    plt.close(fig)
    print(f"\nSalvo: {OUT}")


if __name__ == "__main__":
    main()
