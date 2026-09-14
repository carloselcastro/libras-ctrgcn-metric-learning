#!/usr/bin/env python3
"""
demo/finetune_usuario.py
========================
Fine-tune do CTR-GCN nas amostras do usuário.

Estratégia:
  - Backbone: LR pequeno (5e-6) para adaptar representações sem destruir
  - ArcFace head: LR maior (1e-4) para reposicionar protótipos
  - Mistura amostras do usuário com dados originais de treino (anti-forgetting)
  - CrossEntropy padrão (sem margem) — mais estável com poucos exemplos

Uso:
    python demo/finetune_usuario.py \
        --ckpt results/ctrgcn_joint_random/best.pt \
        --user-csv landmarks/usuario/manifest.csv

    # Sem mistura com dados originais (mais rápido, mais risco de forgetting)
    python demo/finetune_usuario.py --ckpt ... --user-csv ... --no-mix

    # Salva em local específico
    python demo/finetune_usuario.py --ckpt ... --user-csv ... \
        --out results/ctrgcn_usuario/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.skeleton_dataset import (
    SkeletonDataset,
    canonical_normalize,
    build_multistream,
    _resample_temporal,
    _to_sem_rosto,
)
from models.graph import get_adjacency, N_NODES
from models.ctr_gcn import CTRGCN
from models.heads import ArcFaceHead
from data.augment import SkeletonAugment


# ──────────────────────────────────────────────────────────────
# Dataset leve para amostras do usuário (sem two_views)
# ──────────────────────────────────────────────────────────────
class DatasetSimples(Dataset):
    def __init__(self, df: pd.DataFrame, label_to_idx: dict,
                 T_fix: int = 60, augment: SkeletonAugment | None = None):
        self.df = df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.T_fix = T_fix
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = Path(row.get("path_resolvido") or row["npy_path"])
        x = np.load(str(path))
        x = _to_sem_rosto(x)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x.reshape(x.shape[0], N_NODES, 3)
        x = canonical_normalize(x)
        if self.augment is not None:
            x = self.augment(x)
        x = _resample_temporal(x, self.T_fix)
        x = build_multistream(x)
        y = self.label_to_idx[row["class"]]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


# ──────────────────────────────────────────────────────────────
# Carrega checkpoint e reconstrói modelo
# ──────────────────────────────────────────────────────────────
def _carregar_modelo(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    label_map: dict = ckpt["label_map"]

    A = get_adjacency()
    backbone = CTRGCN(
        in_channels=12, adjacency=A,
        base_ch=args.get("base_ch", 64),
    ).to(device)
    arc_head = ArcFaceHead(
        backbone.out_dim, len(label_map),
        s=args.get("arc_scale", 30.0),
        m=args.get("arc_margin", 0.2),
    ).to(device)

    backbone.load_state_dict(ckpt["backbone"])
    arc_head.load_state_dict(ckpt["arc_head"])
    return backbone, arc_head, label_map, ckpt


# ──────────────────────────────────────────────────────────────
# Treino de uma época
# ──────────────────────────────────────────────────────────────
def _treinar_epoca(backbone, arc_head, loader, opt, device) -> tuple[float, float]:
    backbone.train()
    arc_head.train()
    total_loss = total_correct = total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        e = backbone(x)
        logits = arc_head(e)                     # sem margem (labels=None)
        loss = F.cross_entropy(logits, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / max(total, 1), total_correct / max(total, 1)


@torch.no_grad()
def _avaliar(backbone, arc_head, loader, device) -> float:
    backbone.eval()
    arc_head.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = arc_head(backbone(x))
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / max(total, 1)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", default="results/ctrgcn_joint_random/best.pt")
    ap.add_argument("--user-csv", required=True,
                    help="CSV gerado pelo coletar_amostras.py")
    ap.add_argument("--train-csv",
                    default="splits/loo/fold1/train.csv",
                    help="CSV de treino original para mistura anti-forgetting")
    ap.add_argument("--landmarks-dir", default="landmarks",
                    help="Raiz dos landmarks originais")
    ap.add_argument("--no-mix", action="store_true",
                    help="Treinar só nos dados do usuário (sem dados originais)")
    ap.add_argument("--mix-per-class", type=int, default=8,
                    help="Amostras originais por classe para mistura")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-backbone", type=float, default=5e-6,
                    help="LR para o backbone (pequeno para não destruir features)")
    ap.add_argument("--lr-head", type=float, default=1e-4,
                    help="LR para o ArcFace head")
    ap.add_argument("--out", default="",
                    help="Caminho do checkpoint adaptado (padrão: ao lado do --ckpt)")
    ap.add_argument("--t-fix", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    ckpt_path = ROOT / args.ckpt
    out_path = Path(args.out) if args.out else ckpt_path.parent / "best_usuario.pt"

    # ── carrega modelo ───────────────────────────────────────
    print(f"Carregando checkpoint: {ckpt_path}")
    backbone, arc_head, label_map, ckpt_orig = _carregar_modelo(ckpt_path, device)

    # ── carrega dados do usuário ─────────────────────────────
    df_user = pd.read_csv(ROOT / args.user_csv)
    classes_usuario = sorted(df_user["class"].unique())
    invalidas = [c for c in classes_usuario if c not in label_map]
    if invalidas:
        sys.exit(f"Classes no CSV do usuário não estão no modelo: {invalidas}")

    print(f"Amostras do usuário: {len(df_user)} em {len(classes_usuario)} classes")

    # ── monta dataframe de treino ────────────────────────────
    df_treino = df_user.copy()

    if not args.no_mix:
        train_csv = ROOT / args.train_csv
        if not train_csv.exists():
            print(f"  Aviso: {train_csv} não encontrado. Treinando só com dados do usuário.")
        else:
            df_orig = pd.read_csv(train_csv)
            lm_dir = ROOT / args.landmarks_dir

            frames_mix = []
            for cls in classes_usuario:
                sub = df_orig[df_orig["class"] == cls]
                if len(sub) == 0:
                    continue
                n = min(args.mix_per_class, len(sub))
                sample = sub.sample(n=n, random_state=args.seed)
                # resolve path_resolvido para os dados originais
                sample = sample.copy()
                sample["path_resolvido"] = sample["npy_path"].apply(
                    lambda p: str(lm_dir / p)
                )
                frames_mix.append(sample)

            if frames_mix:
                df_mix = pd.concat(frames_mix, ignore_index=True)
                df_treino = pd.concat([df_treino, df_mix], ignore_index=True)
                print(f"Mistura: {len(df_user)} usuário + {len(df_mix)} originais "
                      f"= {len(df_treino)} total")

    # ── datasets / loaders ──────────────────────────────────
    aug = SkeletonAugment(seed=args.seed)
    ds_treino = DatasetSimples(df_treino, label_map, T_fix=args.t_fix, augment=aug)
    ds_val = DatasetSimples(df_user, label_map, T_fix=args.t_fix, augment=None)

    loader_treino = DataLoader(ds_treino, batch_size=args.batch_size,
                               shuffle=True, num_workers=2, drop_last=False)
    loader_val = DataLoader(ds_val, batch_size=args.batch_size,
                            shuffle=False, num_workers=2)

    # ── otimizador com LRs diferenciados ────────────────────
    opt = torch.optim.Adam([
        {"params": backbone.parameters(), "lr": args.lr_backbone},
        {"params": arc_head.parameters(),  "lr": args.lr_head},
    ], weight_decay=1e-4)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # ── treino ───────────────────────────────────────────────
    print(f"\nFine-tuning por {args.epochs} épocas "
          f"(LR backbone={args.lr_backbone}, head={args.lr_head})\n")

    best_acc = 0.0
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc = _treinar_epoca(backbone, arc_head, loader_treino, opt, device)
        val_acc = _avaliar(backbone, arc_head, loader_val, device)
        sched.step()

        flag = ""
        if val_acc > best_acc:
            best_acc = val_acc
            # salva checkpoint no mesmo formato do original
            ckpt_novo = {
                "backbone": backbone.state_dict(),
                "proj": ckpt_orig.get("proj"),
                "arc_head": arc_head.state_dict(),
                "label_map": label_map,
                "args": ckpt_orig["args"],
                "epoch": ep,
                "score": val_acc,
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt_novo, out_path)
            flag = "  ← salvo"

        print(f"  ep {ep:3d}/{args.epochs}  "
              f"tr_loss={tr_loss:.4f}  tr_acc={tr_acc:.4f}  "
              f"val_acc={val_acc:.4f}{flag}")

    print(f"\nMelhor val_acc nas amostras do usuário: {best_acc:.4f}")
    print(f"Checkpoint adaptado: {out_path}")
    print(f"\nPara testar no demo:\n  python demo/webcam_live.py --ckpt {out_path}")


if __name__ == "__main__":
    main()
