#!/usr/bin/env python3
"""
train_dann.py
=============

Extensão de train_supcon.py com Domain-Adversarial Neural Network (DANN).

Adiciona ao pipeline:
  GradientReversalLayer  — inverte o gradiente com força alpha antes do backbone
  SignerClassifier       — head linear: classifica de qual signer veio a amostra
  Loss adversarial       — backbone aprende features signer-invariantes

Loss total por passo:
  L = lambda_arc * L_arcface + lambda_supcon * L_supcon + L_dann(alpha)

alpha segue curriculum: alpha(p) = lambda_dann * (2 / (1 + exp(-10p)) - 1)
onde p = progresso de treino em [0, 1].  Começa em 0 e cresce até lambda_dann.

Não modifica train_supcon.py — script independente para preservar comparabilidade.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.skeleton_dataset import SkeletonDataset, make_label_map
from data.augment import SkeletonAugment
from models.graph import get_adjacency
from models.ctr_gcn import CTRGCN
from models.heads import ArcFaceHead, ProjectionMLP
from losses.supcon import SupConLoss

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_): return x


# ============================================================
# Logging
# ============================================================
class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s)
    def flush(self):
        for st in self.streams: st.flush()


# ============================================================
# DANN: GRL + cabeça de signer
# ============================================================
class _GRLFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class GradientReversalLayer(nn.Module):
    def forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        return _GRLFunction.apply(x, alpha)


class SignerClassifier(nn.Module):
    def __init__(self, in_dim: int, n_signers: int):
        super().__init__()
        self.grl = GradientReversalLayer()
        self.fc = nn.Linear(in_dim, n_signers)

    def forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        return self.fc(self.grl(x, alpha))


def make_signer_map(df: pd.DataFrame) -> dict:
    keys = sorted(df["signer_key"].dropna().unique())
    return {k: i for i, k in enumerate(keys)}


# ============================================================
# Dataset que expõe signer_id no batch de treino (two_views)
# ============================================================
class DANNSkeletonDataset(SkeletonDataset):
    def __init__(self, df, label_to_idx, signer_to_idx, landmarks_dir,
                 T_fix=60, augment=None, two_views=False):
        super().__init__(df, label_to_idx, landmarks_dir, T_fix, augment, two_views)
        self.signer_to_idx = signer_to_idx

    def __getitem__(self, i):
        row = self.df.iloc[i]
        sid = self.signer_to_idx.get(row.get("signer_key", ""), 0)
        result = super().__getitem__(i)
        if self.two_views and self.augment is not None:
            x1, x2, y, ds_id, vn = result
            return x1, x2, y, ds_id, vn, sid
        else:
            x1, y, ds_id, vn = result
            return x1, y, ds_id, vn, sid


# ============================================================
# Avaliação (idêntica a train_supcon.py — sem DANN)
# ============================================================
@torch.no_grad()
def extract_embeddings(model: nn.Module, loader, device):
    model.eval()
    embs, ys, dids, names = [], [], [], []
    for batch in loader:
        x, y, did, vn = batch[:4]
        x = x.to(device, non_blocking=True)
        e = model(x)
        e = F.normalize(e, dim=-1)
        embs.append(e.cpu())
        ys.append(y)
        dids.append(did)
        names.extend(list(vn))
    return torch.cat(embs), torch.cat(ys), torch.cat(dids), names


def retrieval_topk(emb_q, y_q, emb_g, y_g, ks=(1, 5)):
    if len(emb_q) == 0 or len(emb_g) == 0:
        return {f"top{k}": 0.0 for k in ks}
    sim = emb_q @ emb_g.T
    out = {}
    for k in ks:
        top = sim.topk(k=min(k, sim.shape[1]), dim=1).indices
        pred = y_g[top]
        match = (pred == y_q.unsqueeze(1)).any(dim=1).float().mean().item()
        out[f"top{k}"] = match
    return out


def evaluate(model, val_loader_minds, val_loader_v, gallery_loader, arc_head, device):
    out = {}

    if val_loader_minds is not None and len(val_loader_minds.dataset) > 0:
        model.eval(); arc_head.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader_minds:
                x, y, did, vn = batch[:4]
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                e = model(x)
                pred = arc_head(e).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += x.size(0)
        out["minds_top1"] = correct / max(total, 1)
    else:
        out["minds_top1"] = 0.0

    if val_loader_v is not None and len(val_loader_v.dataset) > 0:
        eg, yg, _, _ = extract_embeddings(model, gallery_loader, device)
        eq, yq, _, _ = extract_embeddings(model, val_loader_v, device)
        m = retrieval_topk(eq, yq, eg, yg, ks=(1, 5))
        out["v_top1"] = m["top1"]
        out["v_top5"] = m["top5"]
    else:
        out["v_top1"] = 0.0
        out["v_top5"] = 0.0

    return out


# ============================================================
# Treino com DANN
# ============================================================
def train_one_epoch(model, proj, arc_head, signer_head, loader, optimizer,
                    scaler, supcon, lambda_arc, lambda_sup, alpha,
                    device, accum_steps=1):
    model.train(); proj.train(); arc_head.train(); signer_head.train()
    total_loss = total_arc = total_sup = total_dann = 0.0
    total_correct = n_total = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        x1, x2, y, did, vn, sid = batch
        x1 = x1.to(device, non_blocking=True)
        x2 = x2.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        sid = sid.to(device, non_blocking=True)
        B = x1.size(0)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            e1 = model(x1)
            e2 = model(x2)

            logits = arc_head(e1, y)
            loss_arc = F.cross_entropy(logits, y, label_smoothing=0.05)

            z1 = proj(e1)
            z2 = proj(e2)
            loss_sup = supcon(torch.stack([z1, z2], dim=1), y)

            signer_logits = signer_head(e1, alpha)
            loss_dann = F.cross_entropy(signer_logits, sid)

            loss = (lambda_arc * loss_arc + lambda_sup * loss_sup + loss_dann) / accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum_steps == 0:
            all_params = (list(model.parameters()) + list(proj.parameters()) +
                          list(arc_head.parameters()) + list(signer_head.parameters()))
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=5.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum_steps * B
        total_arc += loss_arc.item() * B
        total_sup += loss_sup.item() * B
        total_dann += loss_dann.item() * B
        with torch.no_grad():
            total_correct += (arc_head(e1).argmax(dim=1) == y).sum().item()
            n_total += B

    N = max(n_total, 1)
    return {
        "loss": total_loss / N,
        "arc": total_arc / N,
        "sup": total_sup / N,
        "dann": total_dann / N,
        "acc": total_correct / N,
    }


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--fold-dir", default="./splits/loo/fold1")
    ap.add_argument("--landmarks-dir", default="./landmarks")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--tag", default="ctrgcn_dann_fold1")

    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum-steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--lambda-arc", type=float, default=0.3)
    ap.add_argument("--lambda-supcon", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--arc-margin", type=float, default=0.2)
    ap.add_argument("--arc-scale", type=float, default=30.0)
    ap.add_argument("--lambda-dann", type=float, default=0.1,
                    help="força máxima do sinal adversarial (alpha no final do treino)")

    ap.add_argument("--t-fix", type=int, default=60)
    ap.add_argument("--base-ch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--best-by", default="combined",
                    choices=["v_top1", "minds_top1", "combined"])
    ap.add_argument("--smoke", action="store_true")

    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))

    fold_dir = Path(args.fold_dir)
    out_dir = Path(args.results_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    log_file = open(out_dir / "train.log", "w")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"Tag:        {args.tag}")
    print(f"Fold:       {fold_dir}")
    print(f"Device:     {device}")
    print(f"Hyperparams: {json.dumps(vars(args), default=str)}")
    print()

    df_train = pd.read_csv(fold_dir / "train.csv")
    df_val = pd.read_csv(fold_dir / "val.csv")
    df_test = pd.read_csv(fold_dir / "test.csv")
    df_gallery = pd.read_csv(fold_dir / "gallery.csv")

    if args.smoke:
        df_train = df_train.sample(min(200, len(df_train)), random_state=0).reset_index(drop=True)
        df_val = df_val.sample(min(80, len(df_val)), random_state=0).reset_index(drop=True)
        df_gallery = df_gallery.sample(min(200, len(df_gallery)), random_state=0).reset_index(drop=True)
        df_test = df_test.sample(min(80, len(df_test)), random_state=0).reset_index(drop=True)

    label_map = make_label_map(df_train)
    signer_map = make_signer_map(df_train)
    n_classes = len(label_map)
    n_signers = len(signer_map)

    for name, df in [("val", df_val), ("test", df_test), ("gallery", df_gallery)]:
        before = len(df)
        df.drop(df[~df["class"].isin(label_map)].index, inplace=True)
        if len(df) != before:
            print(f"  {name}: filtrei {before - len(df)} amostras de classes não vistas")
    df_val.reset_index(drop=True, inplace=True)
    df_test.reset_index(drop=True, inplace=True)
    df_gallery.reset_index(drop=True, inplace=True)

    df_val_minds = df_val[df_val["dataset"] == "minds-libras"].reset_index(drop=True)
    df_val_v = df_val[df_val["dataset"] == "v-librasil"].reset_index(drop=True)
    df_test_minds = df_test[df_test["dataset"] == "minds-libras"].reset_index(drop=True)
    df_test_v = df_test[df_test["dataset"] == "v-librasil"].reset_index(drop=True)

    print(f"Train:   {len(df_train)}    Val: {len(df_val)}    "
          f"Gallery: {len(df_gallery)}    Test: {len(df_test)}")
    print(f"Classes (train): {n_classes}   Signers (train): {n_signers}")
    print(f"Signer map: {signer_map}")

    aug = SkeletonAugment(seed=args.seed)

    ds_train = DANNSkeletonDataset(
        df_train, label_map, signer_map, args.landmarks_dir,
        T_fix=args.t_fix, augment=aug, two_views=True,
    )
    ds_val_minds = SkeletonDataset(df_val_minds, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_val_v = SkeletonDataset(df_val_v, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_test_minds = SkeletonDataset(df_test_minds, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_test_v = SkeletonDataset(df_test_v, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_gallery = SkeletonDataset(df_gallery, label_map, args.landmarks_dir, T_fix=args.t_fix)

    pin = (device.type == "cuda")
    train_loader = DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    eval_kw = dict(batch_size=args.batch_size * 2, shuffle=False,
                   num_workers=args.num_workers, pin_memory=pin)
    val_loader_minds = DataLoader(ds_val_minds, **eval_kw)
    val_loader_v = DataLoader(ds_val_v, **eval_kw)
    test_loader_minds = DataLoader(ds_test_minds, **eval_kw)
    test_loader_v = DataLoader(ds_test_v, **eval_kw)
    gallery_loader = DataLoader(ds_gallery, **eval_kw)

    A = get_adjacency()
    backbone = CTRGCN(in_channels=12, adjacency=A, base_ch=args.base_ch).to(device)
    proj = ProjectionMLP(backbone.out_dim, hidden_dim=256, out_dim=128).to(device)
    arc_head = ArcFaceHead(backbone.out_dim, n_classes,
                           s=args.arc_scale, m=args.arc_margin).to(device)
    signer_head = SignerClassifier(backbone.out_dim, n_signers).to(device)

    n_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"Backbone params: {n_params/1e6:.2f}M   Signers: {n_signers}")

    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(proj.parameters()) +
        list(arc_head.parameters()) + list(signer_head.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(args.warmup_epochs, 1)
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None
    supcon = SupConLoss(args.temperature).to(device)

    history = []
    best_score = -1.0
    best_path = out_dir / "best.pt"
    print(f"\nIniciando treino — {args.epochs} épocas\n")
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()

        # curriculum: alpha cresce de 0 a lambda_dann ao longo do treino
        p = (ep - 1) / max(args.epochs - 1, 1)
        alpha = args.lambda_dann * (2 / (1 + math.exp(-10 * p)) - 1)

        tr = train_one_epoch(
            backbone, proj, arc_head, signer_head, train_loader, optimizer,
            scaler, supcon, args.lambda_arc, args.lambda_supcon, alpha,
            device, accum_steps=args.accum_steps,
        )
        scheduler.step()

        ev = evaluate(backbone, val_loader_minds, val_loader_v,
                      gallery_loader, arc_head, device)
        ep_dt = time.time() - ep_t0

        if args.best_by == "v_top1":
            score = ev["v_top1"]
        elif args.best_by == "minds_top1":
            score = ev["minds_top1"]
        else:
            score = 0.5 * ev["v_top1"] + 0.5 * ev["minds_top1"]

        is_best = score > best_score
        if is_best:
            best_score = score
            torch.save({
                "backbone": backbone.state_dict(),
                "proj": proj.state_dict(),
                "arc_head": arc_head.state_dict(),
                "signer_head": signer_head.state_dict(),
                "label_map": label_map,
                "signer_map": signer_map,
                "args": vars(args),
                "epoch": ep,
                "score": score,
            }, best_path)

        flag = "  *best*" if is_best else ""
        print(f"ep {ep:3d}/{args.epochs} ({ep_dt:.1f}s) | "
              f"loss {tr['loss']:.3f} arc {tr['arc']:.3f} sup {tr['sup']:.3f} "
              f"dann {tr['dann']:.3f} (a={alpha:.3f}) acc {tr['acc']:.3f} | "
              f"minds {ev['minds_top1']:.3f}  v-top1 {ev['v_top1']:.3f}  "
              f"v-top5 {ev['v_top5']:.3f}{flag}")

        history.append({
            "epoch": ep, **{f"tr_{k}": v for k, v in tr.items()},
            **ev, "alpha": alpha, "lr": optimizer.param_groups[0]["lr"],
        })
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    elapsed = time.time() - t0
    print(f"\nTreino concluído em {elapsed/60:.1f} min. "
          f"Best ({args.best_by}): {best_score:.4f}")

    print("\nAvaliando no test set com checkpoint best...")
    ckpt = torch.load(best_path, map_location=device)
    backbone.load_state_dict(ckpt["backbone"])
    proj.load_state_dict(ckpt["proj"])
    arc_head.load_state_dict(ckpt["arc_head"])

    te = evaluate(backbone, test_loader_minds, test_loader_v,
                  gallery_loader, arc_head, device)

    out_text = [
        f"=== Resultados finais — tag={args.tag} (fold {fold_dir.name}) ===",
        f"Best epoch:        {ckpt['epoch']}",
        f"Best {args.best_by}: {ckpt['score']:.4f}",
        f"",
        f"TEST minds top-1:    {te['minds_top1']:.4f}",
        f"TEST v-librasil top-1: {te['v_top1']:.4f}",
        f"TEST v-librasil top-5: {te['v_top5']:.4f}",
        f"",
        f"hyperparams: {json.dumps(vars(args), default=str)}",
    ]
    out_str = "\n".join(out_text)
    print()
    print(out_str)
    (out_dir / "test.txt").write_text(out_str)


if __name__ == "__main__":
    main()
