#!/usr/bin/env python3
"""
train_supcon.py
===============

Treino multi-tarefa do CTR-GCN com ArcFace + SupCon, sobre os splits LOO
do v-librasil + minds-libras unificados.

Pipeline:
  forward(view1) -> embedding e1 -> ArcFace(e1, y) -> CE
                                  -> Projection(e1) -> z1
  forward(view2) -> embedding e2 -> Projection(e2) -> z2

  L = L_arcface + lambda_supcon * L_supcon([z1, z2], y)

A view2 só serve para SupCon — não atravessa a head ArcFace, evitando
gradiente duplicado no classificador.

Optimização:
  AdamW, cosine schedule, mixed precision (fp16) para caber em <8GB.
  Batch size 24 efetivo (12 físico × 2 views) com gradient accumulation 2.

Avaliação por época (val):
  - minds: top-1 ArcFace
  - v-librasil: top-1 retrieval (kNN cosseno em galeria fixa = train v-librasil)

Saídas:
  results/<tag>/
    history.csv         por época
    best.pt             checkpoint pelo critério --best-by
    train.log           stdout reespelhado
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# raiz do projeto no path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.skeleton_dataset import SkeletonDataset, make_label_map
from data.augment import SkeletonAugment
from data.pk_sampler import PKBatchSampler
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
# Avaliação por retrieval simples (top-1, top-5 para v-librasil)
# ============================================================
@torch.no_grad()
def extract_embeddings(model: nn.Module, loader, device):
    """Retorna embed (N, D), labels (N,), dataset_id (N,), nomes (lista)."""
    model.eval()
    embs, ys, dids, names = [], [], [], []
    for x, y, did, vn in loader:
        x = x.to(device, non_blocking=True)
        e = model(x)
        e = F.normalize(e, dim=-1)
        embs.append(e.cpu())
        ys.append(y)
        dids.append(did)
        names.extend(list(vn))
    embs = torch.cat(embs, dim=0)
    ys = torch.cat(ys, dim=0)
    dids = torch.cat(dids, dim=0)
    return embs, ys, dids, names


def retrieval_topk(emb_q: torch.Tensor, y_q: torch.Tensor,
                   emb_g: torch.Tensor, y_g: torch.Tensor,
                   ks=(1, 5)) -> dict:
    """kNN cosseno -> top-k accuracy."""
    if len(emb_q) == 0 or len(emb_g) == 0:
        return {f"top{k}": 0.0 for k in ks}
    sim = emb_q @ emb_g.T  # (Nq, Ng), todos normalizados
    out = {}
    for k in ks:
        top = sim.topk(k=min(k, sim.shape[1]), dim=1).indices  # (Nq, k)
        pred = y_g[top]  # (Nq, k)
        match = (pred == y_q.unsqueeze(1)).any(dim=1).float().mean().item()
        out[f"top{k}"] = match
    return out


def evaluate(model, val_loader_minds, val_loader_v, gallery_loader_v,
             arc_head, device):
    """Retorna dict de métricas (acc minds, top-1/top-5 v-librasil retrieval)."""
    out = {}

    # ---- minds: ArcFace closed-set ----
    if val_loader_minds is not None and len(val_loader_minds.dataset) > 0:
        model.eval(); arc_head.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y, did, vn in val_loader_minds:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                e = model(x)
                logits = arc_head(e)  # sem labels: cos*s
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += x.size(0)
        out["minds_top1"] = correct / max(total, 1)
    else:
        out["minds_top1"] = 0.0

    # ---- v-librasil: retrieval ----
    if val_loader_v is not None and len(val_loader_v.dataset) > 0:
        eg, yg, _, _ = extract_embeddings(model, gallery_loader_v, device)
        eq, yq, _, _ = extract_embeddings(model, val_loader_v, device)
        m = retrieval_topk(eq, yq, eg, yg, ks=(1, 5))
        out["v_top1"] = m["top1"]
        out["v_top5"] = m["top5"]
    else:
        out["v_top1"] = 0.0
        out["v_top5"] = 0.0

    return out


# ============================================================
# Treino
# ============================================================
def train_one_epoch(model, proj, arc_head, loader, optimizer, scaler,
                    supcon, lambda_arc, lambda_sup, device, accum_steps=1):
    model.train(); proj.train(); arc_head.train()
    total_loss = 0.0
    total_arc = 0.0
    total_sup = 0.0
    total_correct = 0
    n_total = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        x1, x2, y, did, vn = batch
        x1 = x1.to(device, non_blocking=True)
        x2 = x2.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        B = x1.size(0)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            e1 = model(x1)
            e2 = model(x2)
            logits = arc_head(e1, y)  # margem só na view 1
            loss_arc = F.cross_entropy(logits, y, label_smoothing=0.05)

            z1 = proj(e1)
            z2 = proj(e2)
            z = torch.stack([z1, z2], dim=1)  # (B, 2, D)
            loss_sup = supcon(z, y)

            loss = lambda_arc * loss_arc + lambda_sup * loss_sup
            loss = loss / accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(proj.parameters()) +
                    list(arc_head.parameters()),
                    max_norm=5.0,
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(proj.parameters()) +
                    list(arc_head.parameters()),
                    max_norm=5.0,
                )
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum_steps * B
        total_arc += loss_arc.item() * B
        total_sup += loss_sup.item() * B
        with torch.no_grad():
            # acc do treino sem a margem ArcFace — argmax nos logits puros (cos·s)
            pred = arc_head(e1).argmax(dim=1)
            total_correct += (pred == y).sum().item()
            n_total += B

    return {
        "loss": total_loss / max(n_total, 1),
        "arc": total_arc / max(n_total, 1),
        "sup": total_sup / max(n_total, 1),
        "acc": total_correct / max(n_total, 1),
    }


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--fold-dir", default="./splits/loo/fold1")
    ap.add_argument("--landmarks-dir", default="./landmarks")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--tag", default="ctrgcn_fold1")

    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum-steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--lambda-arc", type=float, default=0.1)
    ap.add_argument("--lambda-supcon", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--arc-margin", type=float, default=0.2)
    ap.add_argument("--arc-scale", type=float, default=30.0)

    # PK sampler (opt-in): garante P classes × K amostras por batch.
    # Indispensável para SupCon supervisionada em few-shot com >>1k classes.
    ap.add_argument("--use-pk", action="store_true",
                    help="usa PK batch sampler (P classes x K amostras/classe)")
    ap.add_argument("--pk-p", type=int, default=8,
                    help="número de classes por batch (PK sampler)")
    ap.add_argument("--pk-k", type=int, default=2,
                    help="amostras por classe por batch (PK sampler)")

    ap.add_argument("--t-fix", type=int, default=60)
    ap.add_argument("--base-ch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--best-by", default="v_top1",
                    choices=["v_top1", "minds_top1", "combined"])

    # filtro single-dataset (útil pra estabelecer teto de acurácia em
    # minds-libras isoladamente — defesa metodológica do projeto)
    ap.add_argument("--minds-only", action="store_true",
                    help="treina/avalia só em minds-libras (closed-set 20-way)")
    ap.add_argument("--v-only", action="store_true",
                    help="treina/avalia só em v-librasil")

    # smoke test rápido
    ap.add_argument("--smoke", action="store_true",
                    help="trunca dados para verificação rápida")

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

    # ---------- splits ----------
    df_train = pd.read_csv(fold_dir / "train.csv")
    df_val = pd.read_csv(fold_dir / "val.csv")
    df_test = pd.read_csv(fold_dir / "test.csv")
    df_gallery = pd.read_csv(fold_dir / "gallery.csv")

    # filtros opcionais por dataset (ANTES de qualquer outra coisa)
    if args.minds_only and args.v_only:
        raise ValueError("--minds-only e --v-only são mutuamente exclusivos")
    if args.minds_only:
        keep = "minds-libras"
        for nm, df in [("train", df_train), ("val", df_val),
                       ("test", df_test), ("gallery", df_gallery)]:
            df.drop(df[df["dataset"] != keep].index, inplace=True)
            df.reset_index(drop=True, inplace=True)
        print(f"[--minds-only] Filtrado para dataset='{keep}'.")
    elif args.v_only:
        keep = "v-librasil"
        for nm, df in [("train", df_train), ("val", df_val),
                       ("test", df_test), ("gallery", df_gallery)]:
            df.drop(df[df["dataset"] != keep].index, inplace=True)
            df.reset_index(drop=True, inplace=True)
        print(f"[--v-only] Filtrado para dataset='{keep}'.")

    if args.smoke:
        df_train = df_train.sample(min(200, len(df_train)), random_state=0).reset_index(drop=True)
        df_val = df_val.sample(min(80, len(df_val)), random_state=0).reset_index(drop=True)
        df_gallery = df_gallery.sample(min(200, len(df_gallery)), random_state=0).reset_index(drop=True)
        df_test = df_test.sample(min(80, len(df_test)), random_state=0).reset_index(drop=True)

    label_map = make_label_map(df_train)
    n_classes = len(label_map)
    print(f"Train:   {len(df_train)}    Val: {len(df_val)}    "
          f"Gallery: {len(df_gallery)}    Test: {len(df_test)}")
    print(f"Classes (train): {n_classes}")

    # filtrar val/test/gallery para classes vistas em train
    for name, df in [("val", df_val), ("test", df_test), ("gallery", df_gallery)]:
        before = len(df)
        df.drop(df[~df["class"].isin(label_map)].index, inplace=True)
        if len(df) != before:
            print(f"  {name}: filtrei {before - len(df)} amostras de classes não vistas")
    df_val.reset_index(drop=True, inplace=True)
    df_test.reset_index(drop=True, inplace=True)
    df_gallery.reset_index(drop=True, inplace=True)

    # split val por dataset
    df_val_minds = df_val[df_val["dataset"] == "minds-libras"].reset_index(drop=True)
    df_val_v = df_val[df_val["dataset"] == "v-librasil"].reset_index(drop=True)
    df_test_minds = df_test[df_test["dataset"] == "minds-libras"].reset_index(drop=True)
    df_test_v = df_test[df_test["dataset"] == "v-librasil"].reset_index(drop=True)

    # ---------- datasets ----------
    aug = SkeletonAugment(seed=args.seed)
    ds_train = SkeletonDataset(df_train, label_map, args.landmarks_dir,
                               T_fix=args.t_fix, augment=aug, two_views=True)
    ds_val_minds = SkeletonDataset(df_val_minds, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_val_v = SkeletonDataset(df_val_v, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_test_minds = SkeletonDataset(df_test_minds, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_test_v = SkeletonDataset(df_test_v, label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_gallery = SkeletonDataset(df_gallery, label_map, args.landmarks_dir, T_fix=args.t_fix)

    pin = (device.type == "cuda")
    if args.use_pk:
        pk_sampler = PKBatchSampler(
            df_train, label_map, P=args.pk_p, K=args.pk_k, seed=args.seed,
        )
        print(f"PK sampler ativado: {pk_sampler.stats()}")
        train_loader = DataLoader(
            ds_train, batch_sampler=pk_sampler,
            num_workers=args.num_workers, pin_memory=pin,
        )
    else:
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

    # ---------- modelo ----------
    A = get_adjacency()
    backbone = CTRGCN(in_channels=12, adjacency=A, base_ch=args.base_ch).to(device)
    proj = ProjectionMLP(backbone.out_dim, hidden_dim=256, out_dim=128).to(device)
    arc_head = ArcFaceHead(backbone.out_dim, n_classes,
                           s=args.arc_scale, m=args.arc_margin).to(device)

    n_params = (sum(p.numel() for p in backbone.parameters() if p.requires_grad)
                + sum(p.numel() for p in proj.parameters() if p.requires_grad)
                + sum(p.numel() for p in arc_head.parameters() if p.requires_grad))
    print(f"Parâmetros totais: {n_params/1e6:.2f}M  (backbone: {sum(p.numel() for p in backbone.parameters())/1e6:.2f}M)")

    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(proj.parameters()) + list(arc_head.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    # warmup linear seguido de cosine
    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(args.warmup_epochs, 1)
        # cosine entre [warmup, epochs]
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        import math as _m
        return 0.5 * (1 + _m.cos(_m.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None
    supcon = SupConLoss(args.temperature).to(device)

    # ---------- treino ----------
    history = []
    best_score = -1.0
    best_path = out_dir / "best.pt"
    print(f"\nIniciando treino — {args.epochs} épocas\n")
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr = train_one_epoch(
            backbone, proj, arc_head, train_loader, optimizer, scaler,
            supcon, args.lambda_arc, args.lambda_supcon, device,
            accum_steps=args.accum_steps,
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
                "label_map": label_map,
                "args": vars(args),
                "epoch": ep,
                "score": score,
            }, best_path)

        flag = "  *best*" if is_best else ""
        print(f"ep {ep:3d}/{args.epochs} ({ep_dt:.1f}s) | "
              f"loss {tr['loss']:.3f} arc {tr['arc']:.3f} sup {tr['sup']:.3f} "
              f"acc {tr['acc']:.3f} | "
              f"minds {ev['minds_top1']:.3f}  v-top1 {ev['v_top1']:.3f}  "
              f"v-top5 {ev['v_top5']:.3f}{flag}")

        history.append({
            "epoch": ep, **{f"tr_{k}": v for k, v in tr.items()},
            **ev, "lr": optimizer.param_groups[0]["lr"],
        })
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    elapsed = time.time() - t0
    print(f"\nTreino concluído em {elapsed/60:.1f} min. "
          f"Best ({args.best_by}): {best_score:.4f}")

    # ---------- teste com best ----------
    print("\nAvaliando no test set com checkpoint best...")
    ckpt = torch.load(best_path, map_location=device)
    backbone.load_state_dict(ckpt["backbone"])
    proj.load_state_dict(ckpt["proj"])
    arc_head.load_state_dict(ckpt["arc_head"])

    te = evaluate(backbone, test_loader_minds, test_loader_v,
                  gallery_loader, arc_head, device)

    out_text = []
    out_text.append(f"=== Resultados finais — tag={args.tag} (fold {fold_dir.name}) ===")
    out_text.append(f"Best epoch:        {ckpt['epoch']}")
    out_text.append(f"Best {args.best_by}: {ckpt['score']:.4f}")
    out_text.append(f"")
    out_text.append(f"TEST minds top-1:    {te['minds_top1']:.4f}")
    out_text.append(f"TEST v-librasil top-1: {te['v_top1']:.4f}")
    out_text.append(f"TEST v-librasil top-5: {te['v_top5']:.4f}")
    out_text.append(f"")
    out_text.append(f"hyperparams: {json.dumps(vars(args), default=str)}")
    out_str = "\n".join(out_text)
    print()
    print(out_str)
    (out_dir / "test.txt").write_text(out_str)


if __name__ == "__main__":
    main()
