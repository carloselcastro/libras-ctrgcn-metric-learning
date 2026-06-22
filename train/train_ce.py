#!/usr/bin/env python3
"""
train/train_ce.py
=================
Ablation baseline: CTR-GCN + CrossEntropy simples.
Sem ArcFace, sem SupCon, sem DANN. Serve como ponto mínimo de comparação
na tabela de ablação de arquitetura/loss.

Saídas em results/<tag>/ com o mesmo formato dos outros scripts:
  best.pt  (backbone, label_map, args, epoch, score)
  train.log
  history.csv
  test.txt

Para ser comparável com train_supcon.py e train_dann.py:
  - mesmo backbone CTRGCN
  - mesmo protocolo LOPO (train/val/test/gallery CSVs)
  - mesma avaliação V-Librasil por retrieval cosine
  - mesmo --aug-mode via train_ablation.py monkeypatch pattern

Uso:
    python train/train_ce.py \
        --fold-dir splits/loo/fold1 \
        --tag exp_ce_fold1_s42 \
        --epochs 40 --seed 42

    # sem augmentation:
    python train/train_ce.py --fold-dir ... --aug-mode none --tag ...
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ── aug-mode monkeypatch (idêntico ao train_ablation.py) ─────
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--aug-mode", default="full",
                  choices=["full", "spatial", "temporal", "none"])
_pre_args, _remaining = _pre.parse_known_args()

import data.augment as _am
_Orig = _am.SkeletonAugment
_MODE = _pre_args.aug_mode


class _AugPatched(_Orig):
    def __init__(self, **kwargs):
        if _MODE == "spatial":
            kwargs.update(p_time_warp=0.0, p_frame_drop=0.0, p_temporal_crop=0.0)
        elif _MODE == "temporal":
            kwargs.update(p_jitter=0.0, p_scale=0.0, p_rotate=0.0, p_translate=0.0)
        elif _MODE == "none":
            kwargs.update(
                p_jitter=0.0, p_scale=0.0, p_rotate=0.0, p_translate=0.0,
                p_time_warp=0.0, p_frame_drop=0.0, p_temporal_crop=0.0,
                p_joint_dropout=0.0,
            )
        super().__init__(**kwargs)


_am.SkeletonAugment = _AugPatched
sys.argv = [sys.argv[0]] + _remaining

# ── Imports reais ─────────────────────────────────────────────
from data.skeleton_dataset import SkeletonDataset, make_label_map
from data.augment import SkeletonAugment
from models.graph import get_adjacency
from models.ctr_gcn import CTRGCN


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s)
    def flush(self):
        for st in self.streams: st.flush()


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    embs, ys = [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        x = x.to(device, non_blocking=True)
        e = F.normalize(model(x), dim=-1)
        embs.append(e.cpu()); ys.append(y)
    return torch.cat(embs), torch.cat(ys)


def retrieval_topk(eq, yq, eg, yg, ks=(1, 5, 10)):
    if len(eq) == 0 or len(eg) == 0:
        return {f"top{k}": 0.0 for k in ks}
    sim = eq @ eg.T
    out = {}
    for k in ks:
        top = sim.topk(k=min(k, sim.shape[1]), dim=1).indices
        match = (yg[top] == yq.unsqueeze(1)).any(dim=1).float().mean().item()
        out[f"top{k}"] = match
    return out


def evaluate(model, cls_head, val_minds, val_v, gallery_v, device):
    out = {}
    # MINDS closed-set
    if val_minds and len(val_minds.dataset) > 0:
        model.eval(); cls_head.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_minds:
                x, y = batch[0].to(device), batch[1].to(device)
                logits = cls_head(model(x))
                correct += (logits.argmax(1) == y).sum().item()
                total += x.size(0)
        out["minds_top1"] = correct / max(total, 1)
    else:
        out["minds_top1"] = 0.0
    # V-Librasil retrieval
    if val_v and len(val_v.dataset) > 0:
        eg, yg = extract_embeddings(model, gallery_v, device)
        eq, yq = extract_embeddings(model, val_v, device)
        m = retrieval_topk(eq, yq, eg, yg, ks=(1, 5, 10))
        out["v_top1"] = m["top1"]; out["v_top5"] = m["top5"]; out["v_top10"] = m["top10"]
    else:
        out["v_top1"] = out["v_top5"] = out["v_top10"] = 0.0
    return out


def train_one_epoch(model, cls_head, loader, optimizer, scaler, device, accum_steps=1):
    model.train(); cls_head.train()
    total_loss = total_correct = n_total = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = cls_head(model(x))
            loss = F.cross_entropy(logits, y, label_smoothing=0.05) / accum_steps

        if scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum_steps == 0:
            if scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(cls_head.parameters()), 5.0)
                scaler.step(optimizer); scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(cls_head.parameters()), 5.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            total_loss += loss.item() * accum_steps * x.size(0)
            total_correct += (logits.argmax(1) == y).sum().item()
            n_total += x.size(0)

    return {"loss": total_loss / max(n_total, 1), "acc": total_correct / max(n_total, 1)}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--fold-dir", default="./splits/loo/fold1")
    ap.add_argument("--landmarks-dir", default="./landmarks")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--tag", default="ce_fold1_s42")
    ap.add_argument("--aug-mode", default="full",
                    choices=["full", "spatial", "temporal", "none"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum-steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--t-fix", type=int, default=60)
    ap.add_argument("--base-ch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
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
    print(f"Aug-mode:   {_MODE}")
    print(f"Device:     {device}")
    print(f"Hyperparams: {json.dumps({**vars(args), 'aug_mode': _MODE}, default=str)}\n")

    df_train = pd.read_csv(fold_dir / "train.csv")
    df_val   = pd.read_csv(fold_dir / "val.csv")
    df_test  = pd.read_csv(fold_dir / "test.csv")
    df_gallery = pd.read_csv(fold_dir / "gallery.csv")

    if args.smoke:
        df_train  = df_train.sample(min(200, len(df_train)), random_state=0).reset_index(drop=True)
        df_val    = df_val.sample(min(80, len(df_val)), random_state=0).reset_index(drop=True)
        df_gallery = df_gallery.sample(min(200, len(df_gallery)), random_state=0).reset_index(drop=True)
        df_test   = df_test.sample(min(80, len(df_test)), random_state=0).reset_index(drop=True)

    label_map = make_label_map(df_train)
    n_classes = len(label_map)

    for name, df in [("val", df_val), ("test", df_test), ("gallery", df_gallery)]:
        before = len(df)
        df.drop(df[~df["class"].isin(label_map)].index, inplace=True)
        df.reset_index(drop=True, inplace=True)
        if len(df) != before:
            print(f"  {name}: filtrei {before - len(df)} amostras de classes não vistas")

    aug = SkeletonAugment(seed=args.seed)
    ds_train   = SkeletonDataset(df_train, label_map, args.landmarks_dir,
                                  T_fix=args.t_fix, augment=aug, two_views=False)
    ds_val_m   = SkeletonDataset(df_val[df_val["dataset"]=="minds-libras"].reset_index(drop=True),
                                  label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_val_v   = SkeletonDataset(df_val[df_val["dataset"]=="v-librasil"].reset_index(drop=True),
                                  label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_test_m  = SkeletonDataset(df_test[df_test["dataset"]=="minds-libras"].reset_index(drop=True),
                                  label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_test_v  = SkeletonDataset(df_test[df_test["dataset"]=="v-librasil"].reset_index(drop=True),
                                  label_map, args.landmarks_dir, T_fix=args.t_fix)
    ds_gallery = SkeletonDataset(df_gallery, label_map, args.landmarks_dir, T_fix=args.t_fix)

    pin = (device.type == "cuda")
    kw_eval = dict(batch_size=args.batch_size*2, shuffle=False,
                   num_workers=args.num_workers, pin_memory=pin)
    train_loader   = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                                num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    val_loader_m   = DataLoader(ds_val_m,   **kw_eval)
    val_loader_v   = DataLoader(ds_val_v,   **kw_eval)
    test_loader_m  = DataLoader(ds_test_m,  **kw_eval)
    test_loader_v  = DataLoader(ds_test_v,  **kw_eval)
    gallery_loader = DataLoader(ds_gallery, **kw_eval)

    A = get_adjacency()
    backbone = CTRGCN(in_channels=12, adjacency=A, base_ch=args.base_ch).to(device)
    cls_head = nn.Linear(backbone.out_dim, n_classes).to(device)
    nn.init.xavier_uniform_(cls_head.weight); nn.init.zeros_(cls_head.bias)

    print(f"Backbone params: {sum(p.numel() for p in backbone.parameters() if p.requires_grad)/1e6:.2f}M")
    print(f"Classes: {n_classes}\n")

    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(cls_head.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)

    import math
    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(args.warmup_epochs, 1)
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    history = []
    best_score = -1.0
    best_path = out_dir / "best.pt"
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr = train_one_epoch(backbone, cls_head, train_loader, optimizer,
                             scaler, device, accum_steps=args.accum_steps)
        scheduler.step()

        ev = evaluate(backbone, cls_head, val_loader_m, val_loader_v, gallery_loader, device)
        ep_dt = time.time() - ep_t0

        score = (0.5*ev["v_top1"] + 0.5*ev["minds_top1"] if args.best_by == "combined"
                 else ev["v_top1"] if args.best_by == "v_top1" else ev["minds_top1"])

        is_best = score > best_score
        if is_best:
            best_score = score
            torch.save({"backbone": backbone.state_dict(),
                        "cls_head": cls_head.state_dict(),
                        "label_map": label_map,
                        "args": {**vars(args), "aug_mode": _MODE},
                        "epoch": ep, "score": score}, best_path)

        flag = "  *best*" if is_best else ""
        print(f"ep {ep:3d}/{args.epochs} ({ep_dt:.1f}s) | "
              f"loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"minds {ev['minds_top1']:.3f}  v-top1 {ev['v_top1']:.3f}  "
              f"v-top5 {ev['v_top5']:.3f}{flag}")

        history.append({"epoch": ep, **{f"tr_{k}": v for k, v in tr.items()}, **ev,
                         "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    elapsed = time.time() - t0
    print(f"\nTreino concluído em {elapsed/60:.1f} min. Best ({args.best_by}): {best_score:.4f}")

    print("\nAvaliando no test set com checkpoint best...")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    backbone.load_state_dict(ckpt["backbone"])
    cls_head.load_state_dict(ckpt["cls_head"])

    te = evaluate(backbone, cls_head, test_loader_m, test_loader_v, gallery_loader, device)

    lines = [
        f"=== Resultados finais — tag={args.tag} (fold {fold_dir.name}) ===",
        f"Best epoch:        {ckpt['epoch']}",
        f"Best {args.best_by}: {ckpt['score']:.4f}",
        f"",
        f"TEST minds top-1:    {te['minds_top1']:.4f}",
        f"TEST v-librasil top-1: {te['v_top1']:.4f}",
        f"TEST v-librasil top-5: {te['v_top5']:.4f}",
        f"TEST v-librasil top-10: {te['v_top10']:.4f}",
        f"",
        f"hyperparams: {json.dumps({**vars(args), 'aug_mode': _MODE}, default=str)}",
    ]
    out_str = "\n".join(lines)
    print(); print(out_str)
    (out_dir / "test.txt").write_text(out_str)


if __name__ == "__main__":
    main()
