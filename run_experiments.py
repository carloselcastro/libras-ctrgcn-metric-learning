#!/usr/bin/env python3
"""
run_experiments.py — lançador único dos experimentos.

Treina o CTR-GCN sobre os landmarks .npy já extraídos, em três setups:

  arcface_supcon  CTR-GCN + ArcFace + SupCon  (metric learning — setup principal)
  dann            o mesmo + cabeça DANN adversarial de sinalizador (opcional)
  ce              baseline só com Cross-Entropy (sem metric learning)

Cada treino salva em  results/<tag>/  os arquivos:
  history.csv   métricas por época
  best.pt       checkpoint do melhor critério (--best-by)
  test.txt      <<< resultado final no test set (é este que você me devolve)

Exemplos
--------
  # setup principal, um fold:
  python run_experiments.py --setup arcface_supcon --fold fold1 --seed 42

  # variante com DANN:
  python run_experiments.py --setup dann --fold fold1 --seed 42

  # tudo (3 folds x 3 seeds) de um setup:
  python run_experiments.py --setup arcface_supcon --fold all --seed all

  # ablação de augmentation:
  python run_experiments.py --setup arcface_supcon --fold fold1 --aug-mode none

Idempotente: se um run já tem test.txt, ele é pulado. Pode interromper e rodar
de novo que ele continua de onde parou.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = "results"
FOLDS = ["fold1", "fold2", "fold3"]
SEEDS = ["42", "123", "2026"]

# setup -> (módulo de treino, args específicos do setup)
SETUPS = {
    "arcface_supcon": ("train.train_ablation",
                       ["--lambda-arc", "0.3", "--lambda-supcon", "1.0"]),
    "dann":           ("train.train_dann_ablation",
                       ["--lambda-arc", "0.3", "--lambda-supcon", "1.0",
                        "--lambda-dann", "0.1"]),
    "ce":             ("train.train_ce", []),
}


def build_cmd(setup, fold, seed, args):
    module, setup_args = SETUPS[setup]
    tag = f"{setup}/{fold}/seed_{seed}"
    cmd = [
        sys.executable, "-m", module,
        "--fold-dir", f"splits/loo/{fold}",
        "--landmarks-dir", "landmarks",
        "--results-dir", RESULTS,
        "--tag", tag,
        "--seed", seed,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--best-by", args.best_by,
        "--aug-mode", args.aug_mode,
        *setup_args,
    ]
    return tag, cmd


def main():
    ap = argparse.ArgumentParser(
        description="Lançador dos experimentos CTR-GCN (ArcFace+SupCon / DANN / CE).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--setup", required=True, choices=list(SETUPS),
                    help="qual configuração treinar")
    ap.add_argument("--fold", default="fold1",
                    help="fold1 | fold2 | fold3 | all")
    ap.add_argument("--seed", default="42",
                    help="42 | 123 | 2026 | all")
    ap.add_argument("--aug-mode", default="full",
                    choices=["full", "spatial", "temporal", "none"],
                    help="modo de data augmentation (default: full)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="16 cabe em GPUs de 8 GB")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--best-by", default="minds_top1",
                    choices=["minds_top1", "v_top1", "combined"],
                    help="critério de seleção do checkpoint. minds_top1 é "
                         "leak-free (não olha o sinalizador de teste).")
    args = ap.parse_args()

    folds = FOLDS if args.fold == "all" else [args.fold]
    seeds = SEEDS if args.seed == "all" else [args.seed]

    runs = [(f, s) for f in folds for s in seeds]
    n = len(runs)
    print(f"== {args.setup}: {n} run(s) — folds={folds} seeds={seeds} ==\n")

    ok = skipped = fail = 0
    t0 = time.time()
    for i, (fold, seed) in enumerate(runs, 1):
        tag, cmd = build_cmd(args.setup, fold, seed, args)
        out = ROOT / RESULTS / tag / "test.txt"
        if out.exists():
            print(f"[{i}/{n}] pulando (já concluído): {tag}")
            skipped += 1
            continue
        print(f"[{i}/{n}] >>> {tag}")
        print("    " + " ".join(cmd))
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        if rc == 0 and out.exists():
            ok += 1
            print(f"[{i}/{n}] OK: {tag}\n")
        else:
            fail += 1
            print(f"[{i}/{n}] FALHOU (rc={rc}): {tag}\n", file=sys.stderr)

    dt = (time.time() - t0) / 60
    print(f"\nFIM: {ok} OK, {skipped} pulados, {fail} falhas — {dt:.0f} min.")
    print("Compacte a pasta results/ e devolva para o professor.")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
