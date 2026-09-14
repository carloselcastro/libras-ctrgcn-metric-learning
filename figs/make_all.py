#!/usr/bin/env python3
"""figs/make_all.py — Orquestrador: gera todas as figuras do artigo."""
import subprocess
import sys
from pathlib import Path

FIGS = Path(__file__).parent

SCRIPTS = [
    "make_pipeline.py",
    "make_dann_zoom.py",
    "make_loss_curves.py",
    "make_aug_bars.py",
    "make_tsne_grid.py",
    "make_recall_curve.py",
    "make_teaser.py",
    "make_demo_screenshot.py",
]

if __name__ == "__main__":
    ok = failed = 0
    for s in SCRIPTS:
        print(f"\n{'='*50}")
        print(f"==> {s}")
        print('='*50)
        result = subprocess.run([sys.executable, str(FIGS / s)], check=False)
        if result.returncode == 0:
            ok += 1
        else:
            print(f"  ERRO em {s} (código {result.returncode})")
            failed += 1

    print(f"\n{'='*50}")
    print(f"make_all.py: {ok} OK / {failed} com erro")
    print(f"PDFs em: {FIGS}/")
    if failed:
        sys.exit(1)
