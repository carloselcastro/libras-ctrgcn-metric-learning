#!/usr/bin/env python3
"""
eval/aggregate_results.py
==========================
Parses all test.txt files from results/ and experiment result directories.
Generates:
  results/results_main.csv   — per-(experiment, config, fold, seed, dataset, metric, value)
  results/summary_main.csv   — per-(experiment, config, dataset, metric): mean, std, ci_low, ci_high, n
  results/deltas.csv         — pairwise deltas with bootstrap CI

Bootstrap CI: n=10000 resamples, 95% percentile interval.

Usage:
  python -m eval.aggregate_results
  python -m eval.aggregate_results --results-root results/experiments
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ── Canonical tag → (experiment, config, fold, seed) mapping ─────────────────
# Existing runs in results/ (not under results/experiments/)
KNOWN_TAGS = {
    "ctrgcn_joint_random":       ("baseline", "joint_random_aug",  "fold1", 42),
    "ctrgcn_joint_random_fold2": ("baseline", "joint_random_aug",  "fold2", 42),
    "ctrgcn_joint_random_fold3": ("baseline", "joint_random_aug",  "fold3", 42),
    "ctrgcn_dann_fold1":         ("dann",     "dann_standard_aug", "fold1", 42),
    "ctrgcn_dann_fold2":         ("dann",     "dann_standard_aug", "fold2", 42),
    "ctrgcn_dann_fold3":         ("dann",     "dann_standard_aug", "fold3", 42),
    "ablation_aug_none":         ("ablation", "no_aug",            "fold1", 42),
    "ablation_aug_spatial":      ("ablation", "spatial_aug",       "fold1", 42),
    "ablation_aug_temporal":     ("ablation", "temporal_aug",      "fold1", 42),
}

# Tags to exclude from analysis (smoke tests, failed runs, discarded configs)
EXCLUDED_TAGS = {
    "ctrgcn_dann_smoke", "ctrgcn_fold1_pk", "ctrgcn_joint_aug",
    "ctrgcn_joint_pk", "ctrgcn_minds_only", "ctrgcn_minds_only_pk",
    "pk_smoke", "best_smoke", "ctrgcn_joint_random_fold",
}

# Regex patterns for test.txt lines
_MINDS_RE  = re.compile(r"TEST minds top-1:\s+([\d.]+)")
_V1_RE     = re.compile(r"TEST v-librasil top-1:\s+([\d.]+)")
_V5_RE     = re.compile(r"TEST v-librasil top-5:\s+([\d.]+)")
_V10_RE    = re.compile(r"TEST v-librasil top-10:\s+([\d.]+)")
_HYPER_RE  = re.compile(r"hyperparams:\s+(\{.*\})")
_EPOCH_RE  = re.compile(r"Best epoch:\s+(\d+)")


def parse_test_txt(path: Path) -> dict | None:
    text = path.read_text()
    r = {}
    for pat, key in [(_MINDS_RE, "minds_top1"), (_V1_RE, "v_top1"),
                     (_V5_RE, "v_top5"), (_V10_RE, "v_top10")]:
        m = pat.search(text)
        if m:
            r[key] = float(m.group(1))
    m = _HYPER_RE.search(text)
    if m:
        r["hyperparams"] = json.loads(m.group(1))
    m = _EPOCH_RE.search(text)
    if m:
        r["best_epoch"] = int(m.group(1))
    return r if r else None


def tag_from_path(p: Path) -> str:
    """Infer run tag from directory name."""
    return p.parent.name


def classify_tag(tag: str, args_hyper: dict | None) -> tuple[str, str, str, int]:
    """Return (experiment, config, fold, seed) for a given tag."""
    if tag in KNOWN_TAGS:
        return KNOWN_TAGS[tag]

    # Try to infer from hyperparams
    seed = int(args_hyper.get("seed", 42)) if args_hyper else 42
    fold_dir = args_hyper.get("fold_dir", "fold1") if args_hyper else "fold1"
    fold = re.search(r"fold\d", fold_dir)
    fold = fold.group(0) if fold else "fold1"

    # Parse experiment type from tag
    if "dann" in tag and "no_aug" in tag:
        return ("dann_no_aug", "dann_no_aug", fold, seed)
    if "dann" in tag:
        return ("dann", "dann_standard_aug", fold, seed)
    if "ce_only" in tag:
        return ("ce_only", "ce_only", fold, seed)
    if "arcface_only" in tag:
        return ("arcface_only", "arcface_only", fold, seed)
    if "no_aug" in tag:
        return ("baseline_no_aug", "no_aug", fold, seed)
    return ("unknown", tag, fold, seed)


def expand_to_rows(tag: str, parsed: dict, base_path: Path) -> list[dict]:
    """Convert parsed test.txt into long-format rows."""
    hp = parsed.get("hyperparams")
    experiment, config, fold, seed = classify_tag(tag, hp)
    rows = []
    metric_map = {
        "minds_top1": ("minds-libras", "top1"),
        "v_top1":     ("v-librasil",   "top1"),
        "v_top5":     ("v-librasil",   "top5"),
        "v_top10":    ("v-librasil",   "top10"),
    }
    for key, (dataset, metric) in metric_map.items():
        if key in parsed:
            rows.append({
                "experiment": experiment,
                "config": config,
                "fold": fold,
                "seed": seed,
                "dataset": dataset,
                "metric": metric,
                "value": parsed[key],
                "best_epoch": parsed.get("best_epoch"),
                "source": str(base_path.relative_to(ROOT)),
            })
    return rows


def bootstrap_ci(values: np.ndarray, n: int = 10000, alpha: float = 0.05,
                 rng: np.random.Generator | None = None) -> tuple[float, float]:
    rng = rng or np.random.default_rng(42)
    boot = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return lo, hi


def compute_deltas(df_long: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Compute paired bootstrap deltas between DANN and baseline."""
    rows = []
    configs_to_compare = [
        ("dann_standard_aug", "joint_random_aug", "DANN vs Baseline (standard aug)"),
        ("dann_no_aug",       "no_aug",           "DANN_no_aug vs Baseline_no_aug"),
    ]
    for cfg_a, cfg_b, label in configs_to_compare:
        for dataset in ["minds-libras", "v-librasil"]:
            for metric in ["top1", "top5", "top10"]:
                a = df_long[(df_long["config"] == cfg_a) & (df_long["dataset"] == dataset)
                            & (df_long["metric"] == metric)]["value"].values
                b = df_long[(df_long["config"] == cfg_b) & (df_long["dataset"] == dataset)
                            & (df_long["metric"] == metric)]["value"].values
                if len(a) == 0 or len(b) == 0:
                    continue
                delta_mean = float(np.mean(a) - np.mean(b))
                delta_std = float(np.std(a - b[:len(a)]) if len(a) == len(b) else np.nan)
                # bootstrap on per-fold deltas if paired, else on diff of means
                if len(a) == len(b):
                    diffs = a - b
                    ci_lo, ci_hi = bootstrap_ci(diffs, rng=rng)
                else:
                    # unpaired: bootstrap each independently
                    boot_a = rng.choice(a, size=(10000, len(a)), replace=True).mean(1)
                    boot_b = rng.choice(b, size=(10000, len(b)), replace=True).mean(1)
                    boot_diff = boot_a - boot_b
                    ci_lo, ci_hi = float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))
                rows.append({
                    "comparison": label,
                    "dataset": dataset,
                    "metric": metric,
                    "n_a": len(a),
                    "n_b": len(b),
                    "mean_delta": delta_mean,
                    "std_delta": delta_std,
                    "ci_lo_95": ci_lo,
                    "ci_hi_95": ci_hi,
                    "significant": bool(ci_lo > 0 or ci_hi < 0),
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    args = ap.parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect all test.txt files
    all_rows: list[dict] = []
    found = list(results_root.rglob("test.txt"))
    print(f"Found {len(found)} test.txt files under {results_root}")

    for test_path in sorted(found):
        tag = tag_from_path(test_path)
        if tag in EXCLUDED_TAGS:
            print(f"  [EXCL] {tag}")
            continue
        parsed = parse_test_txt(test_path)
        if not parsed:
            print(f"  [SKIP] {test_path}: could not parse")
            continue
        rows = expand_to_rows(tag, parsed, test_path)
        all_rows.extend(rows)
        if rows:
            print(f"  {tag}: {len(rows)} metric rows, config={rows[0]['config']}, fold={rows[0]['fold']}, seed={rows[0]['seed']}")

    if not all_rows:
        print("No results found.")
        return

    df_long = pd.DataFrame(all_rows)
    long_path = out_dir / "results_main.csv"
    df_long.to_csv(long_path, index=False)
    print(f"\nSaved {len(df_long)} rows → {long_path}")

    # Summary with bootstrap CI
    rng = np.random.default_rng(42)
    summary_rows = []
    for (experiment, config, dataset, metric), sub in df_long.groupby(
            ["experiment", "config", "dataset", "metric"]):
        vals = sub["value"].values
        n = len(vals)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci_lo, ci_hi = bootstrap_ci(vals, n=args.bootstrap_n, rng=rng) if n > 1 else (mean, mean)
        summary_rows.append({
            "experiment": experiment,
            "config": config,
            "dataset": dataset,
            "metric": metric,
            "n_runs": n,
            "mean": mean,
            "std": std,
            "ci_lo_95": ci_lo,
            "ci_hi_95": ci_hi,
        })
    df_summary = pd.DataFrame(summary_rows)
    summary_path = out_dir / "summary_main.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"Saved {len(df_summary)} rows → {summary_path}")

    # Deltas
    df_deltas = compute_deltas(df_long, rng)
    if len(df_deltas) > 0:
        deltas_path = out_dir / "deltas.csv"
        df_deltas.to_csv(deltas_path, index=False)
        print(f"Saved {len(df_deltas)} rows → {deltas_path}")

    # Print summary table
    print("\n=== MINDS Top-1 Summary ===")
    m_sub = df_summary[(df_summary["dataset"] == "minds-libras") & (df_summary["metric"] == "top1")]
    if len(m_sub) > 0:
        print(m_sub[["config", "n_runs", "mean", "std", "ci_lo_95", "ci_hi_95"]].round(4).to_string(index=False))

    print("\n=== V-Librasil Top-1 Summary ===")
    v_sub = df_summary[(df_summary["dataset"] == "v-librasil") & (df_summary["metric"] == "top1")]
    if len(v_sub) > 0:
        print(v_sub[["config", "n_runs", "mean", "std", "ci_lo_95", "ci_hi_95"]].round(4).to_string(index=False))

    if len(df_deltas) > 0:
        print("\n=== Bootstrap Deltas (DANN vs Baseline) ===")
        print(df_deltas[["comparison", "dataset", "metric", "mean_delta",
                          "ci_lo_95", "ci_hi_95", "significant"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
