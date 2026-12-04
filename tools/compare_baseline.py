#!/usr/bin/env python
"""Paired significance tests between our model and the baseline.

Pairs runs by seed, pulls the best coco/segm_mAP from each, then runs a paired
t-test (parametric) and Wilcoxon signed-rank (non-parametric, safer for n=5),
exactly as sketched in step 7 of training_pipeline.txt.

Example:
    python tools/compare_baseline.py \
        --ours "work_dirs/ctxcp_seed*" \
        --baseline "work_dirs/baseline_seed*"
"""
import argparse
import glob
import os

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from best_aggregate import best_metric  # reuse the extractor


def _seed_key(path):
    base = os.path.basename(path.rstrip("/"))
    # expects a trailing integer, e.g. ..._seed3
    digits = "".join(c for c in base if c.isdigit())
    return int(digits) if digits else base


def collect(glob_pat, metric):
    runs = sorted(glob.glob(glob_pat), key=_seed_key)
    out = {}
    for r in runs:
        out[_seed_key(r)] = best_metric(r, metric)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--metric", default="coco/segm_mAP")
    args = ap.parse_args()

    ours_d = collect(args.ours, args.metric)
    base_d = collect(args.baseline, args.metric)

    seeds = sorted(set(ours_d) & set(base_d))
    if not seeds:
        raise SystemExit("No matching seeds between the two globs.")

    ours = np.array([ours_d[s] for s in seeds], dtype=float)
    baseline = np.array([base_d[s] for s in seeds], dtype=float)

    diff = ours - baseline
    print(f"metric            : {args.metric}")
    print(f"paired seeds      : {seeds}")
    print(f"ours              : {np.round(ours, 4).tolist()}")
    print(f"baseline          : {np.round(baseline, 4).tolist()}")
    print(f"mean (ours)       : {ours.mean():.4f} ± {ours.std(ddof=1):.4f}")
    print(f"mean (baseline)   : {baseline.mean():.4f} ± {baseline.std(ddof=1):.4f}")
    print(f"mean improvement  : {diff.mean():+.4f} ({100*diff.mean()/baseline.mean():+.2f} %)")
    print("-" * 60)

    t = ttest_rel(ours, baseline)
    print(f"paired t-test     : t={t.statistic:.4f}, p={t.pvalue:.6f}")
    try:
        w = wilcoxon(ours, baseline)
        print(f"Wilcoxon signed   : W={w.statistic:.4f}, p={w.pvalue:.6f}")
    except ValueError as e:
        print(f"Wilcoxon signed   : skipped ({e})")


if __name__ == "__main__":
    main()