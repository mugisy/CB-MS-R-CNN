#!/usr/bin/env python
"""Aggregate best-checkpoint segm/bbox mAP across seed runs.

Scans one or more work_dirs, reads each run's scalar log (vis_data/*.json or
the scalars.json emitted by the LoggerHook), extracts the best `coco/segm_mAP`
(the metric CheckpointHook selects on with save_best), and reports mean ± std
across seeds. Usage mirrors step 8 of training_pipeline.txt.

Example:
    python tools/best_aggregate.py --glob "work_dirs/ctxcp_seed*"
    python tools/best_aggregate.py --glob "work_dirs/baseline_seed*" \
                                   --metrics coco/segm_mAP coco/bbox_mAP
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def _iter_scalar_records(work_dir):
    """Yield dicts of logged scalars from an MMEngine work_dir."""
    patterns = [
        os.path.join(work_dir, "*", "vis_data", "scalars.json"),
        os.path.join(work_dir, "vis_data", "scalars.json"),
        os.path.join(work_dir, "*", "vis_data", "*.json"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))
    for fp in sorted(set(files)):
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def best_metric(work_dir, metric):
    best = None
    for rec in _iter_scalar_records(work_dir):
        if metric in rec:
            v = float(rec[metric])
            best = v if best is None else max(best, v)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True,
                    help='Quoted glob of seed work_dirs, e.g. "work_dirs/ctxcp_seed*"')
    ap.add_argument("--metrics", nargs="+",
                    default=["coco/segm_mAP", "coco/segm_mAP_75", "coco/bbox_mAP"])
    args = ap.parse_args()

    runs = sorted(glob.glob(args.glob))
    if not runs:
        raise SystemExit(f"No work_dirs matched: {args.glob}")

    table = defaultdict(list)
    print(f"{'run':40s} " + " ".join(f"{m:>18s}" for m in args.metrics))
    for run in runs:
        row = []
        for m in args.metrics:
            v = best_metric(run, m)
            row.append(v)
            if v is not None:
                table[m].append(v)
        print(f"{os.path.basename(run):40s} "
              + " ".join(f"{(v if v is not None else float('nan')):18.4f}" for v in row))

    print("-" * 80)
    for m in args.metrics:
        vals = np.array(table[m], dtype=float)
        if vals.size:
            print(f"{m:40s} mean={vals.mean():.4f}  std={vals.std(ddof=1):.4f}  "
                  f"n={vals.size}  values={np.round(vals, 4).tolist()}")


if __name__ == "__main__":
    main()