#!/usr/bin/env python
"""Compute inverse-frequency copy-paste weights from a COCO annotation file.

Reproduces the recipe commented in mask-rcnn_r50_fpn_ctxcp_concrete.py:
    w_c = 1 / count_c, then normalise so the mean weight is ~1.
Prints a list you can paste straight into `class_weights`.

Example:
    python tools/compute_class_weights.py \
        --ann data/sidewalk_concrete/annotations/instances_train.json \
        --classes crack defective_curb spalling weed
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    args = ap.parse_args()

    with open(args.ann) as f:
        coco = json.load(f)

    # map COCO category_id -> contiguous model index via the class name order
    name_to_modelidx = {c: i for i, c in enumerate(args.classes)}
    catid_to_name = {c["id"]: c["name"] for c in coco["categories"]}

    counts = np.zeros(len(args.classes), dtype=np.float64)
    for ann in coco["annotations"]:
        name = catid_to_name.get(ann["category_id"])
        if name in name_to_modelidx:
            counts[name_to_modelidx[name]] += 1

    if (counts == 0).any():
        print("WARNING: some classes have zero instances:",
              [args.classes[i] for i in np.where(counts == 0)[0]])
        counts = np.clip(counts, 1.0, None)

    inv = 1.0 / counts
    weights = inv / inv.mean()          # normalise mean -> 1.0

    print("instance counts :", dict(zip(args.classes, counts.astype(int).tolist())))
    print("class_weights   =", [round(float(w), 2) for w in weights])


if __name__ == "__main__":
    main()