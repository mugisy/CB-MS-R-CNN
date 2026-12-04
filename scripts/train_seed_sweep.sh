#!/usr/bin/env bash
set -euo pipefail
for S in 0 1 2 3 4; do
  python tools/train.py configs/sidewalk/mask-rcnn_r50_fpn_ctxcp_concrete.py \
    --amp --cfg-options randomness.seed=$S \
    --work-dir work_dirs/ctxcp_seed$S
done
for S in 0 1 2 3 4; do
  python tools/train.py configs/sidewalk/mask-rcnn_r50_fpn_baseline_concrete.py \
    --amp --cfg-options randomness.seed=$S \
    --work-dir work_dirs/baseline_seed$S
done