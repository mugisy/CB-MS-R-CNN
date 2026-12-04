#!/usr/bin/env bash
set -euo pipefail
# Strictly additive chain. Each row inherits the previous via _base_.
for CFG in A1_vanilla_copypaste A2_classbalanced A3_context_aware \
           A4_bce_dice A5_seesaw_normed A6_mask_scoring; do
  for S in 0 1 2 3 4; do
    python tools/train.py configs/sidewalk/$CFG.py \
      --amp --cfg-options randomness.seed=$S \
      --work-dir work_dirs/${CFG}_seed$S
  done
done