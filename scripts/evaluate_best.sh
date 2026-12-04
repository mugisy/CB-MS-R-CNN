#!/usr/bin/env bash
set -euo pipefail
CFG=configs/sidewalk/mask-rcnn_r50_fpn_ctxcp_concrete.py
CKPT=$(ls -t work_dirs/mask-rcnn_r50_fpn_ctxcp_concrete/best_coco_segm_mAP_epoch_*.pth | head -n1)
echo "Evaluating: $CKPT"
python tools/test.py "$CFG" "$CKPT"