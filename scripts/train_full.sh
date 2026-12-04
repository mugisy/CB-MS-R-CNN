#!/usr/bin/env bash
set -euo pipefail
python tools/train.py configs/sidewalk/mask-rcnn_r50_fpn_ctxcp_concrete.py --amp "$@"