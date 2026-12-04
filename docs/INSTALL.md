# Installation

## 1. Base environment

Follow the official MMDetection install guide:
https://mmdetection.readthedocs.io/en/latest/get_started.html

Tested with: mmdet >= 3.x, mmengine >= 0.10, mmcv >= 2.x, PyTorch >= 2.0.

## 2. Project setup

No upstream files are modified. Custom modules (the loss and the
context-aware copy-paste transform) are picked up via `custom_imports`
at config-load time.

Run training from the repo root so the config dir resolves on the path:

    cd <repo-root>
    PYTHONPATH=configs/sidewalk:$PYTHONPATH \
    python tools/train.py configs/sidewalk/A3_context_aware.py

## 3. Dataset

Place the sidewalk dataset at `data/sidewalk_concrete/` using the COCO-style
layout described in [DATA.md](DATA.md).

## 4. Sanity check

    PYTHONPATH=configs/sidewalk:$PYTHONPATH python -c "from mmdet.registry import MODELS; \
    import bce_dice_mask_loss; print(MODELS.get('BCEDiceMaskLoss'))"
