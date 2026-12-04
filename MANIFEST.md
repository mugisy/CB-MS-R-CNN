# Overlay manifest

This project is an **overlay** on a source install of MMDetection v3.3.0.
After `git checkout v3.3.0 && pip install -v -e .`, copy the following:

| This repo | Destination in mmdetection/ |
| --- | --- |
| `configs/sidewalk/*` | `configs/sidewalk/` |
| `mmdet_patch/models/losses/bce_dice_mask_loss.py` | `mmdet/models/losses/bce_dice_mask_loss.py` |
| `tools/best_aggregate.py` | `tools/best_aggregate.py` |
| `tools/compare_baseline.py` | `tools/compare_baseline.py` |
| `tools/compute_class_weights.py` | `tools/compute_class_weights.py` |

Then apply the one-line registration described in
`mmdet_patch/models/losses/__init__.py.patch`.

The copy-paste transform (`context_aware_copypaste.py`) does NOT need to be
moved — it is pulled in at runtime by the `custom_imports` block in each config,
provided `configs/sidewalk` is on `PYTHONPATH`.
