# Overlay manifest

This project is an **overlay** on a source install of MMDetection v3.3.0.
After `git checkout v3.3.0 && pip install -v -e .`, copy the following:

| This repo | Destination in mmdetection/ |
| --- | --- |
| `configs/sidewalk/*` | `configs/sidewalk/` |
| `tools/best_aggregate.py` | `tools/best_aggregate.py` |
| `tools/compare_baseline.py` | `tools/compare_baseline.py` |
| `tools/compute_class_weights.py` | `tools/compute_class_weights.py` |

Set `configs/sidewalk` on `PYTHONPATH` when using the configs. The custom loss
is registered through each applicable config's `custom_imports`; do not copy it
into the MMDetection source tree or apply
`mmdet_patch/models/losses/__init__.py.patch` when using this setup.

The copy-paste transform (`context_aware_copypaste.py`) does NOT need to be
moved — it is pulled in at runtime by the `custom_imports` block in each config,
provided `configs/sidewalk` is on `PYTHONPATH`.
