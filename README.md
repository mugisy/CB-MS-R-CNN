# CB-MS R-CNN: Context-Balanced Mask-Scoring R-CNN for Sidewalk Defect Segmentation

**Web inference:** [Setup and usage](docs/WEB_APP.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![MMDetection](https://img.shields.io/badge/MMDetection-3.3.0-blue.svg)](https://github.com/open-mmlab/mmdetection)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0%2Bcu118-ee4c2c.svg)](https://pytorch.org/)

Official implementation of **CB-MS R-CNN**, an instance-segmentation model for
concrete sidewalk surface defects (cracks, defective curbs, spalling, weed
outgrowth). The method decomposes the Mask R-CNN pipeline into three
functionally separable spaces — **data**, **objective**, and **decision** — and
introduces one targeted intervention in each:

| Space | Intervention | Module / config |
| --- | --- | --- |
| Data | Class-balanced sampling + context-aware copy-paste | `ContextAwareCopyPaste`, `ClassBalancedDataset` |
| Objective | BCE + soft-Dice mask loss + Seesaw classification loss | `BCEDiceMaskLoss`, `SeesawLoss` |
| Decision | Mask-quality-aware ranking + score-decaying suppression | `MaskScoringRCNN`, `soft_nms` |

Every configuration shares the backbone, schedule, splits, and random seeds. The
ablation is a **strictly additive inheritance chain** (A0 → A1 → … → A6), so the
effect of each component is attributable by construction.

## Headline results (concrete test set, 5 seeds)

| Model | segm mAP@[.5:.95] | segm AP@.75 | seed σ |
| --- | :---: | :---: | :---: |
| Baseline (A0) | 0.517 ± 0.021 | — | 0.021 |
| **CB-MS R-CNN** | **0.572 ± 0.014** | **+12.4 %** | 0.014 |

+10.6 % relative mask-mAP; bounding-box metrics essentially unchanged; bootstrap
test-set gain of 4.4 points over baseline (p < 0.001). **+5.3 of the +5.5-point**
**gain originates in the decision space** without altering a single training image
or loss term. Zero-shot transfer to 1,500 unseen pavement images confirms the
representation generalises.

## Quick start

```bash
# 0. install (see docs/INSTALL.md for the full pinned stack)
conda env create -f environment.yml && conda activate sidewalk

# 1. overlay this repo onto an MMDetection 3.3.0 source tree (see MANIFEST.md)
# 2. make the custom modules importable
source scripts/setup_pythonpath.sh        # Windows: scripts\setup_pythonpath.ps1

# 3. train the full model
python tools/train.py configs/sidewalk/mask-rcnn_r50_fpn_ctxcp_concrete.py --amp

# 4. evaluate the best checkpoint
bash scripts/evaluate_best.sh
```

## Reproducing the paper

- **Seed variance (A0 & A7):** `bash scripts/train_seed_sweep.sh`
- **Full ablation (A1–A6):** `bash scripts/run_ablation.sh`
- **Aggregate seed runs:** `python tools/best_aggregate.py --glob "work_dirs/ctxcp_seed*"`
- **Significance tests:** `python tools/compare_baseline.py --ours work_dirs/ctxcp_seed* --baseline work_dirs/baseline_seed*`

See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the exact command-for-table mapping.

## Web inference

The local web interface supports image uploads, confidence filtering, annotated
results, CSV summaries, and CPU or CUDA inference. See
[`docs/WEB_APP.md`](docs/WEB_APP.md) for setup and checkpoint filenames. After
installing the project dependencies and adding model weights, start it with:

```bash
python webapp/app.py
```

Then open `http://127.0.0.1:7860`.

## Repository layout

See [`MANIFEST.md`](MANIFEST.md) for the files that overlay onto MMDetection.

```text
cb-ms-rcnn/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── .gitattributes
├── requirements.txt
├── environment.yml
├── MANIFEST.md                      # exactly which files overlay onto mmdetection
├── checkpoints/                     # add trained model weights here
├── configs/
│   └── sidewalk/
│       ├── context_aware_copypaste.py
│       ├── bce_dice_mask_loss.py                       # see note in §4
│       ├── mask-rcnn_r50_fpn_baseline_concrete.py      # A0 baseline
│       ├── mask-rcnn_r50_fpn_ctxcp_concrete.py         # full CB-MS R-CNN
│       ├── A1_vanilla_copypaste.py
│       ├── A2_classbalanced.py
│       ├── A3_context_aware.py
│       ├── A4_bce_dice.py
│       ├── A5_seesaw_normed.py
│       └── A6_mask_scoring.py                          # full model
├── mmdet_patch/
│   └── models/
│       └── losses/
│           ├── bce_dice_mask_loss.py                   # canonical copy of the loss
│           └── __init__.py.patch                       # registration patch
├── tools/
│   ├── best_aggregate.py            # aggregate seed runs -> mean±std
│   ├── compare_baseline.py          # paired t-test + Wilcoxon
│   └── compute_class_weights.py     # inverse-frequency paste weights from COCO json
├── scripts/
│   ├── setup_pythonpath.sh
│   ├── setup_pythonpath.ps1
│   ├── train_full.sh
│   ├── train_seed_sweep.sh          # steps 5 & 6
│   ├── run_ablation.sh              # step 9
│   └── evaluate_best.sh
├── webapp/
│   ├── app.py
│   ├── models.json
│   ├── static/
│   ├── templates/
│   └── tests/
├── docs/
│   ├── INSTALL.md
│   ├── DATA.md
│   ├── WEB_APP.md
│   ├── TRAINING.md
│   ├── REPRODUCE.md
│   └── FAQ_WINDOWS.md
└── data/
    └── sidewalk_concrete/
        └── README.md               # layout + download instructions (data not tracked)
```

The copy-paste transform is loaded through each config's `custom_imports`
block, so it does not need to be copied into MMDetection when `configs/sidewalk`
is on `PYTHONPATH`.

## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

MIT — see [`LICENSE`](LICENSE). The dataset is distributed separately under its
own terms; see [`data/sidewalk_concrete/README.md`](data/sidewalk_concrete/README.md).
