# Dataset layout

The sidewalk concrete dataset uses COCO instance-segmentation annotations and
is kept outside version control. Place it at `data/sidewalk_concrete/` with
separate image directories and annotation files for each split:

```text
data/sidewalk_concrete/
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json
├── train/
├── val/
└── test/
```

Keep the image paths recorded in each COCO annotation file consistent with the
corresponding split directory. Update the dataset root in the configs if you
store the dataset elsewhere.
