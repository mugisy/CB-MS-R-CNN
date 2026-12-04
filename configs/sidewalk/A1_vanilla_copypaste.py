# A1_vanilla_copypaste.py
_base_ = ['./mask-rcnn_r50_fpn_baseline_concrete.py']

custom_imports = dict(
    imports=['context_aware_copypaste'], allow_failed_imports=False)

image_size = (1024, 1024)
backend_args = None

# Inner pipeline: load + LSJ (baseline geometry, minus PackDetInputs).
load_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='RandomResize', scale=image_size,
         ratio_range=(0.1, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_type='absolute_range',
         crop_size=image_size, recompute_bbox=True, allow_negative_crop=True),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=image_size, pad_val=dict(img=(114, 114, 114))),
]

# Outer pipeline: VANILLA copy-paste (uniform selection, hard composite).
train_pipeline = [
    dict(type='ContextAwareCopyPaste',
         max_num_pasted=50, class_weights=None, feather_ksize=0),
    dict(type='PackDetInputs'),
]

train_dataloader = dict(
    dataset=dict(
        _delete_=True,
        type='MultiImageMixDataset',
        dataset=dict(                 # NO ClassBalancedDataset in A1
            type='CocoDataset',
            metainfo=dict(classes=('crack', 'defective_curb',
                                   'spalling', 'weed')),
            data_root='data/sidewalk_concrete/',
            ann_file='annotations/instances_train.json',
            data_prefix=dict(img='train/'),
            filter_cfg=dict(filter_empty_gt=True, min_size=32),
            pipeline=load_pipeline,
            backend_args=backend_args),
        pipeline=train_pipeline))