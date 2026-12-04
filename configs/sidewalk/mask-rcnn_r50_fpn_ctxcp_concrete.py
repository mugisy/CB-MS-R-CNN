# mask-rcnn_r50_fpn_ctxcp_concrete.py
_base_ = [
    'mmdet::_base_/models/mask-rcnn_r50_fpn.py',
    'mmdet::_base_/default_runtime.py',
]

# Register the two custom modules (must be importable; see training notes).
custom_imports = dict(
    imports=['context_aware_copypaste', 'bce_dice_mask_loss'],
    allow_failed_imports=False)

# ------------------------- classes / weights -------------------------
# Concrete defects (edit for brick: defective_brick, defective_curb,
# unevenness, weed).
classes = ('crack', 'defective_curb', 'spalling', 'weed')
num_classes = 4
metainfo = dict(classes=classes)

# Inverse-frequency paste weights. REPLACE with values from your own
# training annotations (helper snippet in the notes). Example only:
# say counts = crack:620, curb:140, severe:60, weed:410 -> w = 1/count,
# then normalise so the mean is ~1.
class_weights = [0.71, 1.24, 1.11, 0.94]

# ------------------------------- model -------------------------------
model = dict(
    type='MaskScoringRCNN',
    backbone=dict(
        frozen_stages=1,                       # freeze stem+stage1 (small data)
        norm_cfg=dict(type='BN', requires_grad=True)),  # trainable BN
    roi_head=dict(
        type='MaskScoringRoIHead',
        bbox_head=dict(
            num_classes=num_classes,
            # Seesaw loss for the long tail.
            cls_predictor_cfg=dict(type='NormedLinear', tempearture=20),
            loss_cls=dict(
                type='SeesawLoss',
                p=0.8, q=2.0,
                num_classes=num_classes,
                loss_weight=1.0)),
        mask_head=dict(
            num_classes=num_classes,
            # BCE + Dice instead of plain BCE.
            loss_mask=dict(
                _delete_=True,
                type='BCEDiceMaskLoss',
                bce_weight=1.0, dice_weight=1.0, loss_weight=1.0)),
        # Mask Scoring head: re-scores masks by predicted mask-GT IoU.
        mask_iou_head=dict(
            type='MaskIoUHead',
            num_convs=4, num_fcs=2,
            roi_feat_size=14, in_channels=256,
            conv_out_channels=256, fc_out_channels=1024,
            num_classes=num_classes)),
    # Add mask_thr_binary to the TRAINING rcnn cfg (merges onto inherited base).
    train_cfg=dict(
        rcnn=dict(
            mask_thr_binary=0.5)),
    # Soft-NMS at test time for overlapping/occluded defects.
    test_cfg=dict(
        rcnn=dict(
            score_thr=0.05,
            nms=dict(type='soft_nms', iou_threshold=0.5),
            max_per_img=100,
            mask_thr_binary=0.5)))


# ------------------------------- data --------------------------------
dataset_type = 'CocoDataset'
data_root = 'data/sidewalk_concrete/'   # <- edit
backend_args = None
image_size = (1024, 1024)               # SSJ default; drop to (800, 800) if OOM

# Pipeline run INSIDE the base dataset (loads + SSJ large-scale jittering).
load_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='RandomResize', scale=image_size,
         ratio_range=(0.1, 2.0), keep_ratio=True),     # large-scale jittering
    dict(type='RandomCrop', crop_type='absolute_range',
         crop_size=image_size, recompute_bbox=True, allow_negative_crop=True),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=image_size, pad_val=dict(img=(114, 114, 114))),
]

# Pipeline run on the OUTER MultiImageMixDataset (does the paste).
train_pipeline = [
    dict(type='ContextAwareCopyPaste',
         max_num_pasted=50,
         class_weights=class_weights,
         feather_ksize=9, feather_sigma=3.0),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape',
                    'img_shape', 'scale_factor')),
]

train_dataloader = dict(
    batch_size=4,          # L4 23 GB @ 1024: start at 2; raise if memory allows
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='MultiImageMixDataset',
        # Repeat Factor Sampling via ClassBalancedDataset, nested inside.
        dataset=dict(
            type='ClassBalancedDataset',
            oversample_thr=0.1,
            dataset=dict(
                type=dataset_type,
                metainfo=metainfo,
                data_root=data_root,
                ann_file='annotations/instances_train.json',
                data_prefix=dict(img='train/'),
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline=load_pipeline,
                backend_args=backend_args)),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='val/'),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))
# test_dataloader = val_dataloader
test_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_test.json',
        data_prefix=dict(img='test/'),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val.json',
    metric=['bbox', 'segm'],
    classwise=True,                     # keep per-class AP for the comparison
    format_only=False,
    backend_args=backend_args)
# test_evaluator = val_evaluator
test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_test.json',
    metric=['bbox', 'segm'],
    classwise=True,                     # keep per-class AP for the comparison
    format_only=False,
    backend_args=backend_args)

# ---------------------------- schedule -------------------------------
# Matches your paper: 100 epochs, lr 0.0025, SGD momentum 0.9, ckpt every 3.
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=100, val_interval=3)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False,
         begin=0, end=500),
    dict(type='MultiStepLR', by_epoch=True, begin=0, end=100,
         milestones=[84, 93], gamma=0.1),
]

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=3, max_keep_ckpts=5,
                    save_best='coco/segm_mAP', rule='greater'),
    logger=dict(type='LoggerHook', interval=20))

# Reproducibility / seed-variance studies. Override per run with
# --cfg-options randomness.seed=<S>
randomness = dict(seed=0, deterministic=False, diff_rank_seed=False)

# COCO-pretrained Mask R-CNN. Mismatched heads (num_classes, NormedLinear,
# mask_iou_head) are skipped automatically (non-strict load).
load_from = ('https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/'
             'mask_rcnn_r50_fpn_2x_coco/'
             'mask_rcnn_r50_fpn_2x_coco_bbox_mAP-0.392__segm_mAP-0.354_'
             '20200505_003907-3e542a40.pth')

# Single-GPU: scale the default 8-GPU LR base.
auto_scale_lr = dict(enable=False, base_batch_size=16)