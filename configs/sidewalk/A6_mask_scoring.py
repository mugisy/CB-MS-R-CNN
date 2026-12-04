# A6_mask_scoring.py
_base_ = ['./A5_seesaw_normed.py']

num_classes = 4

model = dict(
    type='MaskScoringRCNN',
    roi_head=dict(
        type='MaskScoringRoIHead',
        mask_iou_head=dict(
            type='MaskIoUHead',
            num_convs=4, num_fcs=2,
            roi_feat_size=14, in_channels=256,
            conv_out_channels=256, fc_out_channels=1024,
            num_classes=num_classes)),
    train_cfg=dict(rcnn=dict(mask_thr_binary=0.5)))