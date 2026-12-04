# A5_seesaw_normed.py
_base_ = ['./A4_bce_dice.py']

num_classes = 4

model = dict(
    roi_head=dict(
        bbox_head=dict(
            cls_predictor_cfg=dict(type='NormedLinear', tempearture=20),
            loss_cls=dict(
                _delete_=True,
                type='SeesawLoss',
                p=0.8, q=2.0,
                num_classes=num_classes,
                loss_weight=1.0))))