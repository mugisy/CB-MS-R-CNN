# A4_bce_dice.py
_base_ = ['./A3_context_aware.py']

custom_imports = dict(
    imports=['context_aware_copypaste', 'bce_dice_mask_loss'],
    allow_failed_imports=False)

model = dict(
    roi_head=dict(
        mask_head=dict(
            loss_mask=dict(
                _delete_=True,
                type='BCEDiceMaskLoss',
                bce_weight=1.0, dice_weight=1.0, loss_weight=1.0))))