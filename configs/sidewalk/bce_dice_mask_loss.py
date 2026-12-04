# bce_dice_mask_loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS


@MODELS.register_module()
class BCEDiceMaskLoss(nn.Module):
    """BCE + soft Dice for Mask R-CNN's FCN mask head (non class-agnostic)."""

    def __init__(self,
                 bce_weight: float = 1.0,
                 dice_weight: float = 1.0,
                 loss_weight: float = 1.0,
                 eps: float = 1e-3):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, pred, target, label, reduction_override=None, **kwargs):
        # pred: [N, C, H, W] logits; target: [N, H, W] {0,1}; label: [N]
        num = pred.size(0)
        if num == 0:
            return pred.sum() * 0.0

        inds = torch.arange(num, device=pred.device)
        pred_slice = pred[inds, label].squeeze(1)      # [N, H, W]
        target = target.float()

        bce = F.binary_cross_entropy_with_logits(
            pred_slice, target, reduction='mean')

        prob = pred_slice.sigmoid().flatten(1)          # [N, H*W]
        tgt = target.flatten(1)
        inter = (prob * tgt).sum(1)
        union = prob.sum(1) + tgt.sum(1)
        dice = 1.0 - (2.0 * inter + self.eps) / (union + self.eps)
        dice = dice.mean()

        return self.loss_weight * (self.bce_weight * bce
                                   + self.dice_weight * dice)