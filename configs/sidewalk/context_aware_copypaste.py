# context_aware_copypaste.py
import cv2
import numpy as np

from mmdet.registry import TRANSFORMS
from mmdet.datasets.transforms import CopyPaste
from mmdet.structures.mask import BitmapMasks


@TRANSFORMS.register_module()
class ContextAwareCopyPaste(CopyPaste):
    """Class-balanced + feathered Simple Copy-Paste.

    Overrides two things only:
      1. `_select_object`: pastes rare classes more often (inverse-frequency
         weighting) instead of uniform random selection.
      2. `_copy_paste`: replaces the hard binary composite with a
         Gaussian-feathered alpha composite so pasted instances blend
         seamlessly. GT masks/bboxes remain the hard masks.

    Args:
        class_weights (list[float]): per-class paste weight, indexed by the
            model's class id. Higher => pasted more often. Length must equal
            num_classes. If None, falls back to uniform (vanilla behaviour).
        feather_ksize (int): Gaussian kernel size for alpha feathering
            (forced odd). 0 disables feathering.
        feather_sigma (float): Gaussian sigma for feathering.
    """

    def __init__(self,
                 class_weights=None,
                 feather_ksize=9,
                 feather_sigma=3.0,
                 *args,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = (None if class_weights is None
                              else np.asarray(class_weights, dtype=np.float64))
        self.feather_ksize = int(feather_ksize)
        self.feather_sigma = float(feather_sigma)

    def _select_object(self, results: dict) -> dict:
        bboxes = results['gt_bboxes']
        labels = results['gt_bboxes_labels']
        masks = results['gt_masks']
        ignore_flags = results['gt_ignore_flags']

        n = len(bboxes)
        if n == 0:
            return results

        max_num_pasted = min(n + 1, self.max_num_pasted)
        num_pasted = np.random.randint(0, max_num_pasted)

        if num_pasted == 0:
            selected_inds = np.array([], dtype=np.int64)
        else:
            probs = None
            if self.class_weights is not None:
                w = np.array([self.class_weights[int(l)] for l in labels],
                             dtype=np.float64)
                s = w.sum()
                probs = (w / s) if s > 0 else None
            selected_inds = np.random.choice(
                n, size=num_pasted, replace=False, p=probs)

        results['gt_bboxes'] = bboxes[selected_inds]
        results['gt_bboxes_labels'] = labels[selected_inds]
        results['gt_masks'] = masks[selected_inds]
        results['gt_ignore_flags'] = ignore_flags[selected_inds]
        return results

    def _copy_paste(self, dst_results: dict, src_results: dict) -> dict:
        dst_img = dst_results['img']
        dst_bboxes = dst_results['gt_bboxes']
        dst_labels = dst_results['gt_bboxes_labels']
        dst_masks = dst_results['gt_masks']
        dst_ignore_flags = dst_results['gt_ignore_flags']

        src_img = src_results['img']
        src_bboxes = src_results['gt_bboxes']
        src_labels = src_results['gt_bboxes_labels']
        src_masks = src_results['gt_masks']
        src_ignore_flags = src_results['gt_ignore_flags']

        if len(src_bboxes) == 0:
            return dst_results

        # Hard composite mask used for GT bookkeeping (unchanged).
        composed_mask = np.where(np.any(src_masks.masks, axis=0), 1, 0)

        updated_dst_masks = self._get_updated_masks(dst_masks, composed_mask)
        updated_dst_bboxes = updated_dst_masks.get_bboxes(type(dst_bboxes))
        assert len(updated_dst_bboxes) == len(updated_dst_masks)

        # Filter totally occluded destination objects (unchanged).
        l1_distance = (updated_dst_bboxes.tensor - dst_bboxes.tensor).abs()
        bboxes_inds = (l1_distance <= self.bbox_occluded_thr).all(dim=-1).numpy()
        masks_inds = updated_dst_masks.masks.sum(
            axis=(1, 2)) > self.mask_occluded_thr
        valid_inds = bboxes_inds | masks_inds

        # ---- Feathered alpha composite (the only visual change) ----
        alpha = composed_mask.astype(np.float32)
        if self.feather_ksize > 0:
            k = self.feather_ksize | 1  # force odd
            alpha = cv2.GaussianBlur(alpha, (k, k), self.feather_sigma)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        img = dst_img * (1 - alpha) + src_img * alpha
        img = img.astype(dst_img.dtype)
        # ------------------------------------------------------------

        bboxes = src_bboxes.cat([updated_dst_bboxes[valid_inds], src_bboxes])
        labels = np.concatenate([dst_labels[valid_inds], src_labels])
        masks = np.concatenate(
            [updated_dst_masks.masks[valid_inds], src_masks.masks])

        dst_results['img'] = img
        dst_results['gt_bboxes'] = bboxes
        dst_results['gt_bboxes_labels'] = labels
        dst_results['gt_masks'] = BitmapMasks(masks, masks.shape[1],
                                              masks.shape[2])
        dst_results['gt_ignore_flags'] = np.concatenate(
            [dst_ignore_flags[valid_inds], src_ignore_flags])
        return dst_results