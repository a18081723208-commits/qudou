"""Losses using paired-image differences as a soft edit-region proxy, not acne labels."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class RegionAwareLoss(nn.Module):
    """Per-image, independently normalized edit and preservation losses for RGB BCHW."""
    def __init__(self, global_weight=1.0, repair_weight=2.0, preserve_weight=0.5,
                 mask_low=4/255, mask_high=16/255, gradient_weight=0.0):
        super().__init__()
        weights = (global_weight, repair_weight, preserve_weight, gradient_weight)
        if not all(math.isfinite(v) and v >= 0 for v in weights) or sum(weights) <= 0:
            raise ValueError('Loss weights must be finite, nonnegative, and not all zero')
        if not (math.isfinite(mask_low) and math.isfinite(mask_high)
                and 0 <= mask_low < mask_high <= 1):
            raise ValueError('Require 0 <= mask-low < mask-high <= 1')
        self.weights = weights
        self.mask_low, self.mask_high = mask_low, mask_high

    def edit_mask(self, source, target):
        # Targets supervise training only; no reference or mask is needed for inference.
        difference = (source.detach()-target.detach()).abs().mean(dim=1, keepdim=True)
        return ((difference-self.mask_low)/(self.mask_high-self.mask_low)).clamp(0, 1)

    @staticmethod
    def masked_mean(error, mask):
        numerator = (error*mask).sum(dim=(1, 2, 3))
        denominator = error.shape[1]*mask.sum(dim=(1, 2, 3))
        # Empty regions contribute zero rather than NaN. Each image has equal weight.
        return (numerator/denominator.clamp_min(1e-6)).mean()

    @staticmethod
    def texture_mask(mask):
        # A Sobel output depends on its complete 3x3 neighborhood. Exclude every
        # neighborhood touching even a soft edit, so removal of an acne edge is
        # never penalized as damage to unchanged skin. This mask is detached.
        edited = (mask.detach() > 0).to(mask.dtype)
        return 1-F.max_pool2d(edited, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def sobel(image):
        # Normalize by 8, preserving a consistent scale for RGB in [0,1].
        kernels = image.new_tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]])/8
        kernels = kernels[:, None].repeat(image.shape[1], 1, 1, 1)
        return F.conv2d(F.pad(image, (1, 1, 1, 1), mode='replicate'),
                        kernels, groups=image.shape[1])

    def gradient_preservation(self, prediction, source, mask):
        error = (self.sobel(prediction)-self.sobel(source.detach())).abs()
        return self.masked_mean(error, self.texture_mask(mask))

    def region_metrics(self, prediction, source, target):
        """Paired proxy metrics; these are not human-labeled acne measurements."""
        mask = self.edit_mask(source, target)
        return {
            'repair_l1_proxy': self.masked_mean((prediction-target).abs(), mask),
            'input_repair_l1_proxy': self.masked_mean((source-target).abs(), mask),
            'preserve_change_proxy': self.masked_mean((prediction-source).abs(), 1-mask),
            'preserve_gradient_proxy': self.gradient_preservation(prediction, source, mask),
            'edit_fraction': mask.mean(),
            'texture_fraction': self.texture_mask(mask).mean(),
        }

    def forward(self, prediction, source, target):
        if prediction.shape != source.shape or source.shape != target.shape:
            raise ValueError('Prediction, source and target must have identical shapes')
        if source.ndim != 4 or source.shape[1] != 3:
            raise ValueError('Expected RGB BCHW tensors')
        mask = self.edit_mask(source, target)
        global_l1 = (prediction-target).abs().mean()
        repair_l1 = self.masked_mean((prediction-target).abs(), mask)
        preserve_l1 = self.masked_mean((prediction-source).abs(), 1-mask)
        gradient = (self.gradient_preservation(prediction, source, mask)
                    if self.weights[3] else prediction.new_zeros(()))
        total = sum(w*term for w, term in zip(
            self.weights, (global_l1, repair_l1, preserve_l1, gradient)))
        components = {'global_l1': global_l1, 'repair_l1': repair_l1,
                      'preserve_l1': preserve_l1, 'edit_fraction': mask.mean()}
        if self.weights[3]:
            components.update(preserve_gradient=gradient,
                              texture_fraction=self.texture_mask(mask).mean())
        return total, components


def criterion_from_config(config):
    """Keep pre-detail checkpoints' evaluation thresholds and loss defaults."""
    detail = config.get('loss') == 'region-detail'
    return RegionAwareLoss(
        global_weight=config.get('global_weight', 1.0),
        repair_weight=config.get('repair_weight', 2.0),
        preserve_weight=config.get('preserve_weight', 1.0 if detail else 0.5),
        mask_low=config.get('mask_low', 4/255),
        mask_high=config.get('mask_high', 16/255),
        gradient_weight=config.get('gradient_weight', 0.2 if detail else 0.0))
