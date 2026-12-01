"""
Loss functions for segmentation
===============================
CompoundLoss is the training objective: half a class-weighted soft Dice
and half a focal term. DiceLoss and FocalLoss are its two parts, and
FocalLoss carries both definitions of the modulating probability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import numpy as np


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class segmentation.

    Computes per-class Dice loss and returns weighted average.
    """

    def __init__(self, num_classes: int = 8, smooth: float = 1e-6,
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, C, H, W) float
        targets : (B, H, W) long
        """
        probs = F.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)  # Sum over batch, height, width
        intersection = (probs * targets_onehot).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_onehot.sum(dim=dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        if self.class_weights is not None:
            weights = self.class_weights.to(dice.device)
            dice_loss = 1.0 - (dice * weights).sum() / weights.sum()
        else:
            dice_loss = 1.0 - dice.mean()

        return dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class segmentation.

    FL = -alpha_y * (1 - p_t)^gamma * log(p_y)

    Two definitions of the modulating probability p_t are available, selected
    by ``mode``. The first reproduces the loss used for the reported
    checkpoints; the second is the formulation of Lin et al.

    ``mode='weighted_ce'`` (the definition used for the reported checkpoints)
        p_t = exp(-alpha_y * (-log p_y)) = p_y ** alpha_y

        The class weight enters the cross-entropy first and the modulating
        factor is then computed from that weighted term, so the exponent of the
        true-class probability is the class weight. For a class with
        alpha_y < 1 this raises p_t and weakens the modulation; for the
        epithelial-nucleus class, whose weight is 2.566, it lowers p_t and
        strengthens it. This is the common PyTorch idiom
        ``pt = torch.exp(-F.cross_entropy(..., weight=alpha))`` and it departs
        from Lin et al., where the modulation depends on the unweighted
        true-class probability.

    ``mode='standard'`` (the conventional formulation of Lin et al.)
        p_t = p_y, taken from the softmax directly, with alpha_y applied as a
        multiplicative factor outside the modulating term:

            FL = -alpha_y * (1 - p_y)^gamma * log(p_y)

    Both are provided so that the two can be compared on the same data; see
    ``seg/17_focal_ablation.py``.
    """

    def __init__(self, alpha: Optional[torch.Tensor] = None,
                 gamma: float = 2.0, reduction: str = 'mean',
                 mode: str = 'weighted_ce'):
        super().__init__()
        if mode not in ('weighted_ce', 'standard'):
            raise ValueError(f"mode must be 'weighted_ce' or 'standard', got {mode!r}")
        self.alpha = alpha  # per-class weights, shape (C,)
        self.gamma = gamma
        self.reduction = reduction
        self.mode = mode

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, C, H, W) float
        targets : (B, H, W) long
        """
        alpha = self.alpha.to(logits.device) if self.alpha is not None else None

        if self.mode == 'weighted_ce':
            ce_loss = F.cross_entropy(logits, targets, weight=alpha,
                                      reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        else:
            # Unweighted cross-entropy gives the true-class probability, so the
            # modulating factor does not depend on the class weight.
            ce_unweighted = F.cross_entropy(logits, targets, reduction='none')
            pt = torch.exp(-ce_unweighted)
            focal_loss = ((1 - pt) ** self.gamma) * ce_unweighted
            if alpha is not None:
                focal_loss = alpha[targets] * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class CompoundLoss(nn.Module):
    """
    Compound loss: weighted sum of Dice + Focal loss.

    Used for segmentation training (both U-Net and SegFormer).
    """

    def __init__(self, num_classes: int = 8,
                 dice_weight: float = 0.5,
                 focal_weight: float = 0.5,
                 focal_gamma: float = 2.0,
                 class_weights: Optional[np.ndarray] = None,
                 focal_mode: str = 'weighted_ce'):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.focal_mode = focal_mode

        cw_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None

        self.dice_loss = DiceLoss(num_classes=num_classes, class_weights=cw_tensor)
        self.focal_loss = FocalLoss(alpha=cw_tensor, gamma=focal_gamma,
                                    mode=focal_mode)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        d_loss = self.dice_loss(logits, targets)
        f_loss = self.focal_loss(logits, targets)
        return self.dice_weight * d_loss + self.focal_weight * f_loss
