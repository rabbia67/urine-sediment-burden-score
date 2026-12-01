"""
Segmentation Metrics Utilities
===============================
Dice, IoU, and per-class segmentation metrics.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Dice score for binary masks.

    Parameters
    ----------
    pred : np.ndarray, binary
    target : np.ndarray, binary
    smooth : float

    Returns
    -------
    float : Dice coefficient
    """
    intersection = (pred * target).sum()
    return (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute IoU (Jaccard) score for binary masks."""
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def precision_score_seg(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute pixel-wise precision for binary masks."""
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return (tp + smooth) / (tp + fp + smooth)


def recall_score_seg(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute pixel-wise recall for binary masks."""
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + smooth) / (tp + fn + smooth)


def per_class_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray,
                      num_classes: int = 8) -> Dict[int, Dict[str, float]]:
    """
    Compute per-class Dice, IoU, Precision, Recall on full-resolution masks.

    Parameters
    ----------
    pred_mask : np.ndarray (H, W), values 0..num_classes-1
    gt_mask : np.ndarray (H, W), values 0..num_classes-1
    num_classes : int

    Returns
    -------
    dict : {class_id: {'dice': float, 'iou': float, 'precision': float, 'recall': float}}
    """
    results = {}
    for cls_id in range(num_classes):
        pred_binary = (pred_mask == cls_id).astype(np.float32)
        gt_binary = (gt_mask == cls_id).astype(np.float32)

        # Skip if class not present in either
        if pred_binary.sum() == 0 and gt_binary.sum() == 0:
            results[cls_id] = {'dice': 1.0, 'iou': 1.0, 'precision': 1.0, 'recall': 1.0}
        else:
            results[cls_id] = {
                'dice': dice_score(pred_binary, gt_binary),
                'iou': iou_score(pred_binary, gt_binary),
                'precision': precision_score_seg(pred_binary, gt_binary),
                'recall': recall_score_seg(pred_binary, gt_binary),
            }

    return results


def mean_dice(pred_mask: np.ndarray, gt_mask: np.ndarray,
              num_classes: int = 8, exclude_background: bool = True) -> float:
    """
    Compute mean Dice across classes (optionally excluding background).

    Parameters
    ----------
    pred_mask, gt_mask : np.ndarray (H, W)
    num_classes : int
    exclude_background : bool

    Returns
    -------
    float : mean Dice
    """
    metrics = per_class_metrics(pred_mask, gt_mask, num_classes)
    start_cls = 1 if exclude_background else 0
    dices = [metrics[c]['dice'] for c in range(start_cls, num_classes)]
    return float(np.mean(dices))


def binary_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    Compute binary (foreground vs background) Dice score.
    """
    pred_fg = (pred_mask > 0).astype(np.float32)
    gt_fg = (gt_mask > 0).astype(np.float32)
    return dice_score(pred_fg, gt_fg)


def pixel_accuracy(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute overall pixel accuracy."""
    return float((pred_mask == gt_mask).sum() / pred_mask.size)


def confusion_matrix_seg(pred_mask: np.ndarray, gt_mask: np.ndarray,
                         num_classes: int = 8) -> np.ndarray:
    """
    Compute pixel-level confusion matrix.

    Returns
    -------
    np.ndarray of shape (num_classes, num_classes)
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for cls_true in range(num_classes):
        for cls_pred in range(num_classes):
            cm[cls_true, cls_pred] = ((gt_mask == cls_true) & (pred_mask == cls_pred)).sum()
    return cm


def aggregate_metrics(per_image_metrics: List[Dict[int, Dict[str, float]]],
                      num_classes: int = 8) -> Dict:
    """
    Aggregate per-image, per-class metrics into summary statistics.

    Parameters
    ----------
    per_image_metrics : list of per_class_metrics() outputs
    num_classes : int

    Returns
    -------
    dict : {class_id: {metric: {'mean': float, 'std': float}}}
    """
    from collections import defaultdict

    class_metrics = defaultdict(lambda: defaultdict(list))

    for image_metrics in per_image_metrics:
        for cls_id, metrics in image_metrics.items():
            for metric_name, value in metrics.items():
                class_metrics[cls_id][metric_name].append(value)

    summary = {}
    for cls_id in range(num_classes):
        summary[cls_id] = {}
        for metric_name in ['dice', 'iou', 'precision', 'recall']:
            values = class_metrics[cls_id][metric_name]
            if values:
                summary[cls_id][metric_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                }
            else:
                summary[cls_id][metric_name] = {
                    'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0
                }

    return summary


# ---------------------------------------------------------------------------
# Pooling, absent classes, and paired differences
# ---------------------------------------------------------------------------

def pooled_class_dice_all(predictions: List[np.ndarray],
                          targets: List[np.ndarray],
                          num_classes: int = 8,
                          class_names: Optional[Dict[int, str]] = None) -> Dict:
    """Pooled per-class Dice over EVERY image in the list.

    Pooling pixels across images raises the question of whether a predicted
    region in an image that does not contain the class is counted. It is:
    ``pred_pixels`` accumulates over all images, so predicted pixels in an
    image whose reference lacks the class enter the denominator and lower the
    Dice. Restricting the pool to the images that contain the class would
    discard exactly those false positives and so report an optimistic figure.
    This function makes the difference explicit: it returns both protocols and
    itemises the false-positive pixels that the absent images contribute.

    Parameters
    ----------
    predictions, targets : list of (H, W) label maps
    num_classes : int
    class_names : optional {class_id: name}

    Returns
    -------
    dict keyed by class name with the pooled Dice and its audit terms.
    """
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length")

    out = {}
    for cls_id in range(num_classes):
        intersection = 0
        pred_sum = 0
        gt_sum = 0
        n_present = 0
        n_absent = 0
        fp_pixels_absent_images = 0
        n_absent_with_fp = 0

        for pred, gt in zip(predictions, targets):
            pred_c = pred == cls_id
            gt_c = gt == cls_id
            intersection += int((pred_c & gt_c).sum())
            pred_sum += int(pred_c.sum())
            gt_sum += int(gt_c.sum())
            if gt_c.any():
                n_present += 1
            else:
                n_absent += 1
                n_fp = int(pred_c.sum())
                fp_pixels_absent_images += n_fp
                if n_fp:
                    n_absent_with_fp += 1

        denom = pred_sum + gt_sum
        dice = (2.0 * intersection) / denom if denom else float("nan")

        # The same quantity restricted to the images that contain the class,
        # reported only so that the two protocols can be compared in print.
        inter_p = 0
        pred_p = 0
        gt_p = 0
        for pred, gt in zip(predictions, targets):
            gt_c = gt == cls_id
            if not gt_c.any():
                continue
            pred_c = pred == cls_id
            inter_p += int((pred_c & gt_c).sum())
            pred_p += int(pred_c.sum())
            gt_p += int(gt_c.sum())
        denom_p = pred_p + gt_p
        dice_present_only = (2.0 * inter_p) / denom_p if denom_p else float("nan")

        name = class_names[cls_id] if class_names else str(cls_id)
        out[name] = {
            "dice_all_images": dice,
            "dice_present_images_only": dice_present_only,
            "intersection": intersection,
            "pred_pixels": pred_sum,
            "gt_pixels": gt_sum,
            "images_total": len(predictions),
            "images_present": n_present,
            "images_absent": n_absent,
            "images_absent_with_false_positive": n_absent_with_fp,
            "false_positive_pixels_in_absent_images": fp_pixels_absent_images,
        }
    return out


def foreground_dice_present_only(pred_mask: np.ndarray, gt_mask: np.ndarray,
                                 num_classes: int = 8) -> Tuple[float, int]:
    """Mean Dice over foreground classes present in the prediction or reference.

    Under the usual convention a class absent from both the prediction and the
    reference scores 1, so on a sparse label set, where a field typically
    contains three or four of the seven classes, the per-image mean is lifted
    well above the agreement actually achieved on foreground. This excludes the
    jointly absent classes, leaving a mean over the classes that one of the two
    maps claims. Returns ``(nan, 0)`` when prediction and reference are both
    pure background.
    """
    dices = []
    for cls_id in range(1, num_classes):
        pred_c = (pred_mask == cls_id)
        gt_c = (gt_mask == cls_id)
        if not pred_c.any() and not gt_c.any():
            continue
        dices.append(dice_score(pred_c.astype(np.float32), gt_c.astype(np.float32)))
    if not dices:
        return float("nan"), 0
    return float(np.mean(dices)), len(dices)


def paired_bootstrap_ci(a, b, n_boot: int = 10000, alpha: float = 0.05,
                        seed: int = 0) -> Dict[str, float]:
    """Bootstrap confidence interval for the paired difference ``a - b``.

    Comparing each model's standard deviation across images with the gap
    between the two means describes how much images differ from one another,
    not how reliably one model beats the other on the same image. The paired
    difference is the quantity of interest, and this returns its bootstrap
    confidence interval.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired inputs must have the same shape")
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        boot[i] = diff[rng.integers(0, n, n)].mean()
    return {
        "mean_difference": float(diff.mean()),
        "sd_of_difference": float(diff.std(ddof=1)),
        "ci_lower": float(np.percentile(boot, 100 * alpha / 2)),
        "ci_upper": float(np.percentile(boot, 100 * (1 - alpha / 2))),
        "n_pairs": int(n),
        "n_boot": int(n_boot),
    }
