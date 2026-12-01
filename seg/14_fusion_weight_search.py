"""
14_fusion_weight_search.py
==========================
Compare combination rules against the unweighted average of softmax maps.

The reported fusion is the pixel-wise mean of the two softmax maps with equal
weight, which has no parameters to fit and therefore cannot be tuned to the
test set. That is an argument for reporting it, not evidence that nothing else
would do better, and a fusion that is beaten by a one-parameter weighting
should be reported as such. This script fits the alternatives properly and
measures them.

Every rule below is selected on the 852 validation images only and then applied
once to the 268 test images, so the comparison does not launder test-set
selection as a modelling gain.

  equal            0.5 p_unet + 0.5 p_segformer, the reported fusion
  weighted         w p_unet + (1 - w) p_segformer, w on a grid, chosen on
                   validation pooled binary Dice
  per_class_weight a separate w for each of the eight channels, each chosen on
                   that channel's validation pooled Dice. The two networks win
                   on different classes, so a per-channel weight is the natural
                   extension of a single scalar.
  class_switch     each channel taken whole from the validation winner, the
                   limiting case of per_class_weight at w in {0, 1}
  logit_mean       mean of the logits rather than of the softmax maps, which is
                   a normalised geometric rather than arithmetic mean of
                   probabilities and so penalises disagreement more sharply
  max_prob         the per-pixel maximum over the two models, renormalised,
                   which lets the more confident model decide
  temperature      equal average of softmax maps computed at a shared
                   temperature T, T chosen on validation, which tests whether
                   the gain is limited by the calibration of the two maps
                   rather than by their weighting

Outputs
-------
outputs/seg_results/fusion_weight_search.json

Usage
-----
    python seg/14_fusion_weight_search.py
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seg_data_utils import (
    CLASS_NAMES, DATA_ROOT, NUM_CLASSES, PATCH_SIZE,
    get_inference_patches, get_val_augmentation, load_split, stitch_patches,
)
from utils.seg_metrics import (
    binary_dice, mean_dice, paired_bootstrap_ci, pooled_class_dice_all,
)

RESULTS_DIR = PROJECT_ROOT / "outputs" / "seg_results"


def _load_module(filename: str, name: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def predict_logits(model, image, transform, device) -> np.ndarray:
    """Stitched logits, (C, H, W), on the original image extent."""
    patches, grid_shape = get_inference_patches(image, PATCH_SIZE)
    batch = torch.stack([transform(image=p)["image"] for p in patches]).to(device)
    logits = model(batch).cpu().numpy().astype(np.float32)
    height, width = image.shape[:2]
    channels = []
    for cls_id in range(NUM_CLASSES):
        stitched = stitch_patches(
            [logits[i, cls_id] for i in range(len(patches))], grid_shape, PATCH_SIZE)
        channels.append(stitched[:height, :width])
    return np.stack(channels, axis=0)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=0, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=0, keepdims=True)


def pooled_binary(predictions, targets) -> float:
    inter = pred_sum = gt_sum = 0
    for pred, gt in zip(predictions, targets):
        p, g = pred > 0, gt > 0
        inter += int((p & g).sum())
        pred_sum += int(p.sum())
        gt_sum += int(g.sum())
    return 2.0 * inter / (pred_sum + gt_sum)


# ---------------------------------------------------------------------------
# Rules. Each takes the two logit stacks of one image and returns a label map.
# ---------------------------------------------------------------------------

def rule_equal(lu, ls, **_):
    return (0.5 * softmax(lu) + 0.5 * softmax(ls)).argmax(axis=0).astype(np.uint8)


def rule_weighted(lu, ls, w=0.5, **_):
    return (w * softmax(lu) + (1 - w) * softmax(ls)).argmax(axis=0).astype(np.uint8)


def rule_per_class_weight(lu, ls, weights=None, **_):
    pu, ps = softmax(lu), softmax(ls)
    w = np.asarray(weights, dtype=np.float32)[:, None, None]
    mixed = w * pu + (1 - w) * ps
    mixed /= np.clip(mixed.sum(axis=0, keepdims=True), 1e-8, None)
    return mixed.argmax(axis=0).astype(np.uint8)


def rule_class_switch(lu, ls, owner=None, **_):
    pu, ps = softmax(lu), softmax(ls)
    mixed = np.empty_like(pu)
    mixed[0] = 0.5 * (pu[0] + ps[0])
    for cls_id in range(1, NUM_CLASSES):
        mixed[cls_id] = pu[cls_id] if owner[cls_id] == "unet" else ps[cls_id]
    mixed /= np.clip(mixed.sum(axis=0, keepdims=True), 1e-8, None)
    return mixed.argmax(axis=0).astype(np.uint8)


def rule_logit_mean(lu, ls, **_):
    return softmax(0.5 * (lu + ls)).argmax(axis=0).astype(np.uint8)


def rule_max_prob(lu, ls, **_):
    return np.maximum(softmax(lu), softmax(ls)).argmax(axis=0).astype(np.uint8)


def rule_temperature(lu, ls, temperature=1.0, **_):
    return (0.5 * softmax(lu, temperature)
            + 0.5 * softmax(ls, temperature)).argmax(axis=0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight-grid", type=float, nargs="+",
                        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--temperature-grid", type=float, nargs="+",
                        default=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    args = parser.parse_args()

    print("=" * 66)
    print("FUSION RULE SELECTION ON VALIDATION, APPLIED ONCE TO TEST")
    print("=" * 66)

    seg_eval = _load_module("04_seg_evaluation.py", "seg_eval")
    device = seg_eval.DEVICE
    transform = get_val_augmentation()

    unet = seg_eval.load_model("unet")
    segformer = seg_eval.load_model("segformer")

    print("\nValidation logits")
    val_images, val_masks, _ = load_split(str(DATA_ROOT), "val")
    val_logits = []
    for i, image in enumerate(val_images):
        val_logits.append((predict_logits(unet, image, transform, device),
                           predict_logits(segformer, image, transform, device)))
        if (i + 1) % 80 == 0:
            print(f"  {i + 1}/{len(val_images)}")
    del val_images

    print("\nSelecting on validation")
    selection = {}

    best_w, best_score = None, -1.0
    for w in args.weight_grid:
        preds = [rule_weighted(lu, ls, w=w) for lu, ls in val_logits]
        value = pooled_binary(preds, val_masks)
        print(f"  w = {w:.2f}: validation pooled binary Dice {value:.4f}")
        if value > best_score:
            best_w, best_score = w, value
    selection["weighted"] = {"w": best_w, "validation_pooled_binary_dice": best_score}

    per_class_w = np.full(NUM_CLASSES, 0.5, dtype=np.float32)
    per_class_detail = {}
    for cls_id in range(NUM_CLASSES):
        best_cw, best_cscore = 0.5, -1.0
        for w in args.weight_grid:
            trial = per_class_w.copy()
            trial[cls_id] = w
            preds = [rule_per_class_weight(lu, ls, weights=trial) for lu, ls in val_logits]
            value = pooled_class_dice_all(
                preds, val_masks, NUM_CLASSES, CLASS_NAMES
            )[CLASS_NAMES[cls_id]]["dice_all_images"]
            if value > best_cscore:
                best_cw, best_cscore = w, value
        per_class_w[cls_id] = best_cw
        per_class_detail[CLASS_NAMES[cls_id]] = {
            "w_unet": float(best_cw), "validation_pooled_dice": float(best_cscore)}
        print(f"  {CLASS_NAMES[cls_id]:20s} w_unet = {best_cw:.2f} "
              f"(validation pooled Dice {best_cscore:.4f})")
    selection["per_class_weight"] = {"weights": per_class_w.tolist(),
                                     "detail": per_class_detail}

    unet_val = [softmax(lu).argmax(axis=0).astype(np.uint8) for lu, _ in val_logits]
    sf_val = [softmax(ls).argmax(axis=0).astype(np.uint8) for _, ls in val_logits]
    unet_pooled = pooled_class_dice_all(unet_val, val_masks, NUM_CLASSES, CLASS_NAMES)
    sf_pooled = pooled_class_dice_all(sf_val, val_masks, NUM_CLASSES, CLASS_NAMES)
    owner = {}
    for cls_id in range(NUM_CLASSES):
        name = CLASS_NAMES[cls_id]
        owner[cls_id] = ("unet"
                         if unet_pooled[name]["dice_all_images"] >= sf_pooled[name]["dice_all_images"]
                         else "segformer")
    selection["class_switch"] = {"owner": {CLASS_NAMES[k]: v for k, v in owner.items()}}

    best_t, best_tscore = None, -1.0
    for temperature in args.temperature_grid:
        preds = [rule_temperature(lu, ls, temperature=temperature) for lu, ls in val_logits]
        value = pooled_binary(preds, val_masks)
        print(f"  T = {temperature:.2f}: validation pooled binary Dice {value:.4f}")
        if value > best_tscore:
            best_t, best_tscore = temperature, value
    selection["temperature"] = {"T": best_t, "validation_pooled_binary_dice": best_tscore}

    del val_logits, val_masks

    print("\nTest logits")
    test_images, test_masks, test_files = load_split(str(DATA_ROOT), "test")
    test_logits = []
    for i, image in enumerate(test_images):
        test_logits.append((predict_logits(unet, image, transform, device),
                            predict_logits(segformer, image, transform, device)))
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(test_images)}")
    del test_images

    rules = {
        "unet_alone": lambda lu, ls: softmax(lu).argmax(axis=0).astype(np.uint8),
        "segformer_alone": lambda lu, ls: softmax(ls).argmax(axis=0).astype(np.uint8),
        "equal": lambda lu, ls: rule_equal(lu, ls),
        "weighted": lambda lu, ls: rule_weighted(lu, ls, w=selection["weighted"]["w"]),
        "per_class_weight": lambda lu, ls: rule_per_class_weight(
            lu, ls, weights=per_class_w),
        "class_switch": lambda lu, ls: rule_class_switch(lu, ls, owner=owner),
        "logit_mean": lambda lu, ls: rule_logit_mean(lu, ls),
        "max_prob": lambda lu, ls: rule_max_prob(lu, ls),
        "temperature": lambda lu, ls: rule_temperature(
            lu, ls, temperature=selection["temperature"]["T"]),
    }

    print("\nTest scores")
    per_rule = {}
    per_image_binary = {}
    for name, rule in rules.items():
        preds = [rule(lu, ls) for lu, ls in test_logits]
        binary_scores = [binary_dice(p, g) for p, g in zip(preds, test_masks)]
        mean_scores = [mean_dice(p, g, NUM_CLASSES) for p, g in zip(preds, test_masks)]
        per_image_binary[name] = binary_scores
        per_rule[name] = {
            "binary_dice": float(np.mean(binary_scores)),
            "binary_dice_sd": float(np.std(binary_scores, ddof=1)),
            "mean_dice": float(np.mean(mean_scores)),
            "pooled_binary_dice": pooled_binary(preds, test_masks),
            "pooled_per_class_dice": {
                k: v["dice_all_images"] for k, v in
                pooled_class_dice_all(preds, test_masks, NUM_CLASSES, CLASS_NAMES).items()
            },
        }
        print(f"  {name:18s} binary {per_rule[name]['binary_dice']:.4f}, "
              f"pooled binary {per_rule[name]['pooled_binary_dice']:.4f}")

    print("\nPaired against the reported equal average")
    paired = {}
    base = np.array(per_image_binary["equal"])
    for name, scores in per_image_binary.items():
        if name == "equal":
            continue
        x = np.array(scores)
        ci = paired_bootstrap_ci(x, base)
        stat, p = scipy_stats.wilcoxon(x, base)
        ci["wilcoxon_statistic"] = float(stat)
        ci["wilcoxon_p"] = float(p)
        paired[f"{name}_minus_equal"] = ci
        print(f"  {name:18s} {ci['mean_difference']:+.4f} "
              f"[{ci['ci_lower']:+.4f}, {ci['ci_upper']:+.4f}], p = {ci['wilcoxon_p']:.3g}")

    payload = {
        "description": (
            "Seven combination rules besides the two single models. Every "
            "hyperparameter is selected on the 852 validation images and applied "
            "once to the 268 test images."
        ),
        "selection_on_validation": selection,
        "test_scores": per_rule,
        "paired_against_equal_average": paired,
        "filenames": [Path(f).name for f in test_files],
    }

    out = RESULTS_DIR / "fusion_weight_search.json"
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
