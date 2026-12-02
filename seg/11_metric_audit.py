"""
11_metric_audit.py
==================
Audit of the evaluation protocol on the saved predictions.

Background covers 96.68% of the pixels in this collection and most foreground
classes appear in only a few dozen of the 268 test images, so a single overlap
value is easy to misread. Four separate properties of the reported metrics are
checked here, all of them on the saved predictions, so no retraining is
involved.

Pooled per-class Dice and the false positives
    Pooling pixels across images raises the question of whether a predicted
    region in an image whose reference lacks that class is counted. It is:
    pooled_class_dice in 04_seg_evaluation.py accumulates intersection,
    pred_pixels and gt_pixels over every image of the split, and its
    images_present field is a count of the images containing the class, not a
    filter. This script makes the behaviour explicit by reporting the pool over
    all images beside the pool restricted to the images containing the class,
    and by itemising the false-positive pixels that the absent images
    contribute.

Per-image mean Dice and the jointly absent classes
    A class absent from both the prediction and the reference scores 1 under
    the usual convention, and on a sparse label set that convention lifts the
    per-image mean well above the agreement actually achieved on foreground.
    The mean over the foreground classes present in either map is reported
    alongside it.

Paired differences
    Comparing each model's standard deviation with the gap between the means
    describes how much images differ from one another, not how reliably one
    model beats the other. Every pairwise difference is therefore reported with
    a bootstrap confidence interval and a Wilcoxon signed-rank test on the
    paired per-image scores.

Validation under test conditions
    Training and validation used patches retained only when at least 0.5% of
    their pixels were foreground, whereas the test score covers every window of
    a full field. With --include-validation the full-image protocol is applied
    to the 852 validation images as well, so the two splits are scored under
    the same conditions.

Outputs
-------
outputs/seg_results/metric_audit.json

Usage
-----
    python seg/11_metric_audit.py --include-validation
"""

import argparse
import importlib.util
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seg_data_utils import CLASS_NAMES, DATA_ROOT, NUM_CLASSES, load_split
from utils.seg_metrics import (
    binary_dice, foreground_dice_present_only, mean_dice,
    paired_bootstrap_ci, pooled_class_dice_all,
)

RESULTS_DIR = PROJECT_ROOT / "outputs" / "seg_results"

MODEL_LABELS = {
    "unet": "U-Net (ResNet-34)",
    "segformer": "SegFormer-B2",
    "fusion": "Probability fusion",
}


def _load_module(filename: str, name: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_or_predict(split: str, models_wanted, images):
    """Cached predictions for a split, predicting whatever is missing."""
    preds = {}
    missing = []
    for key in models_wanted:
        cached = RESULTS_DIR / f"{split}_predictions_{key}.npy"
        if cached.exists():
            arr = np.load(cached)
            preds[key] = [arr[i] for i in range(len(arr))]
            print(f"    loaded {cached.name}: {len(arr)} masks")
        else:
            missing.append(key)

    if not missing:
        return preds

    print(f"    predicting {missing} for {split} from the saved checkpoints")
    seg_eval = _load_module("04_seg_evaluation.py", "seg_eval")
    ensemble = _load_module("04b_ensemble_eval.py", "seg_ensemble")
    from utils.seg_data_utils import get_val_augmentation
    transform = get_val_augmentation()

    need_both = "fusion" in missing
    unet = seg_eval.load_model("unet") if ("unet" in missing or need_both) else None
    segformer = seg_eval.load_model("segformer") if ("segformer" in missing or need_both) else None

    buckets = {key: [] for key in missing}
    for i, image in enumerate(images):
        unet_p = ensemble.predict_probs(unet, image, transform) if unet is not None else None
        sf_p = ensemble.predict_probs(segformer, image, transform) if segformer is not None else None
        if "unet" in missing:
            buckets["unet"].append(unet_p.argmax(axis=0).astype(np.uint8))
        if "segformer" in missing:
            buckets["segformer"].append(sf_p.argmax(axis=0).astype(np.uint8))
        if "fusion" in missing:
            buckets["fusion"].append((0.5 * (unet_p + sf_p)).argmax(axis=0).astype(np.uint8))
        if (i + 1) % 40 == 0:
            print(f"      {i + 1}/{len(images)}")

    for key, masks in buckets.items():
        # Six training/validation frames are not 800 x 600, so a split can hold
        # masks of more than one shape; those cannot be stacked and are not cached.
        if len({m.shape for m in masks}) == 1:
            np.save(RESULTS_DIR / f"{split}_predictions_{key}.npy",
                    np.array(masks, dtype=np.uint8))
        preds[key] = masks
    return preds


def per_image_scores(predictions, targets):
    """Three per-image summaries, differing in how absent classes are handled."""
    mean_scores = []
    binary_scores = []
    present_only = []
    n_classes_scored = []
    for pred, gt in zip(predictions, targets):
        mean_scores.append(mean_dice(pred, gt, NUM_CLASSES))
        binary_scores.append(binary_dice(pred, gt))
        value, n_scored = foreground_dice_present_only(pred, gt, NUM_CLASSES)
        present_only.append(value)
        n_classes_scored.append(n_scored)
    return {
        "mean_dice_absent_counts_as_one": mean_scores,
        "binary_dice": binary_scores,
        "foreground_dice_jointly_absent_excluded": present_only,
        "n_foreground_classes_scored": n_classes_scored,
    }


def pooled_binary(predictions, targets):
    inter = 0
    pred_sum = 0
    gt_sum = 0
    for pred, gt in zip(predictions, targets):
        p = pred > 0
        g = gt > 0
        inter += int((p & g).sum())
        pred_sum += int(p.sum())
        gt_sum += int(g.sum())
    return 2.0 * inter / (pred_sum + gt_sum)


def summarise_split(split: str, models_wanted):
    print(f"\n[{split}] loading reference masks")
    images, masks, filenames = load_split(str(DATA_ROOT), split)
    print(f"    {len(images)} images")
    predictions = load_or_predict(split, models_wanted, images)
    del images

    out = {"n_images": len(masks), "per_model": {}, "paired_differences": {}}

    raw = {}
    for key in models_wanted:
        scores = per_image_scores(predictions[key], masks)
        raw[key] = scores

        finite = np.array([v for v in scores["foreground_dice_jointly_absent_excluded"]
                           if np.isfinite(v)])
        pooled = pooled_class_dice_all(predictions[key], masks, NUM_CLASSES, CLASS_NAMES)

        out["per_model"][key] = {
            "label": MODEL_LABELS.get(key, key),
            "mean_dice_absent_counts_as_one": {
                "mean": float(np.mean(scores["mean_dice_absent_counts_as_one"])),
                "sd": float(np.std(scores["mean_dice_absent_counts_as_one"], ddof=1)),
            },
            "binary_dice": {
                "mean": float(np.mean(scores["binary_dice"])),
                "sd": float(np.std(scores["binary_dice"], ddof=1)),
            },
            "foreground_dice_jointly_absent_excluded": {
                "mean": float(finite.mean()),
                "sd": float(finite.std(ddof=1)),
                "n_images_with_at_least_one_class": int(len(finite)),
                "mean_classes_scored_per_image": float(
                    np.mean(scores["n_foreground_classes_scored"])),
            },
            "pooled_binary_dice_all_images": pooled_binary(predictions[key], masks),
            "pooled_per_class_dice": pooled,
        }

        m = out["per_model"][key]
        print(f"\n  {MODEL_LABELS.get(key, key)}")
        print(f"    mean Dice (absent = 1)              "
              f"{m['mean_dice_absent_counts_as_one']['mean']:.4f} "
              f"+/- {m['mean_dice_absent_counts_as_one']['sd']:.4f}")
        print(f"    foreground Dice (absent excluded)   "
              f"{m['foreground_dice_jointly_absent_excluded']['mean']:.4f} "
              f"+/- {m['foreground_dice_jointly_absent_excluded']['sd']:.4f}")
        print(f"    binary Dice                         "
              f"{m['binary_dice']['mean']:.4f} +/- {m['binary_dice']['sd']:.4f}")
        print(f"    pooled binary Dice (all images)     "
              f"{m['pooled_binary_dice_all_images']:.4f}")
        print("    pooled per-class Dice, both protocols:")
        for name, v in pooled.items():
            if name == "Background":
                continue
            print(f"      {name:20s} all images {v['dice_all_images']:.4f} | "
                  f"present-only {v['dice_present_images_only']:.4f} | "
                  f"absent images {v['images_absent']:3d}, "
                  f"of which {v['images_absent_with_false_positive']:3d} carry "
                  f"{v['false_positive_pixels_in_absent_images']:>8d} false-positive px")

    for a, b in combinations(models_wanted, 2):
        pair = f"{a}_minus_{b}"
        entry = {}
        for metric in ("mean_dice_absent_counts_as_one", "binary_dice"):
            x = np.array(raw[a][metric])
            y = np.array(raw[b][metric])
            ci = paired_bootstrap_ci(x, y)
            stat, p = scipy_stats.wilcoxon(x, y)
            ci["wilcoxon_statistic"] = float(stat)
            ci["wilcoxon_p"] = float(p)
            entry[metric] = ci

        x = np.array(raw[a]["foreground_dice_jointly_absent_excluded"])
        y = np.array(raw[b]["foreground_dice_jointly_absent_excluded"])
        keep = np.isfinite(x) & np.isfinite(y)
        ci = paired_bootstrap_ci(x[keep], y[keep])
        stat, p = scipy_stats.wilcoxon(x[keep], y[keep])
        ci["wilcoxon_statistic"] = float(stat)
        ci["wilcoxon_p"] = float(p)
        entry["foreground_dice_jointly_absent_excluded"] = ci

        out["paired_differences"][pair] = entry
        bd = entry["binary_dice"]
        print(f"\n  {a} minus {b}, binary Dice: "
              f"{bd['mean_difference']:+.4f} "
              f"[{bd['ci_lower']:+.4f}, {bd['ci_upper']:+.4f}], "
              f"Wilcoxon p = {bd['wilcoxon_p']:.3g}")

    out["per_image"] = {"filenames": [Path(f).name for f in filenames], "scores": raw}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["unet", "segformer", "fusion"])
    parser.add_argument("--include-validation", action="store_true",
                        help="Also score the 852 full validation images, so that "
                             "validation and test use the same protocol")
    args = parser.parse_args()

    print("=" * 66)
    print("METRIC AUDIT")
    print("=" * 66)

    payload = {
        "description": (
            "Audit of the evaluation protocol. Pooled per-class Dice is reported "
            "over all images of the split and, for comparison only, over the "
            "images that contain the class. Per-image foreground Dice excludes "
            "classes absent from both prediction and reference. Every pairwise "
            "difference carries a bootstrap confidence interval."
        ),
        "note_on_pooling": (
            "pooled_class_dice in 04_seg_evaluation.py accumulates intersection, "
            "pred_pixels and gt_pixels over every image of the split. The field "
            "images_present is a count, not a filter, so false positives in "
            "images where the reference class is absent are already included in "
            "the denominator. dice_all_images is therefore the figure reported "
            "in the manuscript; dice_present_images_only is printed only so that "
            "the two protocols can be compared."
        ),
        "splits": {},
    }

    payload["splits"]["test"] = summarise_split("test", args.models)
    if args.include_validation:
        payload["splits"]["val"] = summarise_split("val", args.models)

    out = RESULTS_DIR / "metric_audit.json"
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2, default=float)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
