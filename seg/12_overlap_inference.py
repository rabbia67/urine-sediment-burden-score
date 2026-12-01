"""
12_overlap_inference.py
=======================
Overlapping sliding-window inference with weighted probability aggregation.

The reported protocol pads each 800 x 600 field with zeros to 1024 x 1024 and
predicts four non-overlapping 512 x 512 windows. Two consequences follow. Two
of the four windows are mostly zero padding, which is content the network never
saw in training, and every interior pixel is decided by exactly one window, so
a pixel at a window edge is classified from a receptive field that is truncated
on one side. Both show up as spurious foreground along the lines where the
stitched windows meet.

This script replaces that protocol with a sliding window of configurable
stride over a reflect-padded field. Each window is weighted by a separable Hann
window, so a pixel near a window edge contributes little and a pixel near a
window centre contributes most, and the weighted class probabilities are summed
and normalised before the argmax. Every interior pixel is then decided by
several windows, and no pixel is decided from zero padding alone.

The two protocols are scored on the same 268 test images. To quantify the
artefact directly rather than by eye, the false-positive foreground pixels
lying within a configurable distance of an interior seam of the old 2 x 2 grid
are counted under each protocol and expressed as a density, so the seam band
can be compared with the rest of the field.

Outputs
-------
outputs/seg_results/overlap_inference.json
outputs/seg_results/test_predictions_<model>_overlap.npy
outputs/seg_figures/fig12_seam_artifacts.png

Usage
-----
    python seg/12_overlap_inference.py --stride 128 --models unet segformer fusion
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seg_data_utils import (
    CLASS_NAMES, DATA_ROOT, NUM_CLASSES, PATCH_SIZE, get_val_augmentation, load_split,
)
from utils.seg_metrics import (
    binary_dice, mean_dice, paired_bootstrap_ci, pooled_class_dice_all,
)

RESULTS_DIR = PROJECT_ROOT / "outputs" / "seg_results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "seg_figures"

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


# ---------------------------------------------------------------------------
# Window weighting
# ---------------------------------------------------------------------------

def hann_window_2d(size: int, floor: float = 1e-3) -> np.ndarray:
    """Separable Hann window, strictly positive so that no pixel is unweighted."""
    one_d = np.hanning(size + 2)[1:-1]
    one_d = np.clip(one_d, floor, None)
    return np.outer(one_d, one_d).astype(np.float32)


def window_origins(length: int, patch: int, stride: int):
    """Window start coordinates covering [0, length), last window flush to the end."""
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


@torch.no_grad()
def sliding_window_probs(models, image: np.ndarray, transform,
                         patch_size: int = PATCH_SIZE, stride: int = 128,
                         batch_size: int = 4, device=None) -> np.ndarray:
    """Hann-weighted mean class probabilities over an overlapping window grid.

    ``models`` is a list. With more than one model the softmax maps are
    averaged with equal weight at every window, which is the probability fusion
    of the manuscript applied inside the sliding window rather than after
    stitching.

    Returns (C, H, W) probabilities for the original image extent.
    """
    device = device or next(models[0].parameters()).device
    height, width = image.shape[:2]

    # Reflect padding, so a window near the border sees image content rather
    # than the zeros that produced the seam artefacts.
    pad_h = max(0, patch_size - height)
    pad_w = max(0, patch_size - width)
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") \
        if (pad_h or pad_w) else image
    ph, pw = padded.shape[:2]

    weight = hann_window_2d(patch_size)
    prob_sum = np.zeros((NUM_CLASSES, ph, pw), dtype=np.float32)
    weight_sum = np.zeros((ph, pw), dtype=np.float32)

    coords = [(y, x)
              for y in window_origins(ph, patch_size, stride)
              for x in window_origins(pw, patch_size, stride)]

    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        tensors = []
        for y, x in chunk:
            crop = padded[y:y + patch_size, x:x + patch_size]
            tensors.append(transform(image=crop)["image"])
        batch = torch.stack(tensors).to(device)

        probs = None
        for model in models:
            p = torch.softmax(model(batch), dim=1)
            probs = p if probs is None else probs + p
        probs = (probs / len(models)).cpu().numpy().astype(np.float32)

        for (y, x), p in zip(chunk, probs):
            prob_sum[:, y:y + patch_size, x:x + patch_size] += p * weight
            weight_sum[y:y + patch_size, x:x + patch_size] += weight

    prob_sum /= np.clip(weight_sum, 1e-8, None)[None]
    return prob_sum[:, :height, :width]


# ---------------------------------------------------------------------------
# Seam artefacts
# ---------------------------------------------------------------------------

def seam_mask(height: int, width: int, patch_size: int = PATCH_SIZE,
              band: int = 8) -> np.ndarray:
    """Pixels within ``band`` of an interior seam of the old non-overlapping grid."""
    mask = np.zeros((height, width), dtype=bool)
    for y in range(patch_size, height, patch_size):
        mask[max(0, y - band):min(height, y + band), :] = True
    for x in range(patch_size, width, patch_size):
        mask[:, max(0, x - band):min(width, x + band)] = True
    return mask


def seam_false_positive_rate(prediction: np.ndarray, target: np.ndarray,
                             band: int = 8) -> dict:
    """False-positive foreground density inside and outside the seam band."""
    height, width = target.shape
    seam = seam_mask(height, width, PATCH_SIZE, band)
    false_positive = (prediction > 0) & (target == 0)

    n_seam = int(seam.sum())
    n_other = int((~seam).sum())
    return {
        "fp_in_seam_band": int((false_positive & seam).sum()),
        "fp_outside_seam_band": int((false_positive & ~seam).sum()),
        "pixels_in_seam_band": n_seam,
        "pixels_outside_seam_band": n_other,
        "fp_density_in_seam_band": float((false_positive & seam).sum() / max(n_seam, 1)),
        "fp_density_outside_seam_band": float((false_positive & ~seam).sum() / max(n_other, 1)),
    }


# ---------------------------------------------------------------------------

def summarise(name, predictions, targets, band: int):
    mean_scores = [mean_dice(p, g, NUM_CLASSES) for p, g in zip(predictions, targets)]
    binary_scores = [binary_dice(p, g) for p, g in zip(predictions, targets)]

    inter = pred_sum = gt_sum = 0
    for p, g in zip(predictions, targets):
        pf, gf = p > 0, g > 0
        inter += int((pf & gf).sum())
        pred_sum += int(pf.sum())
        gt_sum += int(gf.sum())

    seams = [seam_false_positive_rate(p, g, band) for p, g in zip(predictions, targets)]
    in_band = float(np.mean([s["fp_density_in_seam_band"] for s in seams]))
    out_band = float(np.mean([s["fp_density_outside_seam_band"] for s in seams]))

    print(f"  {name}: binary {np.mean(binary_scores):.4f} "
          f"+/- {np.std(binary_scores, ddof=1):.4f}, "
          f"pooled binary {2 * inter / (pred_sum + gt_sum):.4f}, "
          f"seam FP density {in_band:.5f} vs {out_band:.5f} elsewhere")

    return {
        "mean_dice": float(np.mean(mean_scores)),
        "mean_dice_sd": float(np.std(mean_scores, ddof=1)),
        "binary_dice": float(np.mean(binary_scores)),
        "binary_dice_sd": float(np.std(binary_scores, ddof=1)),
        "pooled_binary_dice": 2.0 * inter / (pred_sum + gt_sum),
        "pooled_per_class_dice": pooled_class_dice_all(
            predictions, targets, NUM_CLASSES, CLASS_NAMES),
        "seam_fp_density_in_band": in_band,
        "seam_fp_density_outside_band": out_band,
        "seam_fp_density_ratio": in_band / out_band if out_band else float("nan"),
        "per_image_binary_dice": [float(v) for v in binary_scores],
        "per_image_mean_dice": [float(v) for v in mean_scores],
    }


def plot_seam_comparison(results, path: Path):
    keys = [k for k in results if k != "paired_differences"]
    labels = [MODEL_LABELS.get(k, k) for k in keys]
    old_in = [results[k]["non_overlapping"]["seam_fp_density_in_band"] for k in keys]
    old_out = [results[k]["non_overlapping"]["seam_fp_density_outside_band"] for k in keys]
    new_in = [results[k]["overlapping"]["seam_fp_density_in_band"] for k in keys]
    new_out = [results[k]["overlapping"]["seam_fp_density_outside_band"] for k in keys]

    x = np.arange(len(keys))
    width = 0.2
    fig, ax = plt.subplots(figsize=(1.9 * len(keys) + 5, 4.6))
    ax.bar(x - 1.5 * width, old_in, width, label="non-overlapping, seam band",
           color="#c0392b", edgecolor="black", linewidth=0.5)
    ax.bar(x - 0.5 * width, old_out, width, label="non-overlapping, elsewhere",
           color="#e8a39b", edgecolor="black", linewidth=0.5)
    ax.bar(x + 0.5 * width, new_in, width, label="overlapping, seam band",
           color="#1f618d", edgecolor="black", linewidth=0.5)
    ax.bar(x + 1.5 * width, new_out, width, label="overlapping, elsewhere",
           color="#a3c4dc", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("False-positive foreground pixels per pixel")
    ax.set_title("False-positive density at the old patch seams")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close()
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["unet", "segformer", "fusion"])
    parser.add_argument("--stride", type=int, default=128,
                        help="Sliding-window stride in pixels (patch size is 512)")
    parser.add_argument("--band", type=int, default=8,
                        help="Half-width in pixels of the seam band that is audited")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print("OVERLAPPING SLIDING-WINDOW INFERENCE")
    print(f"patch {PATCH_SIZE}, stride {args.stride}, Hann weighting, reflect padding")
    print("=" * 66)

    seg_eval = _load_module("04_seg_evaluation.py", "seg_eval")
    ensemble = _load_module("04b_ensemble_eval.py", "seg_ensemble")
    transform = get_val_augmentation()

    print("\nLoading test split")
    test_images, test_masks, test_files = load_split(str(DATA_ROOT), "test")
    print(f"  {len(test_images)} images")

    loaded = {}
    needed = set()
    for key in args.models:
        needed.update(["unet", "segformer"] if key == "fusion" else [key])
    for key in sorted(needed):
        print(f"  loading {key}")
        loaded[key] = seg_eval.load_model(key)

    results = {}
    for key in args.models:
        members = [loaded["unet"], loaded["segformer"]] if key == "fusion" else [loaded[key]]
        print(f"\n{MODEL_LABELS.get(key, key)}")

        old_preds, new_preds = [], []
        for i, image in enumerate(test_images):
            if key == "fusion":
                probs = sum(ensemble.predict_probs(m, image, transform) for m in members)
                old_preds.append((probs / len(members)).argmax(axis=0).astype(np.uint8))
            else:
                old_preds.append(
                    ensemble.predict_probs(members[0], image, transform)
                    .argmax(axis=0).astype(np.uint8))

            new_preds.append(
                sliding_window_probs(members, image, transform, PATCH_SIZE,
                                     args.stride, args.batch_size)
                .argmax(axis=0).astype(np.uint8))

            if (i + 1) % 40 == 0:
                print(f"    {i + 1}/{len(test_images)}")

        np.save(RESULTS_DIR / f"test_predictions_{key}_overlap.npy",
                np.array(new_preds, dtype=np.uint8))

        results[key] = {
            "non_overlapping": summarise("non-overlapping", old_preds, test_masks, args.band),
            "overlapping": summarise("overlapping     ", new_preds, test_masks, args.band),
        }

        for metric in ("per_image_binary_dice", "per_image_mean_dice"):
            x = np.array(results[key]["overlapping"][metric])
            y = np.array(results[key]["non_overlapping"][metric])
            ci = paired_bootstrap_ci(x, y)
            stat, p = scipy_stats.wilcoxon(x, y)
            ci["wilcoxon_statistic"] = float(stat)
            ci["wilcoxon_p"] = float(p)
            results[key].setdefault("overlapping_minus_non_overlapping", {})[metric] = ci

        gain = results[key]["overlapping_minus_non_overlapping"]["per_image_binary_dice"]
        print(f"  overlapping minus non-overlapping, binary Dice: "
              f"{gain['mean_difference']:+.4f} "
              f"[{gain['ci_lower']:+.4f}, {gain['ci_upper']:+.4f}], "
              f"p = {gain['wilcoxon_p']:.3g}")

    payload = {
        "description": (
            "Overlapping sliding-window inference with a separable Hann weight and "
            "reflect padding, compared with the non-overlapping 2 x 2 zero-padded "
            "grid of the reported protocol on the same 268 test images."
        ),
        "settings": {
            "patch_size": PATCH_SIZE,
            "stride": args.stride,
            "weighting": "separable Hann, floor 1e-3",
            "padding": "reflect",
            "seam_band_half_width": args.band,
        },
        "per_model": results,
        "filenames": [Path(f).name for f in test_files],
    }

    out = RESULTS_DIR / "overlap_inference.json"
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nSaved: {out}")

    plot_seam_comparison(results, FIGURES_DIR / "fig12_seam_artifacts.png")


if __name__ == "__main__":
    main()
