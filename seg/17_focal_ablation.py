"""
17_focal_ablation.py
====================
Measure the focal term actually used against the conventional formulation.

The focal term in models/losses.py applies the modulating factor to the
WEIGHTED cross-entropy. With the class weight inside the cross-entropy,

    CE_i  = -w_y log p_y
    pt_i  = exp(-CE_i) = p_y ** w_y

so the modulating factor is (1 - p_y ** w_y) ** gamma rather than the
(1 - p_y) ** gamma of Lin et al. The exponent is the class weight, so this is
not a uniform rescaling of the loss: its effect depends on the class.

    Epithelial nucleus, w = 2.566: pt is pushed down, the modulation is
    stronger, and the loss concentrates harder on the rarest class.
    Cast, w = 0.507, and erythrocyte, w = 0.564: pt is pushed up, the
    modulation is weaker, and these abundant classes are down-weighted less
    than the conventional formulation would down-weight them.

The direction reinforces the class weighting rather than opposing it, which is
why the departure is not visible as a training failure, but it is a departure
and its size should be measured rather than assumed negligible.

This script reports, without retraining:

  1. the modulating factor under both definitions across a grid of true-class
     probabilities, for each of the eight class weights actually used;
  2. the two loss values and the two gradient norms on real validation patches
     under each saved checkpoint, so the size of the difference at the
     operating point is a measurement rather than an argument.

It then prints the commands for the retraining ablation, which needs a GPU.

Outputs
-------
outputs/seg_results/focal_ablation.json
outputs/seg_figures/fig13_focal_modulation.png

Usage
-----
    python seg/17_focal_ablation.py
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from seg.models.losses import CompoundLoss
from utils.seg_data_utils import CLASS_NAMES, NUM_CLASSES

RESULTS_DIR = PROJECT_ROOT / "outputs" / "seg_results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "seg_figures"

GAMMA = 2.0


def _load_module(filename: str, name: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def modulation_table(class_weights: np.ndarray,
                     probabilities=(0.1, 0.3, 0.5, 0.6, 0.7, 0.9, 0.99)) -> dict:
    """Modulating factor under each definition, per class and probability."""
    table = {}
    for cls_id, weight in enumerate(class_weights):
        rows = {}
        for p in probabilities:
            pt_legacy = p ** weight
            rows[f"{p:.2f}"] = {
                "pt_weighted_ce": float(pt_legacy),
                "pt_standard": float(p),
                "modulation_weighted_ce": float((1 - pt_legacy) ** GAMMA),
                "modulation_standard": float((1 - p) ** GAMMA),
                "ratio": float(((1 - pt_legacy) ** GAMMA) / ((1 - p) ** GAMMA)),
            }
        table[CLASS_NAMES[cls_id]] = {"class_weight": float(weight), "by_probability": rows}
    return table


def plot_modulation(class_weights: np.ndarray, path: Path):
    p = np.linspace(0.01, 0.99, 200)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(p, (1 - p) ** GAMMA, color="black", lw=2.2,
                 label="standard, Lin et al.")
    for cls_id, weight in enumerate(class_weights):
        axes[0].plot(p, (1 - p ** weight) ** GAMMA, lw=1.3,
                     label=f"{CLASS_NAMES[cls_id]} (w = {weight:.3f})")
    axes[0].set_xlabel("true-class probability $p_y$")
    axes[0].set_ylabel(r"modulating factor $(1-p_t)^\gamma$")
    axes[0].set_title("Modulation under the two definitions")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    for cls_id, weight in enumerate(class_weights):
        ratio = ((1 - p ** weight) ** GAMMA) / ((1 - p) ** GAMMA)
        axes[1].plot(p, ratio, lw=1.4, label=f"{CLASS_NAMES[cls_id]} (w = {weight:.3f})")
    axes[1].axhline(1.0, color="black", lw=1, ls="--")
    axes[1].set_xlabel("true-class probability $p_y$")
    axes[1].set_ylabel("modulation ratio, reported / standard")
    axes[1].set_yscale("log")
    axes[1].set_title("Ratio above 1 means the reported loss modulates harder")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close()
    print(f"Saved: {path}")


def measure_on_patches(class_weights: np.ndarray, n_batches: int, batch_size: int) -> dict:
    """Both losses and both gradient norms at each saved checkpoint."""
    val_images = RESULTS_DIR / "patches_val_images.npy"
    val_masks = RESULTS_DIR / "patches_val_masks.npy"
    if not (val_images.exists() and val_masks.exists()):
        print("  validation patch arrays absent (they are gitignored); skipping")
        return {"available": False}

    from utils.seg_data_utils import SegmentationPatchDataset, get_val_augmentation
    from torch.utils.data import DataLoader

    images = np.load(val_images, mmap_mode="r")
    masks = np.load(val_masks, mmap_mode="r")
    take = min(len(images), n_batches * batch_size)
    patches = list(zip(np.asarray(images[:take]), np.asarray(masks[:take])))
    loader = DataLoader(SegmentationPatchDataset(patches, transform=get_val_augmentation()),
                        batch_size=batch_size, shuffle=False)

    seg_eval = _load_module("04_seg_evaluation.py", "seg_eval")
    device = seg_eval.DEVICE

    out = {"available": True, "n_patches": take, "per_model": {}}
    for key in ("unet", "segformer"):
        try:
            model = seg_eval.load_model(key)
        except Exception as exc:                      # noqa: BLE001
            print(f"  {key}: checkpoint unavailable ({exc})")
            continue
        model.eval()

        losses = {"weighted_ce": [], "standard": []}
        grads = {"weighted_ce": [], "standard": []}
        for mode in ("weighted_ce", "standard"):
            criterion = CompoundLoss(num_classes=NUM_CLASSES,
                                     class_weights=class_weights,
                                     focal_mode=mode)
            for batch_images, batch_masks in loader:
                batch_images = batch_images.to(device)
                batch_masks = batch_masks.to(device)
                model.zero_grad(set_to_none=True)
                loss = criterion(model(batch_images), batch_masks)
                losses[mode].append(float(loss.item()))
                loss.backward()
                total = sum(float(p.grad.detach().norm() ** 2)
                            for p in model.parameters() if p.grad is not None)
                grads[mode].append(total ** 0.5)
            model.zero_grad(set_to_none=True)

        out["per_model"][key] = {
            "compound_loss": {m: {"mean": float(np.mean(v)),
                                  "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                              for m, v in losses.items()},
            "gradient_norm": {m: {"mean": float(np.mean(v)),
                                  "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                              for m, v in grads.items()},
        }
        m = out["per_model"][key]
        print(f"  {key}: compound loss "
              f"weighted_ce {m['compound_loss']['weighted_ce']['mean']:.5f}, "
              f"standard {m['compound_loss']['standard']['mean']:.5f}; "
              f"gradient norm "
              f"{m['gradient_norm']['weighted_ce']['mean']:.4f} vs "
              f"{m['gradient_norm']['standard']['mean']:.4f}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print("FOCAL FORMULATION: REPORTED RUNS VERSUS LIN ET AL.")
    print("=" * 66)

    class_weights = np.load(RESULTS_DIR / "class_weights.npy")
    print("\nClass weights in use")
    for cls_id, weight in enumerate(class_weights):
        print(f"  {CLASS_NAMES[cls_id]:20s} {weight:.4f}")

    payload = {
        "description": (
            "The focal term of Equation (5) applies the modulating factor to the "
            "weighted cross-entropy, so the modulating probability is "
            "p_y ** w_y rather than p_y. The effect is class dependent: the "
            "modulation is stronger for the rarest class, whose weight exceeds "
            "one, and weaker for the common classes, whose weights are below one."
        ),
        "gamma": GAMMA,
        "class_weights": {CLASS_NAMES[i]: float(w) for i, w in enumerate(class_weights)},
        "modulation": modulation_table(class_weights),
    }

    print("\nModulating factor at p_y = 0.6")
    for name, entry in payload["modulation"].items():
        row = entry["by_probability"]["0.60"]
        print(f"  {name:20s} w = {entry['class_weight']:.3f}: "
              f"reported {row['modulation_weighted_ce']:.4f}, "
              f"standard {row['modulation_standard']:.4f}, "
              f"ratio {row['ratio']:.2f}")

    plot_modulation(class_weights, FIGURES_DIR / "fig13_focal_modulation.png")

    print("\nMeasured on validation patches at the saved checkpoints")
    payload["measured"] = measure_on_patches(class_weights, args.batches, args.batch_size)

    out = RESULTS_DIR / "focal_ablation.json"
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nSaved: {out}")

    print("""
RETRAINING ABLATION (needs a GPU)

  python seg/02_unet_training.py      --tag focal_std --focal-mode standard \\
      --seed 42 --batch-size 4 --epochs 120 --min-epochs 120
  python seg/03_segformer_training.py --tag focal_std --focal-mode standard \\
      --seed 42 --batch-size 4 --epochs 120 --min-epochs 120

  python seg/16_multiseed_summary.py --tags focal_std --skip-test

Report both formulations in the ablation table. If the conventional one is no
worse, adopt it and say so; if the reported one is better, the class-dependent
modulation above is the reason and it can be stated as a deliberate choice.
""")


if __name__ == "__main__":
    main()
