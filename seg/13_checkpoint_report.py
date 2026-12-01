"""
13_checkpoint_report.py
=======================
Establish which epoch each reported validation score belongs to.

Two different quantities are easy to conflate when a checkpoint is selected on
one metric and a second metric is also reported. The checkpoint is selected on
validation mean Dice, so the mean Dice in the results JSON is the value at the
selected epoch. The binary Dice in the same JSON is
max(history['val_binary_dice']), a maximum over epochs, and in general it
belongs to a different epoch than the selected checkpoint. Reporting the two
side by side without saying so invites the reader to treat both as properties
of the same model state.

The binary Dice at the selected epoch is recoverable without retraining:
save_checkpoint writes val_binary_dice into the checkpoint file alongside the
epoch number, so it can be read straight out of *_best.pth. This script reads
it for both models and prints it next to the run maximum.

The resumed run
---------------
03_segformer_training.py accepts --resume. On resume, history is
re-initialised empty and start_epoch is set to the stored epoch plus one, so
the history, the plotted curves and every maximum taken over the history cover
the resumed segment only. For a run resumed from the epoch-18 checkpoint and
stopped at epoch 109, num_epochs in the results JSON is 91 rather than 109,
the curve begins at epoch 19, and a maximum over the history is a maximum over
epochs 19 to 109. This script reports the span so that the scope of each
maximum can be stated rather than assumed.

A resume also rebuilds the criterion from class_weights.npy as it stands on
disk and rebuilds the learning-rate scheduler from scratch, fast-forwarding it
one step per completed epoch. A change to the stored class weights between two
segments of a run therefore rescales the loss without necessarily changing the
predictions, which produces a step in the validation loss curve while the Dice
curves barely move. The stored weights and the file timestamp are reported here
so that such a step can be attributed from evidence; the console log of the run
is the remaining artefact needed to date the change exactly.

Outputs
-------
outputs/seg_results/checkpoint_report.json

Usage
-----
    python seg/13_checkpoint_report.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seg_data_utils import CLASS_NAMES

RESULTS_DIR = PROJECT_ROOT / "outputs" / "seg_results"
MODELS_DIR = PROJECT_ROOT / "outputs" / "seg_models"

CHECKPOINTS = {
    "unet": ["unet_best.pth", "unet_latest.pth"],
    "segformer": ["segformer_best.pth", "segformer_latest.pth"],
}
TRAINING_JSON = {
    "unet": "unet_training_results.json",
    "segformer": "segformer_training_results.json",
}


def read_checkpoint(path: Path) -> dict:
    """Metadata only: the weights themselves are not loaded into a model."""
    if not path.exists():
        return {"present": False, "path": str(path)}
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "present": True,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "epoch": int(ckpt["epoch"]) if "epoch" in ckpt else None,
        "val_dice_at_this_epoch": float(ckpt["val_dice"]) if "val_dice" in ckpt else None,
        "val_binary_dice_at_this_epoch": (
            float(ckpt["val_binary_dice"]) if "val_binary_dice" in ckpt else None),
        "best_dice_running": float(ckpt["best_dice"]) if "best_dice" in ckpt else None,
        "patience_counter": (
            int(ckpt["patience_counter"]) if "patience_counter" in ckpt else None),
        "keys": sorted(ckpt.keys()),
    }


def main():
    print("=" * 72)
    print("CHECKPOINT AND TRAINING-LOG REPORT")
    print("=" * 72)

    payload = {
        "description": (
            "Separates the selected-checkpoint validation scores from the maxima "
            "reached anywhere in each run, and records the resume segment that "
            "makes the SegFormer-B2 history start at epoch 19."
        ),
        "how_the_numbers_are_produced": {
            "selected_checkpoint": (
                "Chosen on validation mean Dice. save_checkpoint stores the epoch "
                "and the binary Dice measured at that same epoch, so the "
                "selected-checkpoint binary Dice is read from *_best.pth."
            ),
            "highest_binary_dice": (
                "max(history['val_binary_dice']) in the training results JSON. "
                "A maximum over the epochs present in that history, not a score "
                "of the selected checkpoint."
            ),
            "segformer_history_span": (
                "The run was resumed, history is re-initialised on resume, so the "
                "history spans epochs 19 to 109 and num_epochs is 91."
            ),
        },
        "models": {},
    }

    for key, files in CHECKPOINTS.items():
        entry = {"checkpoints": {}}
        for filename in files:
            info = read_checkpoint(MODELS_DIR / filename)
            entry["checkpoints"][filename] = info

        results_path = RESULTS_DIR / TRAINING_JSON[key]
        if results_path.exists():
            with open(results_path) as handle:
                entry["training_results_json"] = json.load(handle)

        best = entry["checkpoints"].get(f"{key}_best.pth", {})
        latest = entry["training_results_json"] if "training_results_json" in entry else {}
        n_epochs_in_history = latest.get("num_epochs")
        selected_epoch = best.get("epoch")

        if selected_epoch is not None and n_epochs_in_history is not None:
            final_epoch = entry["checkpoints"].get(f"{key}_latest.pth", {}).get("epoch")
            first_epoch_in_history = (
                final_epoch - n_epochs_in_history + 1 if final_epoch else None)
            entry["history_span"] = {
                "first_epoch_in_history": first_epoch_in_history,
                "last_epoch_in_history": final_epoch,
                "n_epochs_in_history": n_epochs_in_history,
                "resumed": bool(first_epoch_in_history and first_epoch_in_history > 1),
            }
            entry["reporting"] = {
                "selected_epoch": selected_epoch,
                "selected_mean_dice": best.get("val_dice_at_this_epoch"),
                "selected_binary_dice": best.get("val_binary_dice_at_this_epoch"),
                "highest_binary_dice_in_history": latest.get("best_val_binary_dice"),
                "highest_binary_dice_epoch_known": False,
                "highest_binary_dice_scope": (
                    f"epochs {first_epoch_in_history} to {final_epoch}"
                    if first_epoch_in_history else "whole run"),
            }

        payload["models"][key] = entry

        print(f"\n{key}")
        for filename, info in entry["checkpoints"].items():
            if not info["present"]:
                print(f"  {filename}: NOT FOUND "
                      f"(outputs/seg_models/ is gitignored; run from the machine "
                      f"that holds the checkpoints)")
                continue
            print(f"  {filename}: epoch {info['epoch']}, "
                  f"mean Dice {info['val_dice_at_this_epoch']:.4f}, "
                  f"binary Dice {info['val_binary_dice_at_this_epoch']:.4f}")
        if "reporting" in entry:
            r = entry["reporting"]
            print(f"  reported in the manuscript as the highest binary Dice: "
                  f"{r['highest_binary_dice_in_history']:.4f} "
                  f"over {r['highest_binary_dice_scope']}")
            print(f"  binary Dice AT the selected epoch {r['selected_epoch']}: "
                  f"{r['selected_binary_dice']}")

    weights_path = RESULTS_DIR / "class_weights.npy"
    if weights_path.exists():
        weights = np.load(weights_path)
        payload["class_weights_on_disk"] = {
            CLASS_NAMES[i]: float(w) for i, w in enumerate(weights)
        }
        payload["class_weights_note"] = (
            "The criterion is rebuilt from this file on every run and on every "
            "resume. A change to this file between the first and second segment "
            "of the SegFormer-B2 run rescales the loss without changing the "
            "predictions, which is the signature of the step between epochs 25 "
            "and 26. Confirm the date of this file against the run log."
        )
        payload["class_weights_file_mtime"] = weights_path.stat().st_mtime
        print("\nclass weights on disk:")
        for name, value in payload["class_weights_on_disk"].items():
            print(f"  {name:20s} {value:.4f}")

    out = RESULTS_DIR / "checkpoint_report.json"
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nSaved: {out}")

    print("\nWhat to put in the manuscript")
    print("  Report the binary Dice AT the selected epoch for both models, drop "
          "the run-maximum column, and state the epoch span of the SegFormer-B2 "
          "history.")


if __name__ == "__main__":
    main()
