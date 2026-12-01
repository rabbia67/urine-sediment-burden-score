"""
16_multiseed_summary.py
=======================
Aggregate repeated runs and check that a training budget was matched.

A difference of a few hundredths of a Dice point between two architectures is
not interpretable from one run each. Two sources of variation have to be
separated from the architecture before the difference means anything: the seed,
which moves initialisation, augmentation sampling and batch order; and the
training recipe, since a comparison in which the two models differ in
pretraining corpus, batch size and schedule attributes to the architecture
whatever those other factors contributed.

This script collects the tagged run artefacts produced by repeated matched
runs, for example

    python seg/02_unet_training.py      --tag matched_s1 --seed 1 \
        --batch-size 4 --epochs 120 --min-epochs 120 --lr 1e-4
    python seg/03_segformer_training.py --tag matched_s1 --seed 1 \
        --batch-size 4 --epochs 120 --min-epochs 120 --lr 1e-4
    ... and the same for --seed 2 and --seed 3 ...

and reports, per architecture, the mean and standard deviation over seeds of
the validation mean Dice at the selected epoch and of the selected-epoch binary
Dice, together with the paired across-seed difference between the architectures
and a Wilcoxon signed-rank test over the matched seeds. It also verifies from
the stored run configurations that the budget really was identical, rather than
taking the intention on trust.

If per-seed test predictions are present as
outputs/seg_results/test_predictions_<model>_<tag>.npy the same summary is
produced for the per-image test binary Dice, and for the fusion of each matched
pair, so that a fusion gain can be reported as holding in every seed or not.

Outputs
-------
outputs/seg_results/multiseed_summary.json

Usage
-----
    python seg/16_multiseed_summary.py --tags matched_s1 matched_s2 matched_s3
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seg_data_utils import DATA_ROOT, NUM_CLASSES, load_split
from utils.seg_metrics import binary_dice, mean_dice, paired_bootstrap_ci

RESULTS_DIR = PROJECT_ROOT / "outputs" / "seg_results"

ARCHITECTURES = {"unet": "U-Net (ResNet-34)", "segformer": "SegFormer-B2"}


def load_run(model: str, tag: str):
    path = RESULTS_DIR / f"{model}_training_results_{tag}.json"
    if not path.exists():
        return None
    with open(path) as handle:
        return json.load(handle)


def describe(values):
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "values": [float(v) for v in arr],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", required=True,
                        help="Run tags, one per seed, as passed to --tag")
    parser.add_argument("--skip-test", action="store_true",
                        help="Summarise the validation artefacts only")
    args = parser.parse_args()

    print("=" * 66)
    print("REPEATED-SEED AND MATCHED-BUDGET SUMMARY")
    print("=" * 66)

    payload = {
        "description": (
            "Validation and test scores of repeated runs. Each tag is one seed. "
            "Differences between architectures are paired across seeds."
        ),
        "tags": args.tags,
        "validation": {},
        "budget_check": {},
    }

    runs = {}
    for model in ARCHITECTURES:
        collected = {}
        for tag in args.tags:
            record = load_run(model, tag)
            if record is None:
                print(f"  missing: {model}_training_results_{tag}.json")
                continue
            collected[tag] = record
        runs[model] = collected

    for model, label in ARCHITECTURES.items():
        collected = runs[model]
        if not collected:
            continue
        payload["validation"][model] = {
            "label": label,
            "selected_mean_dice": describe(
                [r.get("selected_mean_dice", r["best_val_dice"]) for r in collected.values()]),
            "selected_binary_dice": describe(
                [r["selected_binary_dice"] for r in collected.values()
                 if "selected_binary_dice" in r]),
            "selected_epoch": [r.get("selected_epoch") for r in collected.values()],
            "epochs_run": [r["num_epochs"] for r in collected.values()],
        }
        payload["budget_check"][model] = [
            {"tag": tag, **r.get("run_config", {})} for tag, r in collected.items()
        ]
        v = payload["validation"][model]
        print(f"\n{label} over {len(collected)} seeds")
        print(f"  selected mean Dice   {v['selected_mean_dice']['mean']:.4f} "
              f"+/- {v['selected_mean_dice']['sd']:.4f}")
        if v["selected_binary_dice"]["n"]:
            print(f"  selected binary Dice {v['selected_binary_dice']['mean']:.4f} "
                  f"+/- {v['selected_binary_dice']['sd']:.4f}")
        print(f"  selected epochs      {v['selected_epoch']}")

    # Was the budget actually matched?
    configs = {}
    for model, entries in payload["budget_check"].items():
        for entry in entries:
            key = (entry.get("batch_size"), entry.get("max_epochs"),
                   entry.get("min_epochs"), entry.get("learning_rate"))
            configs.setdefault(key, []).append(f"{model}:{entry.get('tag')}")
    payload["budget_matched"] = len(configs) == 1
    print(f"\nBudget matched across all runs: {payload['budget_matched']}")
    if not payload["budget_matched"]:
        print("  distinct (batch_size, max_epochs, min_epochs, lr) settings found:")
        for key, who in configs.items():
            print(f"    {key}: {', '.join(who)}")

    shared = [t for t in args.tags
              if all(t in runs[m] for m in ARCHITECTURES)]
    if len(shared) > 1:
        a = [runs["unet"][t].get("selected_mean_dice",
                                 runs["unet"][t]["best_val_dice"]) for t in shared]
        b = [runs["segformer"][t].get("selected_mean_dice",
                                      runs["segformer"][t]["best_val_dice"]) for t in shared]
        ci = paired_bootstrap_ci(a, b, n_boot=10000)
        stat, p = scipy_stats.wilcoxon(a, b)
        ci["wilcoxon_statistic"] = float(stat)
        ci["wilcoxon_p"] = float(p)
        ci["tags"] = shared
        payload["validation_paired_unet_minus_segformer"] = ci
        print(f"\nvalidation mean Dice, U-Net minus SegFormer-B2 across "
              f"{len(shared)} matched seeds: {ci['mean_difference']:+.4f} "
              f"[{ci['ci_lower']:+.4f}, {ci['ci_upper']:+.4f}]")

    if args.skip_test:
        out = RESULTS_DIR / "multiseed_summary.json"
        with open(out, "w") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\nSaved: {out}")
        return

    print("\nTest predictions per seed")
    _, test_masks, _ = load_split(str(DATA_ROOT), "test")

    per_seed = {"unet": {}, "segformer": {}, "fusion": {}}
    for tag in args.tags:
        paths = {m: RESULTS_DIR / f"test_predictions_{m}_{tag}.npy" for m in ARCHITECTURES}
        if not all(p.exists() for p in paths.values()):
            missing = [p.name for p in paths.values() if not p.exists()]
            print(f"  {tag}: missing {missing}")
            continue
        arrays = {m: np.load(paths[m]) for m in ARCHITECTURES}
        for m in ARCHITECTURES:
            per_seed[m][tag] = [
                binary_dice(arrays[m][i], test_masks[i]) for i in range(len(test_masks))]
        print(f"  {tag}: scored "
              f"unet {np.mean(per_seed['unet'][tag]):.4f}, "
              f"segformer {np.mean(per_seed['segformer'][tag]):.4f}")
        fusion_path = RESULTS_DIR / f"test_predictions_fusion_{tag}.npy"
        if fusion_path.exists():
            fused = np.load(fusion_path)
            per_seed["fusion"][tag] = [
                binary_dice(fused[i], test_masks[i]) for i in range(len(test_masks))]
            print(f"       fusion {np.mean(per_seed['fusion'][tag]):.4f}")

    payload["test"] = {}
    for model, by_tag in per_seed.items():
        if not by_tag:
            continue
        payload["test"][model] = {
            "per_seed_binary_dice_mean": describe(
                [float(np.mean(v)) for v in by_tag.values()]),
            "tags": list(by_tag),
        }
        d = payload["test"][model]["per_seed_binary_dice_mean"]
        print(f"\n{model}: test binary Dice over {d['n']} seeds "
              f"{d['mean']:.4f} +/- {d['sd']:.4f}")

    fusion_tags = [t for t in per_seed["fusion"] if t in per_seed["unet"]]
    if fusion_tags:
        gains = [float(np.mean(per_seed["fusion"][t]) - np.mean(per_seed["unet"][t]))
                 for t in fusion_tags]
        payload["test"]["fusion_gain_over_unet_per_seed"] = describe(gains)
        print(f"\nfusion gain over U-Net across seeds: "
              f"{np.mean(gains):+.4f} +/- "
              f"{np.std(gains, ddof=1) if len(gains) > 1 else 0:.4f} "
              f"(per seed: {[round(g, 4) for g in gains]})")
        payload["test"]["fusion_gain_positive_in_every_seed"] = bool(
            all(g > 0 for g in gains))

    out = RESULTS_DIR / "multiseed_summary.json"
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
