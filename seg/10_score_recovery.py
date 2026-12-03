"""
10_score_recovery.py
====================
Recover the infection-burden score from predicted masks.

The score of Equation (1) is a weighted sum of three area fractions of a mask:
mycete, erythrocytes and leukocytes together, and epithelium. Stage 4 of the
pipeline computes it from the box-derived reference masks, which establishes the
score and its two cut-points but says nothing about whether a trained network
can reproduce it. A segmentation that is accurate pixel by pixel need not give
an accurate area fraction, because a systematic bias in one class propagates
directly into the sum, and a score is only useful if it survives being computed
from a prediction.

This script closes that gap. It computes the score from the predicted masks of
the 268 test images and measures the agreement with the score computed from the
reference masks, for U-Net, for SegFormer-B2 and for their probability fusion.

The rank maps and the two cut-points are those fitted on the training reference
masks in 01_seg_preprocessing.py and are applied here unchanged, so the
predicted score lies on the same scale as the reference score and nothing is
refitted on the test images.

Reported quantities
-------------------
Agreement of the continuous score
    Pearson r, Spearman rho, intraclass correlation ICC(2,1), mean absolute
    error, bias, and the Bland-Altman limits of agreement. ICC and the limits
    of agreement are reported alongside the correlations because a prediction
    can rank the images correctly while being offset, and a correlation alone
    would hide that offset.
Agreement of the three bands
    3x3 contingency table, exact agreement, agreement to within one band, and
    quadratic weighted kappa. The bands are ordered, so kappa carries quadratic
    penalties rather than treating every disagreement alike.
Sensitivity to the weights
    The same comparison over a grid of alternative weight triples. The 0.5,
    0.3, 0.2 of Equation (1) are prespecified constants, and the grid shows how
    much of the result depends on them. The cut-points are refitted on the
    training scores for each triple, since a different weighting puts the
    tertiles in a different place.

Outputs
-------
outputs/seg_results/score_recovery.json
outputs/seg_figures/fig09_score_recovery_scatter.png
outputs/seg_figures/fig10_score_bland_altman.png
outputs/seg_figures/fig11_band_confusion.png

Usage
-----
    python seg/10_score_recovery.py --weight-grid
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
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seg_data_utils import DATA_ROOT, load_split

RESULTS_DIR = PROJECT_ROOT / "outputs" / "seg_results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "seg_figures"

BAND_NAMES = ["low", "intermediate", "high"]
MODEL_LABELS = {
    "unet": "U-Net (ResNet-34)",
    "segformer": "SegFormer-B2",
    "fusion": "Probability fusion",
}


def _load_module(filename: str, name: str):
    """Import a module whose filename begins with a digit."""
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------

def area_components(mask: np.ndarray) -> np.ndarray:
    """The three area fractions of Equation (1), in the order of the weights.

    Column 0 is mycete (class 7), column 1 erythrocytes and leukocytes
    together (classes 5 and 6), column 2 epithelium (classes 3 and 4). The
    definition is the one in 01_seg_preprocessing.extract_severity_features and
    applies unchanged to a predicted mask.
    """
    total = mask.size
    return np.array([
        (mask == 7).sum() / total,
        ((mask == 5).sum() + (mask == 6).sum()) / total,
        ((mask == 3).sum() + (mask == 4).sum()) / total,
    ], dtype=np.float64)


def train_cdf(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mid-rank CDF of values under the training distribution reference."""
    reference = np.asarray(reference, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n = len(reference)
    if n == 0 or np.isclose(reference.max(), reference.min()):
        return np.zeros_like(values)
    ordered = np.sort(reference)
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    return (left + right) / (2.0 * n)


def score(components: np.ndarray, train_components: np.ndarray,
          weights=(0.5, 0.3, 0.2)) -> np.ndarray:
    """Equation (1) applied with the training rank maps held fixed."""
    out = np.zeros(len(components), dtype=np.float64)
    for j, w in enumerate(weights):
        out += w * train_cdf(train_components[:, j], components[:, j])
    return out


def bands(scores: np.ndarray, p33: float, p66: float) -> np.ndarray:
    return np.where(scores < p33, 0, np.where(scores < p66, 1, 2)).astype(int)


# ---------------------------------------------------------------------------
# Agreement statistics
# ---------------------------------------------------------------------------

def icc21(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single rater.

    Computed from the two-way ANOVA of the n x 2 table whose rows are images
    and whose columns are the reference score and the predicted score.
    """
    data = np.column_stack([x, y]).astype(np.float64)
    n, k = data.shape
    grand = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)

    ss_total = ((data - grand) ** 2).sum()
    ss_rows = k * ((row_means - grand) ** 2).sum()
    ss_cols = n * ((col_means - grand) ** 2).sum()
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    if denom == 0:
        return float("nan")
    return float((ms_rows - ms_error) / denom)


def quadratic_weighted_kappa(a: np.ndarray, b: np.ndarray, n_cat: int = 3) -> float:
    """Weighted kappa with quadratic penalties, for ordered bands."""
    observed = np.zeros((n_cat, n_cat), dtype=np.float64)
    for i, j in zip(a, b):
        observed[i, j] += 1
    observed /= observed.sum()

    row = observed.sum(axis=1)
    col = observed.sum(axis=0)
    expected = np.outer(row, col)

    idx = np.arange(n_cat)
    weight = (idx[:, None] - idx[None, :]) ** 2 / (n_cat - 1) ** 2

    num = (weight * observed).sum()
    den = (weight * expected).sum()
    if den == 0:
        return float("nan")
    return float(1.0 - num / den)


def compare(reference: np.ndarray, predicted: np.ndarray,
            p33: float, p66: float) -> dict:
    ref_band = bands(reference, p33, p66)
    pred_band = bands(predicted, p33, p66)

    diff = predicted - reference
    pearson_r, pearson_p = scipy_stats.pearsonr(reference, predicted)
    spearman_r, spearman_p = scipy_stats.spearmanr(reference, predicted)

    table = np.zeros((3, 3), dtype=int)
    for i, j in zip(ref_band, pred_band):
        table[i, j] += 1

    return {
        "n_images": int(len(reference)),
        "continuous": {
            "pearson_r": float(pearson_r),
            "pearson_p": float(pearson_p),
            "spearman_rho": float(spearman_r),
            "spearman_p": float(spearman_p),
            "icc_2_1": icc21(reference, predicted),
            "mean_absolute_error": float(np.abs(diff).mean()),
            "bias_pred_minus_ref": float(diff.mean()),
            "sd_of_difference": float(diff.std(ddof=1)),
            "limits_of_agreement": [
                float(diff.mean() - 1.96 * diff.std(ddof=1)),
                float(diff.mean() + 1.96 * diff.std(ddof=1)),
            ],
            "reference_mean": float(reference.mean()),
            "predicted_mean": float(predicted.mean()),
        },
        "bands": {
            "contingency_reference_rows_predicted_columns": table.tolist(),
            "band_names": BAND_NAMES,
            "exact_agreement": float((ref_band == pred_band).mean()),
            "within_one_band": float((np.abs(ref_band - pred_band) <= 1).mean()),
            "quadratic_weighted_kappa": quadratic_weighted_kappa(ref_band, pred_band),
            "reference_counts": [int((ref_band == c).sum()) for c in range(3)],
            "predicted_counts": [int((pred_band == c).sum()) for c in range(3)],
        },
    }


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

def load_or_predict(models_wanted, test_images, suffix=""):
    """Return {model_key: list of (H, W) predicted masks}.

    Cached .npy files are used when present. Anything missing is predicted
    from the saved checkpoints, which requires the data root and a GPU.
    """
    preds = {}
    missing = []
    for key in models_wanted:
        cached = RESULTS_DIR / f"test_predictions_{key}{suffix}.npy"
        if cached.exists():
            arr = np.load(cached)
            preds[key] = [arr[i] for i in range(len(arr))]
            print(f"  loaded cached {cached.name}: {len(arr)} masks")
        else:
            missing.append(key)

    if not missing:
        return preds

    print(f"  predicting {missing} from the saved checkpoints")
    seg_eval = _load_module("04_seg_evaluation.py", "seg_eval")
    ensemble = _load_module("04b_ensemble_eval.py", "seg_ensemble")
    from utils.seg_data_utils import get_val_augmentation
    transform = get_val_augmentation()

    need_both = "fusion" in missing
    unet = segformer = None
    if "unet" in missing or need_both:
        unet = seg_eval.load_model("unet")
    if "segformer" in missing or need_both:
        segformer = seg_eval.load_model("segformer")

    buckets = {key: [] for key in missing}
    for i, image in enumerate(test_images):
        unet_p = ensemble.predict_probs(unet, image, transform) if unet is not None else None
        sf_p = ensemble.predict_probs(segformer, image, transform) if segformer is not None else None
        if "unet" in missing:
            buckets["unet"].append(unet_p.argmax(axis=0).astype(np.uint8))
        if "segformer" in missing:
            buckets["segformer"].append(sf_p.argmax(axis=0).astype(np.uint8))
        if "fusion" in missing:
            buckets["fusion"].append((0.5 * (unet_p + sf_p)).argmax(axis=0).astype(np.uint8))
        if (i + 1) % 40 == 0:
            print(f"    {i + 1}/{len(test_images)}")

    for key, masks in buckets.items():
        np.save(RESULTS_DIR / f"test_predictions_{key}.npy",
                np.array(masks, dtype=np.uint8))
        preds[key] = masks
    return preds


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_scatter(reference, predictions, p33, p66, path: Path):
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False)
    for ax, (key, pred) in zip(axes[0], predictions.items()):
        r, _ = scipy_stats.pearsonr(reference, pred)
        icc = icc21(reference, pred)
        ax.scatter(reference, pred, s=16, alpha=0.6, edgecolor="none", color="#3498db")
        lo = min(reference.min(), pred.min())
        hi = max(reference.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], color="black", lw=1, ls="--", label="identity")
        for cut in (p33, p66):
            ax.axvline(cut, color="grey", lw=0.8, alpha=0.6)
            ax.axhline(cut, color="grey", lw=0.8, alpha=0.6)
        ax.set_xlabel("Reference score (box-derived mask)")
        ax.set_ylabel("Predicted score")
        ax.set_title(f"{MODEL_LABELS[key]}\nr = {r:.3f}, ICC = {icc:.3f}")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close()
    print(f"Saved: {path}")


def plot_bland_altman(reference, predictions, path: Path):
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False)
    for ax, (key, pred) in zip(axes[0], predictions.items()):
        mean = (reference + pred) / 2
        diff = pred - reference
        bias = diff.mean()
        sd = diff.std(ddof=1)
        ax.scatter(mean, diff, s=16, alpha=0.6, edgecolor="none", color="#e67e22")
        ax.axhline(bias, color="black", lw=1.2, label=f"bias {bias:+.4f}")
        for sign in (1, -1):
            ax.axhline(bias + sign * 1.96 * sd, color="black", lw=0.9, ls="--",
                       label="95% limits" if sign == 1 else None)
        ax.set_xlabel("Mean of reference and predicted score")
        ax.set_ylabel("Predicted minus reference")
        ax.set_title(MODEL_LABELS[key])
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close()
    print(f"Saved: {path}")


def plot_band_confusion(results, path: Path):
    keys = list(results)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.2), squeeze=False)
    for ax, key in zip(axes[0], keys):
        table = np.array(
            results[key]["bands"]["contingency_reference_rows_predicted_columns"],
            dtype=float)
        norm = table / np.clip(table.sum(axis=1, keepdims=True), 1, None)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(table[i, j])}\n{norm[i, j]:.2f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(3))
        ax.set_xticklabels(BAND_NAMES)
        ax.set_yticks(range(3))
        ax.set_yticklabels(BAND_NAMES)
        ax.set_xlabel("Predicted band")
        ax.set_ylabel("Reference band")
        kappa = results[key]["bands"]["quadratic_weighted_kappa"]
        acc = results[key]["bands"]["exact_agreement"]
        ax.set_title(f"{MODEL_LABELS[key]}\nagreement {acc:.3f}, "
                     f"quadratic kappa {kappa:.3f}", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close()
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------

WEIGHT_CANDIDATES = [
    (0.5, 0.3, 0.2),           # prespecified
    (1 / 3, 1 / 3, 1 / 3),     # equal
    (0.4, 0.4, 0.2),
    (0.6, 0.3, 0.1),
    (0.3, 0.5, 0.2),
    (0.2, 0.5, 0.3),
    (0.5, 0.5, 0.0),           # epithelium dropped
    (0.7, 0.2, 0.1),
    (0.0, 0.5, 0.5),           # mycete dropped
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["unet", "segformer", "fusion"])
    parser.add_argument("--weight-grid", action="store_true",
                        help="Also score the alternative weight triples, to show how much the result depends on the prespecified 0.5, 0.3, 0.2")
    parser.add_argument("--prediction-suffix", default="",
                        help="Score saved predictions test_predictions_<model>_<suffix>.npy, "
                             "for example 'overlap' for the masks written by "
                             "12_overlap_inference.py; outputs carry the same suffix")
    args = parser.parse_args()
    suffix = f"_{args.prediction_suffix}" if args.prediction_suffix else ""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print("INFECTION-BURDEN SCORE RECOVERED FROM PREDICTED MASKS")
    print("=" * 66)

    with open(RESULTS_DIR / "severity_thresholds.json") as handle:
        thresholds = json.load(handle)
    p33, p66 = thresholds["p33"], thresholds["p66"]
    print(f"\nCut-points fitted on the training images: "
          f"P33 = {p33:.4f}, P66 = {p66:.4f}")

    print("\n[1] Training reference masks, for the rank maps")
    _, train_masks, _ = load_split(str(DATA_ROOT), "train")
    train_components = np.array([area_components(m) for m in train_masks])
    del train_masks
    print(f"    {len(train_components)} training masks")

    print("\n[2] Test images and reference masks")
    test_images, test_masks, test_files = load_split(str(DATA_ROOT), "test")
    print(f"    {len(test_images)} test images")

    reference_components = np.array([area_components(m) for m in test_masks])
    reference_score = score(reference_components, train_components)

    # Cross-check against the stored labels, which were produced by stage 1.
    with open(RESULTS_DIR / "severity_labels.json") as handle:
        stored = json.load(handle)
    stored_score = np.array([stored[f"test/{Path(f).name}"]["score"] for f in test_files])
    drift = float(np.abs(stored_score - reference_score).max())
    print(f"    largest difference from the stored reference score: {drift:.2e}")

    print("\n[3] Predicted masks")
    predictions = load_or_predict(args.models, test_images, suffix)
    absent = [k for k in args.models if suffix and not
              (RESULTS_DIR / f"test_predictions_{k}{suffix}.npy").exists()]
    if absent:
        raise SystemExit(f"No saved predictions with suffix '{suffix}' for {absent}")
    del test_images

    predicted_components = {}
    predicted_scores = {}
    for key in args.models:
        predicted_components[key] = np.array(
            [area_components(m) for m in predictions[key]])
        predicted_scores[key] = score(predicted_components[key], train_components)

    print("\n[4] Agreement with the reference score")
    results = {}
    for key in args.models:
        results[key] = compare(reference_score, predicted_scores[key], p33, p66)
        c = results[key]["continuous"]
        b = results[key]["bands"]
        print(f"\n  {MODEL_LABELS[key]}")
        print(f"    Pearson r              {c['pearson_r']:.4f}")
        print(f"    Spearman rho           {c['spearman_rho']:.4f}")
        print(f"    ICC(2,1)               {c['icc_2_1']:.4f}")
        print(f"    mean absolute error    {c['mean_absolute_error']:.4f}")
        print(f"    bias (pred - ref)      {c['bias_pred_minus_ref']:+.4f}")
        print(f"    95% limits             "
              f"[{c['limits_of_agreement'][0]:+.4f}, {c['limits_of_agreement'][1]:+.4f}]")
        print(f"    band agreement         {b['exact_agreement']:.4f}")
        print(f"    within one band        {b['within_one_band']:.4f}")
        print(f"    quadratic kappa        {b['quadratic_weighted_kappa']:.4f}")

    payload = {
        "description": (
            "Infection-burden score computed from predicted masks on the 268 test "
            "images and compared with the score computed from the box-derived "
            "reference masks. Rank maps and cut-points are those fitted on the "
            "training reference masks and are not refitted here."
        ),
        "cut_points": {"p33": p33, "p66": p66,
                       "rank_scope": thresholds.get("rank_scope")},
        "weights": {"mycete": 0.5, "erythrocyte_leukocyte": 0.3, "epithelial": 0.2},
        "reference_score_crosscheck_max_abs_difference": drift,
        "per_model": results,
        "per_image": {
            "filenames": [Path(f).name for f in test_files],
            "reference_score": reference_score.tolist(),
            **{f"predicted_score_{k}": v.tolist() for k, v in predicted_scores.items()},
        },
    }

    if args.weight_grid:
        print("\n[5] Alternative weight triples")
        grid = []
        for weights in WEIGHT_CANDIDATES:
            ref_w = score(reference_components, train_components, weights)
            # The cut-points belong to the weight triple, so they are refitted
            # on the training reference scores for each candidate.
            train_w = score(train_components, train_components, weights)
            c33 = float(np.percentile(train_w, 33.33))
            c66 = float(np.percentile(train_w, 66.67))
            entry = {"weights": list(weights), "p33": c33, "p66": c66, "models": {}}
            for key in args.models:
                pred_w = score(predicted_components[key], train_components, weights)
                cmp_w = compare(ref_w, pred_w, c33, c66)
                entry["models"][key] = {
                    "pearson_r": cmp_w["continuous"]["pearson_r"],
                    "icc_2_1": cmp_w["continuous"]["icc_2_1"],
                    "band_exact_agreement": cmp_w["bands"]["exact_agreement"],
                    "quadratic_weighted_kappa": cmp_w["bands"]["quadratic_weighted_kappa"],
                }
            grid.append(entry)
            shown = entry["models"][args.models[0]]
            print(f"  {tuple(round(w, 3) for w in weights)}: "
                  f"r = {shown['pearson_r']:.4f}, "
                  f"kappa = {shown['quadratic_weighted_kappa']:.4f}, "
                  f"agreement = {shown['band_exact_agreement']:.4f}")
        payload["weight_sensitivity"] = grid

    out = RESULTS_DIR / f"score_recovery{suffix}.json"
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nSaved: {out}")

    plot_scatter(reference_score, predicted_scores, p33, p66,
                 FIGURES_DIR / f"fig09_score_recovery_scatter{suffix}.png")
    plot_bland_altman(reference_score, predicted_scores,
                      FIGURES_DIR / f"fig10_score_bland_altman{suffix}.png")
    plot_band_confusion(results, FIGURES_DIR / f"fig11_band_confusion{suffix}.png")

    print("\n" + "=" * 66)
    print("SCORE RECOVERY COMPLETE")
    print("=" * 66)


if __name__ == "__main__":
    main()
