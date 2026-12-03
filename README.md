# Box-supervised multi-class segmentation of urine sediment microscopy

Code, numeric results and figures for the paper

> **Box-supervised multi-class segmentation of urine sediment microscopy: a U-Net and SegFormer benchmark with probability fusion and recovery of an image-level infection-burden score from predicted masks**
>
> Muhammad Faisal Abrar, M Khurram Umair, Rabbia Waheed, Jaysh Muhammad, Sikandar Ali, It Ee Lee, Salman Jan

The manuscript is under review. A citation entry is given [below](#citation).

## Overview

The public Urinary Sediment collection is annotated with PASCAL VOC bounding boxes only. This repository turns those boxes into eight-class segmentation masks, trains two networks on them, and measures how well an image-level infection-burden score can be recovered from the predicted masks.

- **Supervision.** Each box is filled with its class label. Where two boxes overlap, the smaller box is painted last. All reported scores are agreement with these box-derived masks, not with manual contours.
- **Models.** U-Net with a ResNet-34 encoder and SegFormer-B2, trained on the same 512×512 patches with the same loss.
- **Fusion.** The pixel-wise mean of the two softmax maps, followed by the argmax.
- **Infection-burden score.** A weighted sum of three ranked area fractions, divided into low, intermediate and high bands at the training-set tertiles. It is a descriptive summary of the mask, not a clinical grade.

The images and the trained checkpoints are not stored in this repository.

## Contents

- [Dataset](#dataset)
- [Installation](#installation)
- [Reproducing the results](#reproducing-the-results)
- [Method summary](#method-summary)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## Dataset

| | |
|---|---|
| Images | 5,376 colour JPEG |
| Official split | 4,256 train / 852 validation / 268 test |
| Image size | 5,370 images are 800×600; six training or validation images are 768×576 or 768×568; every test image is 800×600 |
| Annotation | PASCAL VOC bounding boxes |
| Classes | background, cast, crystal, epithelial cell, epithelial nucleus, erythrocyte, leukocyte, mycete |

- Class list, VOC layout and official split: [174614361/Urinary-Sediment-Dataset](https://github.com/174614361/Urinary-Sediment-Dataset)
- JPEG and XML files: [Google Drive folder](https://drive.google.com/drive/folders/18VqmoqK7dVSdxiyEE6qCfIpS8UOqqIBS)

Place the extracted release at `data/urinary-sediment/` two directories above this repository, so that the scripts find `JPEGImages/`, `Annotations/` and `ImageSets/Main/`.

| VOC name | Class | Index |
|---|---|---|
| — | Background | 0 |
| `cast` | Cast | 1 |
| `cryst` | Crystal | 2 |
| `epith` | Epithelial cell | 3 |
| `epithn` | Epithelial nucleus | 4 |
| `eryth` | Erythrocyte | 5 |
| `leuko` | Leukocyte | 6 |
| `mycete` | Mycete | 7 |

## Installation

```bash
git clone https://github.com/rabbia67/urine-sediment-burden-score.git
cd urine-sediment-burden-score
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-torch-cu130.txt
pip install -r requirements-urinary-sediment.txt
```

`requirements-torch-cu130.txt` pins PyTorch and torchvision for CUDA 13.0; choose the build that matches your driver if it differs. The reported networks were trained on a single NVIDIA RTX 3090.

## Reproducing the results

### 1. Masks, patches and training

```bash
python seg/prepare_urinary_sediment.py     # paint VOC boxes into masks
python seg/01_seg_preprocessing.py         # patches, class weights, tertile labels
python seg/02_unet_training.py             # U-Net (ResNet-34)
python seg/03_segformer_training.py        # SegFormer-B2
```

`prepare_urinary_sediment.py` writes `SegmentationClass/` beside the downloaded images. Preprocessing writes patch arrays, class weights and tertile labels under `outputs/seg_results/`. Training writes checkpoints under `outputs/seg_models/`.

### 2. Evaluation

The evaluation and analysis scripts expect `unet_best.pth` and `segformer_best.pth` in `outputs/seg_models/`.

```bash
python seg/04_seg_evaluation.py --test-only
python seg/04b_ensemble_eval.py
```

### 3. Analyses

Each script is independent of the others and writes one JSON file under `outputs/seg_results/`.

| Script | Output | What it reports |
|---|---|---|
| `seg/10_score_recovery.py` | `score_recovery.json` | Infection-burden score computed from predicted masks against the score from reference masks: Pearson, Spearman, ICC(2,1), Bland–Altman limits, band agreement, quadratic weighted kappa, and a sensitivity grid over alternative weight triples |
| `seg/11_metric_audit.py --include-validation` | `metric_audit.json` | Pooled per-class Dice with false positives from absent images itemised; per-image foreground Dice excluding jointly absent classes; bootstrap confidence intervals for every paired difference; the full-image protocol applied to the 852 validation images |
| `seg/12_overlap_inference.py` | `overlap_inference.json` | Overlapping sliding-window inference with Hann-weighted aggregation and reflect padding, compared with the non-overlapping grid, including false-positive density at patch seams |
| `seg/13_checkpoint_report.py` | `checkpoint_report.json` | Validation scores stored in each selected checkpoint |
| `seg/14_fusion_weight_search.py` | `fusion_weight_search.json` | Seven combination rules besides the equal average, each selected on validation and applied once to test |
| `seg/15_nnunet_prepare.py` | nnU-Net raw dataset | The box-derived masks in nnU-Net v2 format with the official split as fold 0, and the plan, train and predict commands |
| `seg/16_multiseed_summary.py` | multi-seed summary | Aggregation of tagged runs across seeds under a matched training budget |
| `seg/17_focal_ablation.py` | `focal_ablation.json` | Comparison of the implemented focal term with the formulation of Lin et al. at the saved checkpoints |

Scripts 15 and 16 prepare experiments that require further training runs; their results are not included here.

### Matched budgets and repeated seeds

Both training scripts accept `--seed`, `--batch-size`, `--epochs`, `--min-epochs`, `--lr`, `--patience`, `--focal-mode` and `--tag`:

```bash
for s in 1 2 3; do
  python seg/02_unet_training.py      --tag matched_s$s --seed $s \
      --batch-size 4 --epochs 120 --min-epochs 120 --lr 1e-4
  python seg/03_segformer_training.py --tag matched_s$s --seed $s \
      --batch-size 4 --epochs 120 --min-epochs 120 --lr 1e-4
done
python seg/16_multiseed_summary.py --tags matched_s1 matched_s2 matched_s3
```

Each tagged run writes `outputs/seg_results/<model>_history_<tag>.json` and tags its checkpoints and figures, so several runs can coexist.

## Method summary

### Patches and loss

Patches are cut after the official image split, and a patch with less than 0.5% foreground is discarded. This leaves 6,706 training patches (stride 256), 672 validation patches (stride 512) and 210 test patches (stride 512).

Both networks minimise `0.5 Dice + 0.5 focal` with focal γ = 2 and inverse-frequency class weights. Training runs for at most 200 epochs, does not stop before epoch 100, and then stops after 30 epochs without an improvement in validation mean Dice.

| | U-Net | SegFormer-B2 |
|---|---|---|
| Initialisation | ResNet-34, ImageNet | ADE20K, head replaced with 8 classes |
| Batch size | 8 | 2 |
| Learning rate | 1×10⁻⁴ | 6×10⁻⁵ |
| Schedule | Cosine annealing with warm restarts | 5-epoch linear warm-up, then polynomial decay (power 0.9) |
| Weight decay | 1×10⁻⁴ | 1×10⁻⁴ |
| Encoder | Frozen through epoch 10, then trained at 0.1× the learning rate | Trained throughout |
| Parameters | 24,437,384 | 27,352,776 |
| Selected checkpoint | Epoch 115 | Epoch 79 |

### Metrics

- **Mean Dice** averages the seven foreground classes per image and scores a class absent from both prediction and reference as 1.
- **Binary Dice** collapses every non-background label into one foreground class and gives no such credit.
- **Pooled Dice** accumulates intersections and pixel counts over every image of the split, so false positives in images that lack a class are counted.

### Infection-burden score

Three area fractions are taken from each mask: mycete, erythrocytes and leukocytes together, and epithelium (cell plus nucleus). Each fraction is mapped through its training-set mid-rank distribution and combined with fixed weights:

```
S = 0.5 · rank(mycete) + 0.3 · rank(erythrocyte + leukocyte) + 0.2 · rank(epithelium)
```

The bands are cut at the 33.33rd and 66.67th percentiles of `S` on the training images, 0.4663 and 0.5188, and the same maps and cut-points are applied to validation and test.

## Results

All values below are produced by the scripts in this repository and stored under `outputs/seg_results/`.

### Validation patches, selected checkpoints

| Model | Selected epoch | Mean Dice | Binary Dice |
|---|---|---|---|
| U-Net (ResNet-34) | 115 | 0.9445 | 0.7923 |
| SegFormer-B2 | 79 | 0.9543 | 0.8189 |

### Full test images (268), non-overlapping windows

One score per image; ± is the standard deviation across images.

| Model | Mean Dice | Binary Dice | Pooled binary Dice |
|---|---|---|---|
| U-Net (ResNet-34) | 0.9184 ± 0.0853 | 0.7654 ± 0.1843 | 0.7878 |
| SegFormer-B2 | 0.8721 ± 0.1065 | 0.7267 ± 0.1919 | 0.7730 |
| Probability fusion | 0.9192 ± 0.0824 | 0.7905 ± 0.1544 | 0.8117 |

Paired differences in per-image binary Dice, with bootstrap 95% intervals:

| Comparison | Difference | 95% interval |
|---|---|---|
| U-Net − SegFormer-B2 | +0.0387 | 0.0139 to 0.0633 |
| Fusion − U-Net | +0.0251 | 0.0093 to 0.0416 |
| Fusion − SegFormer-B2 | +0.0638 | 0.0482 to 0.0806 |

### Per-class pooled Dice, test set

Pooled over all 268 test images. "Images" is the number of test images that contain the class.

| Class | Images | U-Net | SegFormer-B2 | Probability fusion |
|---|---|---|---|---|
| Cast | 80 | 0.6871 | 0.6622 | 0.7179 |
| Crystal | 42 | 0.8224 | 0.6736 | 0.8685 |
| Epithelial cell | 75 | 0.8172 | 0.8339 | 0.8378 |
| Epithelial nucleus | 23 | 0.6934 | 0.7162 | 0.7221 |
| Erythrocyte | 48 | 0.8463 | 0.8604 | 0.8650 |
| Leukocyte | 54 | 0.7787 | 0.7787 | 0.8100 |
| Mycete | 39 | 0.8284 | 0.8169 | 0.8511 |

### Effect of overlapping inference

Per-image binary Dice on the test images. The ordering of the two networks depends on the inference protocol.

| Model | Non-overlapping | Overlapping, Hann-weighted |
|---|---|---|
| U-Net (ResNet-34) | 0.7654 | 0.7874 |
| SegFormer-B2 | 0.7267 | 0.7989 |
| Probability fusion | 0.7905 | 0.8153 |

Per-class pooled Dice under overlapping inference:

| Class | U-Net | SegFormer-B2 | Probability fusion |
|---|---|---|---|
| Cast | 0.7259 | 0.7580 | 0.7600 |
| Crystal | 0.8430 | 0.8637 | 0.8829 |
| Epithelial cell | 0.8323 | 0.8431 | 0.8486 |
| Epithelial nucleus | 0.7107 | 0.7386 | 0.7388 |
| Erythrocyte | 0.8619 | 0.8713 | 0.8754 |
| Leukocyte | 0.8020 | 0.7893 | 0.8205 |
| Mycete | 0.8639 | 0.8728 | 0.8808 |

### Fusion rules

No rule fitted on validation improves on the equal average (per-image binary Dice, test).

| Rule | Binary Dice |
|---|---|
| Equal average | 0.7905 |
| Scalar weight (selected 0.5) | 0.7905 |
| Per-pixel maximum | 0.7904 |
| Temperature scaling (T = 0.5) | 0.7892 |
| Logit mean | 0.7890 |
| Per-class weight | 0.7876 |
| Class switch | 0.7631 |

### Recovery of the infection-burden score

Score computed from predicted masks against the score from reference masks, 268 test images, non-overlapping inference.

| Model | Pearson r | ICC(2,1) | MAE | Exact band | Within one band | Weighted κ |
|---|---|---|---|---|---|---|
| U-Net (ResNet-34) | 0.894 | 0.892 | 0.020 | 87.3% | 97.8% | 0.851 |
| SegFormer-B2 | 0.806 | 0.774 | 0.037 | 81.0% | 95.1% | 0.751 |
| Probability fusion | 0.862 | 0.850 | 0.025 | 85.4% | 96.6% | 0.812 |

The same analysis on the masks from overlapping inference (`seg/10_score_recovery.py --prediction-suffix overlap`, written to `score_recovery_overlap.json`). Which system recovers the score best depends on the inference protocol.

| Model | Pearson r | ICC(2,1) | MAE | Exact band | Within one band | Weighted κ |
|---|---|---|---|---|---|---|
| U-Net (ResNet-34) | 0.928 | 0.927 | 0.016 | 88.4% | 98.1% | 0.867 |
| SegFormer-B2 | 0.937 | 0.935 | 0.015 | 88.8% | 98.5% | 0.880 |
| Probability fusion | 0.937 | 0.936 | 0.014 | 89.6% | 98.5% | 0.884 |

### Figures

All figures are in `outputs/seg_figures/`.

| File | Content |
|---|---|
| `fig01_class_distribution.png` | Class pixel distribution |
| `fig02_severity_distribution.png` | Burden-band distribution |
| `fig03_sample_images.png` | Sample images with box-derived masks |
| `fig04_unet_training_curves.png` | U-Net training curves |
| `fig05_segformer_training_curves.png` | SegFormer-B2 training curves |
| `fig06_dice_comparison.png` | Per-class Dice comparison |
| `fig07_qualitative_comparison.png` | Qualitative predictions |
| `fig08_seg_confusion_matrices.png` | Pixel confusion matrices |
| `fig09_score_recovery_scatter.png` | Predicted against reference score |
| `fig10_score_bland_altman.png` | Bland–Altman plots of the score |
| `fig11_band_confusion.png` | Burden-band confusion matrices |
| `fig09`–`fig11` `*_overlap.png` | The three score-recovery figures under overlapping inference |
| `fig12_seam_artifacts.png` | False positives at patch seams |
| `fig13_focal_modulation.png` | Focal modulation comparison |

## Repository layout

```
seg/
  prepare_urinary_sediment.py    paint VOC boxes into masks
  01_seg_preprocessing.py        patches, class weights, tertile labels
  02_unet_training.py            U-Net training
  03_segformer_training.py       SegFormer-B2 training
  04_seg_evaluation.py           full-image test scores
  04b_ensemble_eval.py           probability fusion
  10_score_recovery.py           score from predicted masks
  11_metric_audit.py             pooling, absent classes, paired intervals
  12_overlap_inference.py        overlapping weighted sliding window
  13_checkpoint_report.py        scores stored in the checkpoints
  14_fusion_weight_search.py     alternative combination rules
  15_nnunet_prepare.py           nnU-Net v2 export
  16_multiseed_summary.py        seeds and matched budgets
  17_focal_ablation.py           focal formulation ablation
  models/losses.py               Dice and focal loss
utils/
  seg_data_utils.py              patches, augmentation, class weights
  seg_metrics.py                 Dice, pooled scores, bootstrap intervals
outputs/
  seg_results/                   JSON and CSV summaries
  seg_figures/                   figures
```

Checkpoints, patch arrays and full-image prediction arrays are excluded because of their size.

## Citation

If you use this code or these results, please cite the paper. The entry will be updated on publication.

```bibtex
@unpublished{abrar_urine_sediment_segmentation,
  title  = {Box-supervised multi-class segmentation of urine sediment microscopy:
            a {U-Net} and {SegFormer} benchmark with probability fusion and recovery
            of an image-level infection-burden score from predicted masks},
  author = {Abrar, Muhammad Faisal and Umair, M Khurram and Waheed, Rabbia and
            Muhammad, Jaysh and Ali, Sikandar and Lee, It Ee and Jan, Salman},
  note   = {Manuscript under review}
}
```

Please also credit the authors of the [Urinary Sediment Dataset](https://github.com/174614361/Urinary-Sediment-Dataset).

## License

Released under the MIT License. See [LICENSE](LICENSE).
