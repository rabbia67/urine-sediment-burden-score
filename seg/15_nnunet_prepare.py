"""
15_nnunet_prepare.py
====================
Export the box-derived masks in nnU-Net v2 raw format.

nnU-Net is the standard point of reference for a biomedical segmentation task
because it derives its preprocessing, patch size, batch size and schedule from
the data rather than from a hand-chosen recipe. That makes it the baseline that
separates a result attributable to an architecture from a result attributable
to a training recipe, which matters here because the two reported networks
differ in pretraining corpus, batch size and learning-rate schedule as well as
in architecture.

This script writes the dataset in the layout nnU-Net v2 expects and prints the
commands that plan, train and predict.

The official split is preserved exactly. nnU-Net cross-validates internally on
whatever it is given as the training set, so the 4,256 training images and the
852 validation images are both placed in imagesTr and the 268 test images in
imagesTs. splits_final.json is written so that fold 0 reproduces the official
train and validation division rather than a random one; fold 0 is then the fold
to report, and the test images stay untouched until prediction.

Images are 2D RGB, so each field is written as three single-channel TIFFs,
which is the nnU-Net v2 convention for natural-image-like 2D input (_0000,
_0001, _0002 for the three channels).

Outputs
-------
<nnunet-raw>/Dataset501_UrinarySediment/
    dataset.json
    imagesTr/<case>_000{0,1,2}.tif
    labelsTr/<case>.tif
    imagesTs/<case>_000{0,1,2}.tif
    labelsTs/<case>.tif            (kept for scoring, nnU-Net ignores it)
    splits_final.json              (copy into the preprocessed directory)

Usage
-----
    python seg/15_nnunet_prepare.py --out /path/to/nnUNet_raw
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seg_data_utils import CLASS_NAMES, DATA_ROOT, NUM_CLASSES, load_split

DATASET_ID = 501
DATASET_NAME = f"Dataset{DATASET_ID}_UrinarySediment"


def write_case(image: np.ndarray, mask: np.ndarray, case_id: str,
               images_dir: Path, labels_dir: Path):
    from PIL import Image
    for channel in range(3):
        Image.fromarray(image[:, :, channel].astype(np.uint8)).save(
            images_dir / f"{case_id}_{channel:04d}.tif")
    Image.fromarray(mask.astype(np.uint8)).save(labels_dir / f"{case_id}.tif")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True,
                        help="nnUNet_raw directory, the one named by the "
                             "nnUNet_raw environment variable")
    args = parser.parse_args()

    root = Path(args.out) / DATASET_NAME
    images_tr = root / "imagesTr"
    labels_tr = root / "labelsTr"
    images_ts = root / "imagesTs"
    labels_ts = root / "labelsTs"
    for directory in (images_tr, labels_tr, images_ts, labels_ts):
        directory.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print(f"EXPORTING {DATASET_NAME}")
    print("=" * 66)

    split_cases = {}
    for split, (img_dir, lbl_dir) in (
        ("train", (images_tr, labels_tr)),
        ("val", (images_tr, labels_tr)),
        ("test", (images_ts, labels_ts)),
    ):
        print(f"\n[{split}]")
        images, masks, filenames = load_split(str(DATA_ROOT), split)
        cases = []
        for i, (image, mask, filename) in enumerate(zip(images, masks, filenames)):
            case_id = f"{split}_{Path(filename).stem}"
            write_case(image, mask, case_id, img_dir, lbl_dir)
            cases.append(case_id)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(images)}")
        split_cases[split] = cases
        print(f"  wrote {len(cases)} cases")
        del images, masks

    dataset_json = {
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0,
                   **{CLASS_NAMES[i].lower().replace(" ", "_"): i
                      for i in range(1, NUM_CLASSES)}},
        "numTraining": len(split_cases["train"]) + len(split_cases["val"]),
        "file_ending": ".tif",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
        "description": (
            "Urinary Sediment detection release with the published bounding "
            "boxes filled, smaller box keeping shared pixels. Eight classes "
            "including background."
        ),
    }
    with open(root / "dataset.json", "w") as handle:
        json.dump(dataset_json, handle, indent=2)
    print(f"\nWrote {root / 'dataset.json'}")

    # One fold whose validation set is the official validation split, so the
    # reported nnU-Net fold is comparable with the two reported networks.
    splits_final = [{
        "train": split_cases["train"],
        "val": split_cases["val"],
    }]
    with open(root / "splits_final.json", "w") as handle:
        json.dump(splits_final, handle, indent=2)
    print(f"Wrote {root / 'splits_final.json'}")

    print("\n" + "=" * 66)
    print("NEXT STEPS")
    print("=" * 66)
    print(f"""
  export nnUNet_raw={args.out}
  export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
  export nnUNet_results=/path/to/nnUNet_results

  nnUNetv2_plan_and_preprocess -d {DATASET_ID} -c 2d --verify_dataset_integrity

  # Put the official split in place of nnU-Net's random five folds, so that
  # fold 0 validates on the 852 official validation images.
  cp {root / 'splits_final.json'} $nnUNet_preprocessed/{DATASET_NAME}/splits_final.json

  nnUNetv2_train {DATASET_ID} 2d 0 --npz

  nnUNetv2_predict -i {images_ts} -o /path/to/nnunet_test_pred \\
      -d {DATASET_ID} -c 2d -f 0

  # Score the result with the same metrics as the two reported networks:
  python seg/11_metric_audit.py --models nnunet
  # after converting the predicted TIFFs to
  # outputs/seg_results/test_predictions_nnunet.npy in the official test order.

  A note on the budget: nnU-Net's default is 1000 epochs of 250 iterations,
  which is far more optimisation than the two reported runs received. For a
  comparable budget, use a shorter trainer, for example

  nnUNetv2_train {DATASET_ID} 2d 0 -tr nnUNetTrainer_250epochs --npz
""")


if __name__ == "__main__":
    main()
