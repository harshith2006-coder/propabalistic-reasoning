"""
Diagnostic confusion counts for Subject 7, scans 14, 19 and 20.

Run from the project root:
    python src/diagnose_subject7_scans.py

This reuses the frozen GMM + MRF model and the same image-only retinal mask.
It does not train models or change parameters. Expert annotations are used
only to calculate evaluation counts.
"""

import os
import csv
import numpy as np
import scipy.io as sio
import joblib

from final_mrf_evaluation_masked import (
    DATASET_PATH,
    FLUID_MODEL_PATH,
    NONFLUID_MODEL_PATH,
    PRIORS_PATH,
    normalize_image,
    detect_retinal_tissue,
    crop_to_mask,
    load_class_priors,
    run_graph_cut,
)

TEST_SUBJECT_INDEX = 6       # Subject 7 (zero-based MATLAB cell index)
SCAN_NUMBERS = [14, 19, 20]  # Human-readable, one-based scan numbers
OUTPUT_DIR = "results/diagnostic_subject7_scans_14_19_20"


def count_confusion(prediction, ground_truth, evaluation_mask):
    """Count TP, FP and FN only inside the detected retinal mask."""
    pred = (prediction == 1) & evaluation_mask
    truth = (ground_truth == 1) & evaluation_mask

    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth & evaluation_mask))
    fn = int(np.count_nonzero(~pred & truth & evaluation_mask))
    tn = int(np.count_nonzero(~pred & ~truth & evaluation_mask))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    dice = (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Predicted_Fluid_Pixels": tp + fp,
        "Expert_Fluid_Pixels": tp + fn,
        "Dice": dice, "IoU": iou,
        "Precision": precision, "Recall": recall,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading frozen GMM models and class priors...")
    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)
    fluid_prior, nonfluid_prior = load_class_priors(PRIORS_PATH)

    print("Loading dataset...")
    data = sio.loadmat(DATASET_PATH)
    images = data["AllSubjects"][0, TEST_SUBJECT_INDEX]
    expert_annotations = [
        data["ManualFluid1"][0, TEST_SUBJECT_INDEX],
        data["ManualFluid2"][0, TEST_SUBJECT_INDEX],
    ]

    rows = []

    for scan_number in SCAN_NUMBERS:
        scan_idx = scan_number - 1
        image = normalize_image(images[:, :, scan_idx])

        # ROI is derived from the OCT image only, not from expert labels.
        full_mask = detect_retinal_tissue(image)
        if not np.any(full_mask):
            print(f"Scan {scan_number}: no retinal mask detected; skipped.")
            continue

        roi_image, roi_mask, bounds = crop_to_mask(image, full_mask, margin=10)
        r1, r2, c1, c2 = bounds

        prediction_roi, probability_roi, energy, beta = run_graph_cut(
            roi_image,
            roi_mask,
            fluid_gmm,
            nonfluid_gmm,
            fluid_prior,
            nonfluid_prior,
        )

        for expert_number, annotations in enumerate(expert_annotations, start=1):
            expert_full = annotations[:, :, scan_idx] == 1
            expert_roi = expert_full[r1:r2, c1:c2]

            counts = count_confusion(
                prediction_roi.astype(bool),
                expert_roi,
                roi_mask.astype(bool),
            )

            total_expert = int(np.count_nonzero(expert_full))
            covered_expert = int(np.count_nonzero(expert_full & full_mask))
            coverage = 100.0 * covered_expert / total_expert if total_expert else 0.0

            row = {
                "Subject": 7,
                "Scan": scan_number,
                "Expert": expert_number,
                **counts,
                "Expert_Fluid_Pixels_Whole_Image": total_expert,
                "Expert_Fluid_Pixels_Inside_Retinal_Mask": covered_expert,
                "Retinal_Mask_Coverage_Percent": coverage,
                "Graph_Energy": float(energy),
                "Beta": float(beta),
            }
            rows.append(row)

            print(
                f"\nScan {scan_number} | Expert {expert_number}\n"
                f"  TP={counts['TP']:,}  FP={counts['FP']:,}  "
                f"FN={counts['FN']:,}  TN={counts['TN']:,}\n"
                f"  Predicted fluid pixels={counts['Predicted_Fluid_Pixels']:,}\n"
                f"  Expert fluid pixels inside mask={counts['Expert_Fluid_Pixels']:,}\n"
                f"  Dice={counts['Dice']:.6f}  "
                f"Precision={counts['Precision']:.6f}  "
                f"Recall={counts['Recall']:.6f}\n"
                f"  Expert-mask coverage={coverage:.2f}%"
            )

    if not rows:
        raise RuntimeError("No scan/expert combinations were evaluated.")

    csv_path = os.path.join(OUTPUT_DIR, "confusion_counts.csv")
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 65)
    print("DIAGNOSTIC COMPLETE")
    print("CSV saved to:", csv_path)
    print("Output folder:", OUTPUT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
