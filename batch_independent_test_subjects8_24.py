"""Batch held-out evaluation for Subjects 8-24 using the frozen GMM + MRF model.

Run from the project root:
    python src/batch_independent_test_subjects8_24.py

This script reuses the existing implementation in
final_mrf_evaluation_masked.py. It does not train models or tune parameters.
ManualFluid1 and ManualFluid2 are evaluated separately.
"""

import os
import csv
import time
import joblib
import numpy as np
import scipy.io as sio

from final_mrf_evaluation_masked import (
    DATASET_PATH,
    FLUID_MODEL_PATH,
    NONFLUID_MODEL_PATH,
    PRIORS_PATH,
    PRIOR_STRENGTH,
    LAMBDA_SMOOTH,
    normalize_image,
    detect_retinal_tissue,
    crop_to_mask,
    load_class_priors,
    run_graph_cut,
    calculate_metrics,
)

# MATLAB cell-array indices: 7..23 correspond to Subjects 8..24.
TEST_SUBJECT_INDICES = range(7, 24)
EXPERTS = ((1, "ManualFluid1"), (2, "ManualFluid2"))
OUTPUT_DIR = "results/final_independent_test_subjects8_24"


def get_annotated_scan_indices(annotations):
    """Return scans containing positive expert-fluid labels."""
    if annotations.ndim != 3:
        raise ValueError(f"Expected 3-D annotation volume, got {annotations.shape}")
    return [i for i in range(annotations.shape[2]) if np.any(annotations[:, :, i] == 1)]


def evaluate_one_scan(image, expert_annotation, fluid_gmm, nonfluid_gmm,
                      fluid_prior, nonfluid_prior):
    """Run the frozen pipeline on one scan and return metrics and diagnostics."""
    normalized = normalize_image(image.astype(np.float32))
    expert = expert_annotation == 1

    # The retinal ROI is determined from the OCT image only.
    full_mask = detect_retinal_tissue(normalized)
    if not np.any(full_mask):
        return None, "No retinal tissue detected"

    roi_image, roi_mask, bounds = crop_to_mask(normalized, full_mask, margin=10)
    r1, r2, c1, c2 = bounds
    roi_expert = expert[r1:r2, c1:c2]

    prediction_roi, probability_roi, energy, beta = run_graph_cut(
        roi_image, roi_mask, fluid_gmm, nonfluid_gmm,
        fluid_prior, nonfluid_prior,
    )

    dice, iou, precision, recall, pred_count, expert_count = calculate_metrics(
        prediction_roi, roi_expert, roi_mask
    )

    total_expert = int(np.count_nonzero(expert))
    expert_inside = int(np.count_nonzero(expert & full_mask))
    coverage = 100.0 * expert_inside / max(total_expert, 1)

    # Counts for pooled (pixel-level) metrics, restricted to the same retinal mask.
    pred_valid = prediction_roi.astype(bool) & roi_mask
    expert_valid = roi_expert.astype(bool) & roi_mask
    tp = int(np.count_nonzero(pred_valid & expert_valid))
    fp = int(np.count_nonzero(pred_valid & ~expert_valid & roi_mask))
    fn = int(np.count_nonzero(~pred_valid & expert_valid & roi_mask))
    tn = int(np.count_nonzero(~pred_valid & ~expert_valid & roi_mask))

    return {
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "Predicted_Fluid_Pixels_In_Mask": pred_count,
        "Expert_Fluid_Pixels_In_Mask": expert_count,
        "Expert_Fluid_Mask_Coverage_Percent": coverage,
        "Graph_Energy": energy,
        "Beta": beta,
        "Retinal_Mask_Pixels": int(np.count_nonzero(full_mask)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "ROI_Height": int(roi_image.shape[0]),
        "ROI_Width": int(roi_image.shape[1]),
    }, None


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    """Return macro scan means and pooled pixel-level metrics."""
    metric_names = ("Dice", "IoU", "Precision", "Recall")
    macro = {
        name: float(np.mean([r[name] for r in rows]))
        for name in metric_names
    } if rows else {name: float("nan") for name in metric_names}

    tp = sum(r["TP"] for r in rows)
    fp = sum(r["FP"] for r in rows)
    fn = sum(r["FN"] for r in rows)
    tn = sum(r["TN"] for r in rows)
    pooled = {
        "Dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "IoU": tp / max(tp + fp + fn, 1),
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
    }
    return macro, pooled, {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def main():
    started = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 76)
    print("FROZEN GMM + MRF BATCH INDEPENDENT EVALUATION — SUBJECTS 8–24")
    print("=" * 76)
    print(f"Prior strength: {PRIOR_STRENGTH}")
    print(f"Lambda smoothness: {LAMBDA_SMOOTH}")
    print("No GMM training or parameter tuning will be performed.")

    print("\nLoading the existing trained models and class priors...")
    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)
    fluid_prior, nonfluid_prior = load_class_priors(PRIORS_PATH)
    print(f"Fluid prior: {fluid_prior:.10f}")
    print(f"Non-fluid prior: {nonfluid_prior:.10f}")

    print("\nLoading OCT dataset...")
    data = sio.loadmat(DATASET_PATH)
    all_images = data["AllSubjects"][0]

    all_rows = []
    skipped_rows = []
    subject_summary_rows = []
    expert_summary_rows = []

    for subject_index in TEST_SUBJECT_INDICES:
        subject_number = subject_index + 1
        images = np.asarray(all_images[subject_index])
        print(f"\n{'=' * 68}\nSUBJECT {subject_number:02d} — volume {images.shape}\n{'=' * 68}")

        for expert_number, annotation_key in EXPERTS:
            annotations = np.asarray(data[annotation_key][0, subject_index])
            scan_indices = get_annotated_scan_indices(annotations)
            print(f"\nExpert {expert_number}: {len(scan_indices)} annotated scans")
            expert_rows = []

            for position, scan_index in enumerate(scan_indices, start=1):
                scan_number = scan_index + 1
                print(f"  [{position}/{len(scan_indices)}] Scan {scan_number:02d} ...", end=" ", flush=True)
                result, error = evaluate_one_scan(
                    images[:, :, scan_index], annotations[:, :, scan_index],
                    fluid_gmm, nonfluid_gmm, fluid_prior, nonfluid_prior,
                )
                if result is None:
                    print(f"SKIPPED ({error})")
                    skipped_rows.append({
                        "Subject": subject_number,
                        "Expert": expert_number,
                        "Scan": scan_number,
                        "Reason": error,
                    })
                    continue

                row = {"Subject": subject_number, "Expert": expert_number,
                       "Scan": scan_number, **result}
                expert_rows.append(row)
                all_rows.append(row)
                print(f"Dice={result['Dice']:.4f}, IoU={result['IoU']:.4f}, "
                      f"coverage={result['Expert_Fluid_Mask_Coverage_Percent']:.2f}%")

            if expert_rows:
                macro, pooled, counts = summarize(expert_rows)
                subject_summary_rows.append({
                    "Subject": subject_number,
                    "Expert": expert_number,
                    "Scans_Evaluated": len(expert_rows),
                    **{f"Macro_Mean_{k}": v for k, v in macro.items()},
                    **{f"Pooled_{k}": v for k, v in pooled.items()},
                    **counts,
                })
                expert_summary_rows.append({
                    "Expert": expert_number,
                    "Subject": subject_number,
                    "Scans_Evaluated": len(expert_rows),
                    **macro,
                })

    detail_fields = [
        "Subject", "Expert", "Scan", "Dice", "IoU", "Precision", "Recall",
        "Predicted_Fluid_Pixels_In_Mask", "Expert_Fluid_Pixels_In_Mask",
        "Expert_Fluid_Mask_Coverage_Percent", "Graph_Energy", "Beta",
        "Retinal_Mask_Pixels", "TP", "FP", "FN", "TN", "ROI_Height", "ROI_Width",
    ]
    write_csv(os.path.join(OUTPUT_DIR, "all_scan_metrics.csv"), all_rows, detail_fields)

    subject_fields = [
        "Subject", "Expert", "Scans_Evaluated",
        "Macro_Mean_Dice", "Macro_Mean_IoU", "Macro_Mean_Precision", "Macro_Mean_Recall",
        "Pooled_Dice", "Pooled_IoU", "Pooled_Precision", "Pooled_Recall",
        "TP", "FP", "FN", "TN",
    ]
    write_csv(os.path.join(OUTPUT_DIR, "subject_expert_summary.csv"), subject_summary_rows, subject_fields)
    write_csv(os.path.join(OUTPUT_DIR, "skipped_scans.csv"), skipped_rows,
              ["Subject", "Expert", "Scan", "Reason"])

    # Per-expert summaries across all evaluated scans. These are macro averages
    # over scans, not averages over independent patients.
    for expert_number, _ in EXPERTS:
        rows = [r for r in all_rows if r["Expert"] == expert_number]
        if rows:
            macro, pooled, counts = summarize(rows)
            print(f"\nEXPERT {expert_number} — ALL SUBJECTS 8–24")
            print(f"Scans: {len(rows)}")
            for name in ("Dice", "IoU", "Precision", "Recall"):
                print(f"Macro mean {name}: {macro[name]:.6f} | Pooled {name}: {pooled[name]:.6f}")

    if all_rows:
        macro, pooled, counts = summarize(all_rows)
        summary_path = os.path.join(OUTPUT_DIR, "overall_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("FROZEN GMM + MRF EVALUATION — SUBJECTS 8–24\n")
            f.write("=" * 58 + "\n")
            f.write("Parameters were not retrained or tuned in this script.\n")
            f.write(f"Prior strength: {PRIOR_STRENGTH}\nLambda smoothness: {LAMBDA_SMOOTH}\n")
            f.write(f"Fluid prior: {fluid_prior:.10f}\nNon-fluid prior: {nonfluid_prior:.10f}\n")
            f.write(f"Total expert-scan evaluations: {len(all_rows)}\n")
            f.write(f"Skipped scans: {len(skipped_rows)}\n\n")
            f.write("Combined scan-macro means (expert-scan observations):\n")
            for name, value in macro.items():
                f.write(f"{name}: {value:.6f}\n")
            f.write("\nCombined pooled pixel metrics:\n")
            for name, value in pooled.items():
                f.write(f"{name}: {value:.6f}\n")
            f.write("\nConfusion counts pooled over evaluated expert-scan observations:\n")
            for name, value in counts.items():
                f.write(f"{name}: {value}\n")
            f.write("\nIMPORTANT: the two expert annotations are evaluated separately.\n")
            f.write("They are not independent subjects, and pooled expert-scan metrics\n")
            f.write("must not be described as independent-patient estimates.\n")
            f.write("Confirm from project records that Subjects 8–24 were not used in\n")
            f.write("any earlier model development before calling them held-out test data.\n")
        print(f"\nSaved overall summary: {summary_path}")
    else:
        print("\nNo scans were successfully evaluated.")

    print("\nSaved outputs:")
    print(f"  {OUTPUT_DIR}/all_scan_metrics.csv")
    print(f"  {OUTPUT_DIR}/subject_expert_summary.csv")
    print(f"  {OUTPUT_DIR}/skipped_scans.csv")
    print(f"  {OUTPUT_DIR}/overall_summary.txt")
    print(f"Elapsed time: {time.time() - started:.1f} seconds")
    print("Batch evaluation finished.")


if __name__ == "__main__":
    main()
