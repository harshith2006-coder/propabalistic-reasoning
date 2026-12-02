"""
Independent test evaluation for Subject 7 using the frozen GMM + MRF model.

Run from the project root:
    python src/final_independent_test.py

This script:
- Reuses the existing GMM models, priors, retinal tissue detector, and graph-cut
  implementation from final_mrf_evaluation_masked.py.
- Does NOT retrain the GMMs or tune parameters on Subject 7.
- Evaluates ManualFluid1 and ManualFluid2 separately (never merges annotations).
- Uses the same fixed parameters: prior strength 0.5 and lambda smoothness 2.0.
- Saves separate CSVs, summaries, and visualizations for both experts.
"""

import os
import csv
import time

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import joblib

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

# MATLAB cell-array index 6 corresponds to Subject 7.
TEST_SUBJECT_INDEX = 6
TEST_SUBJECT_NUMBER = TEST_SUBJECT_INDEX + 1

OUTPUT_DIR = "results/final_independent_test_subject7"


def save_test_visualization(
    normalized_image,
    full_prediction,
    full_mask,
    expert_mask,
    probability_roi,
    bounds,
    scan_number,
    expert_number,
    metrics,
    output_dir,
):
    """Save a five-panel comparison for one expert annotation."""
    r1, r2, c1, c2 = bounds
    probability_full = np.zeros(normalized_image.shape, dtype=np.float32)
    probability_full[r1:r2, c1:c2] = probability_roi

    fig, axes = plt.subplots(1, 5, figsize=(24, 6))

    axes[0].imshow(normalized_image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original OCT")

    axes[1].imshow(full_mask, cmap="gray")
    axes[1].set_title("Automatic retinal mask")

    axes[2].imshow(probability_full, cmap="hot", vmin=0, vmax=1)
    axes[2].set_title("GMM fluid probability")

    axes[3].imshow(normalized_image, cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(
        np.ma.masked_where(full_prediction == 0, full_prediction),
        cmap="Reds",
        alpha=0.65,
        vmin=0,
        vmax=1,
    )
    axes[3].set_title("MRF prediction")

    axes[4].imshow(normalized_image, cmap="gray", vmin=0, vmax=1)
    axes[4].imshow(
        np.ma.masked_where(expert_mask == 0, expert_mask),
        cmap="Greens",
        alpha=0.65,
        vmin=0,
        vmax=1,
    )
    axes[4].set_title(f"Expert {expert_number} annotation")

    dice, iou, precision, recall = metrics
    fig.suptitle(
        f"Subject {TEST_SUBJECT_NUMBER}, Scan {scan_number}, Expert {expert_number} | "
        f"Dice={dice:.4f}, IoU={iou:.4f}, "
        f"Precision={precision:.4f}, Recall={recall:.4f}"
    )

    for axis in axes:
        axis.axis("off")

    plt.tight_layout()
    image_path = os.path.join(
        output_dir, f"expert_{expert_number}", f"scan_{scan_number:02d}.png"
    )
    os.makedirs(os.path.dirname(image_path), exist_ok=True)
    plt.savefig(image_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return image_path


def evaluate_expert(
    images,
    annotations,
    expert_number,
    fluid_gmm,
    nonfluid_gmm,
    fluid_prior,
    nonfluid_prior,
):
    """Evaluate every scan annotated by one expert, independently."""
    expert_output_dir = os.path.join(OUTPUT_DIR, f"expert_{expert_number}")
    os.makedirs(expert_output_dir, exist_ok=True)

    annotated_indices = [
        i for i in range(annotations.shape[2])
        if np.any(annotations[:, :, i] == 1)
    ]

    print(f"\n{'=' * 68}")
    print(f"SUBJECT {TEST_SUBJECT_NUMBER} — EXPERT {expert_number}")
    print(f"Annotated scans available: {len(annotated_indices)}")
    print(f"{'=' * 68}")

    rows = []

    for position, scan_idx in enumerate(annotated_indices, start=1):
        scan_number = scan_idx + 1
        print(
            f"\n[{position}/{len(annotated_indices)}] "
            f"Subject {TEST_SUBJECT_NUMBER}, Scan {scan_number}, "
            f"Expert {expert_number}"
        )

        original = images[:, :, scan_idx].astype(np.float32)
        normalized = normalize_image(original)
        expert = annotations[:, :, scan_idx] == 1

        # Prediction-time ROI detection uses only the OCT image.
        full_mask = detect_retinal_tissue(normalized)
        if not np.any(full_mask):
            print("WARNING: No retinal tissue detected; scan skipped.")
            continue

        roi_image, roi_mask, bounds = crop_to_mask(
            normalized, full_mask, margin=10
        )
        r1, r2, c1, c2 = bounds
        roi_expert = expert[r1:r2, c1:c2]

        total_expert = int(np.count_nonzero(expert))
        expert_inside = int(np.count_nonzero(expert & full_mask))
        coverage = 100.0 * expert_inside / max(total_expert, 1)

        prediction_roi, probability_roi, energy, beta = run_graph_cut(
            roi_image,
            roi_mask,
            fluid_gmm,
            nonfluid_gmm,
            fluid_prior,
            nonfluid_prior,
        )

        full_prediction = np.zeros(expert.shape, dtype=np.uint8)
        full_prediction[r1:r2, c1:c2] = prediction_roi
        full_prediction[~full_mask] = 0

        dice, iou, precision, recall, pred_count, expert_count = (
            calculate_metrics(prediction_roi, roi_expert, roi_mask)
        )

        print(f"Retinal-mask coverage of expert fluid: {coverage:.2f}%")
        print(f"Dice: {dice:.6f} | IoU: {iou:.6f}")
        print(f"Precision: {precision:.6f} | Recall: {recall:.6f}")
        print(f"Graph energy: {energy:.4f} | beta: {beta:.8f}")

        image_path = save_test_visualization(
            normalized,
            full_prediction,
            full_mask,
            expert,
            probability_roi,
            bounds,
            scan_number,
            expert_number,
            (dice, iou, precision, recall),
            OUTPUT_DIR,
        )
        print("Saved:", image_path)

        rows.append([
            scan_number,
            dice,
            iou,
            precision,
            recall,
            pred_count,
            expert_count,
            coverage,
            energy,
            int(np.count_nonzero(full_mask)),
        ])

    if not rows:
        print(f"No scans were successfully evaluated for Expert {expert_number}.")
        return None

    csv_path = os.path.join(expert_output_dir, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "Scan",
            "Dice",
            "IoU",
            "Precision",
            "Recall",
            "Predicted_Fluid_Pixels_In_Mask",
            "Expert_Fluid_Pixels_In_Mask",
            "Expert_Fluid_Mask_Coverage_Percent",
            "Graph_Energy",
            "Retinal_Mask_Pixels",
        ])
        writer.writerows(rows)

    values = np.asarray(rows, dtype=float)
    means = np.mean(values[:, 1:5], axis=0)

    summary_path = os.path.join(expert_output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(
            f"INDEPENDENT TEST SUMMARY — SUBJECT {TEST_SUBJECT_NUMBER}\n"
        )
        handle.write("=" * 54 + "\n")
        handle.write(f"Expert annotation: ManualFluid{expert_number}\n")
        handle.write(f"Scans evaluated: {len(rows)}\n")
        handle.write(f"Prior strength: {PRIOR_STRENGTH}\n")
        handle.write(f"Lambda smoothness: {LAMBDA_SMOOTH}\n")
        handle.write(f"Fluid prior: {fluid_prior:.10f}\n")
        handle.write(f"Non-fluid prior: {nonfluid_prior:.10f}\n\n")
        handle.write(f"Mean Dice: {means[0]:.6f}\n")
        handle.write(f"Mean IoU: {means[1]:.6f}\n")
        handle.write(f"Mean Precision: {means[2]:.6f}\n")
        handle.write(f"Mean Recall: {means[3]:.6f}\n\n")
        handle.write(
            "Subject 7 was held out from the stated GMM training "
            "subjects (1–5) and Subject 6 validation/tuning.\n"
        )
        handle.write(
            "Metrics are calculated inside the automatically detected "
            "retinal mask; expert annotations are used only for evaluation.\n"
        )

    print(f"\nExpert {expert_number} summary")
    print(f"Scans evaluated: {len(rows)}")
    print(f"Mean Dice:      {means[0]:.6f}")
    print(f"Mean IoU:       {means[1]:.6f}")
    print(f"Mean Precision: {means[2]:.6f}")
    print(f"Mean Recall:    {means[3]:.6f}")
    print("Metrics:", csv_path)
    print("Summary:", summary_path)

    return {
        "expert": expert_number,
        "scans": len(rows),
        "means": means,
        "csv_path": csv_path,
        "summary_path": summary_path,
    }


def main():
    start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 68)
    print("INDEPENDENT TEST — GMM + MRF + GRAPH CUT")
    print(f"Subject {TEST_SUBJECT_NUMBER}")
    print("=" * 68)
    print("Frozen parameters:")
    print(f"  Prior strength = {PRIOR_STRENGTH}")
    print(f"  Lambda smoothness = {LAMBDA_SMOOTH}")
    print("No model training or parameter tuning will be performed.")

    print("\nLoading previously trained GMM models and class priors...")
    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)
    fluid_prior, nonfluid_prior = load_class_priors(PRIORS_PATH)
    print(f"Fluid prior: {fluid_prior:.8f}")
    print(f"Non-fluid prior: {nonfluid_prior:.8f}")

    print("\nLoading OCT dataset...")
    data = sio.loadmat(DATASET_PATH)
    images = data["AllSubjects"][0, TEST_SUBJECT_INDEX]
    expert1_annotations = data["ManualFluid1"][0, TEST_SUBJECT_INDEX]
    expert2_annotations = data["ManualFluid2"][0, TEST_SUBJECT_INDEX]

    print("Subject image volume:", images.shape)
    print(
        "Expert 1 annotated scans:",
        sum(np.any(expert1_annotations[:, :, i] == 1)
            for i in range(expert1_annotations.shape[2])),
    )
    print(
        "Expert 2 annotated scans:",
        sum(np.any(expert2_annotations[:, :, i] == 1)
            for i in range(expert2_annotations.shape[2])),
    )

    results = []
    for expert_number, annotations in (
        (1, expert1_annotations),
        (2, expert2_annotations),
    ):
        result = evaluate_expert(
            images,
            annotations,
            expert_number,
            fluid_gmm,
            nonfluid_gmm,
            fluid_prior,
            nonfluid_prior,
        )
        if result is not None:
            results.append(result)

    if not results:
        raise RuntimeError("No independent test scans were successfully evaluated.")

    combined_summary = os.path.join(OUTPUT_DIR, "overall_summary.txt")
    with open(combined_summary, "w", encoding="utf-8") as handle:
        handle.write(
            f"INDEPENDENT TEST — SUBJECT {TEST_SUBJECT_NUMBER}\n"
        )
        handle.write("=" * 54 + "\n")
        handle.write(
            "Each expert is evaluated separately. Do not treat the two "
            "expert result sets as independent patients/scans.\n\n"
        )
        for result in results:
            means = result["means"]
            handle.write(f"Expert {result['expert']}\n")
            handle.write(f"Scans evaluated: {result['scans']}\n")
            handle.write(f"Mean Dice: {means[0]:.6f}\n")
            handle.write(f"Mean IoU: {means[1]:.6f}\n")
            handle.write(f"Mean Precision: {means[2]:.6f}\n")
            handle.write(f"Mean Recall: {means[3]:.6f}\n\n")

    print("\n" + "=" * 68)
    print("INDEPENDENT TEST COMPLETE")
    print("Overall summary:", combined_summary)
    print("Output folder:", OUTPUT_DIR)
    print(f"Elapsed time: {time.time() - start:.1f} seconds")
    print("=" * 68)


if __name__ == "__main__":
    main()
