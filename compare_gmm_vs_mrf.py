
"""
Compare GMM-only segmentation with GMM + MRF graph-cut segmentation.

Both methods use:
- The same trained GMM models
- The same class priors
- The same automatic retinal tissue mask
- The same eight Subject 6 validation scans
- The same evaluation region

GMM-only uses a fixed posterior threshold of 0.5.
GMM + MRF uses the existing graph-cut implementation.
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
    VALIDATION_SUBJECT_INDEX,
    OUTPUT_DIR as MRF_OUTPUT_DIR,
    normalize_image,
    detect_retinal_tissue,
    crop_to_mask,
    load_class_priors,
    run_graph_cut,
    calculate_metrics,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

GMM_THRESHOLD = 0.5

OUTPUT_DIR = "results/gmm_vs_mrf_comparison"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")


def main():

    start = time.time()

    os.makedirs(IMAGE_DIR, exist_ok=True)

    print("=" * 65)
    print("GMM-ONLY vs GMM + MRF COMPARISON")
    print("=" * 65)

    # Load the same models used by the MRF evaluation
    print("\nLoading trained GMM models...")

    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)

    fluid_prior, nonfluid_prior = load_class_priors(PRIORS_PATH)

    print("Models loaded successfully.")
    print(f"Fluid prior: {fluid_prior:.8f}")
    print(f"Non-fluid prior: {nonfluid_prior:.8f}")
    print(f"GMM-only threshold: {GMM_THRESHOLD}")

    # Load dataset
    print("\nLoading OCT dataset...")

    data = sio.loadmat(DATASET_PATH)

    images = data["AllSubjects"][0, VALIDATION_SUBJECT_INDEX]
    annotations = data["ManualFluid1"][0, VALIDATION_SUBJECT_INDEX]

    scan_indices = [
        i for i in range(annotations.shape[2])
        if np.any(annotations[:, :, i] == 1)
    ]

    results = []

    for position, scan_idx in enumerate(scan_indices, start=1):

        scan_number = scan_idx + 1

        print("\n" + "-" * 65)
        print(f"[{position}/{len(scan_indices)}] Subject 6, Scan {scan_number}")
        print("-" * 65)

        # Original image and expert annotation
        original = images[:, :, scan_idx].astype(np.float32)
        normalized = normalize_image(original)

        expert = annotations[:, :, scan_idx] == 1

        # Detect retinal tissue using the same detector
        full_mask = detect_retinal_tissue(normalized)

        if not np.any(full_mask):
            print("No retinal tissue detected. Skipping scan.")
            continue

        roi_image, roi_mask, bounds = crop_to_mask(
            normalized, full_mask
        )

        r1, r2, c1, c2 = bounds
        roi_expert = expert[r1:r2, c1:c2]

        # --------------------------------------------------
        # METHOD 1: GMM ONLY
        # --------------------------------------------------

        print("Running GMM-only segmentation...")

        pixels = roi_image.reshape(-1, 1).astype(np.float64)

        fluid_log = fluid_gmm.score_samples(pixels)
        nonfluid_log = nonfluid_gmm.score_samples(pixels)

        log_fluid = (
            fluid_log
            + 0.5 * np.log(fluid_prior + 1e-12)
        )

        log_nonfluid = (
            nonfluid_log
            + 0.5 * np.log(nonfluid_prior + 1e-12)
        )

        log_difference = np.clip(
            log_fluid - log_nonfluid, -50, 50
        )

        probability = (
            1.0 / (1.0 + np.exp(-log_difference))
        ).reshape(roi_image.shape)

        # Classify pixels using the fixed threshold
        gmm_prediction = (
            (probability >= GMM_THRESHOLD) & roi_mask
        ).astype(np.uint8)

        gmm_metrics = calculate_metrics(
            gmm_prediction, roi_expert, roi_mask
        )

        # --------------------------------------------------
        # METHOD 2: GMM + MRF
        # --------------------------------------------------

        print("Running GMM + MRF graph cut...")

        mrf_prediction, mrf_probability, energy, beta = run_graph_cut(
            roi_image,
            roi_mask,
            fluid_gmm,
            nonfluid_gmm,
            fluid_prior,
            nonfluid_prior,
        )

        mrf_metrics = calculate_metrics(
            mrf_prediction, roi_expert, roi_mask
        )

        # --------------------------------------------------
        # PRINT RESULTS
        # --------------------------------------------------

        print("\nGMM ONLY:")
        print(f"Dice:      {gmm_metrics[0]:.6f}")
        print(f"IoU:       {gmm_metrics[1]:.6f}")
        print(f"Precision: {gmm_metrics[2]:.6f}")
        print(f"Recall:    {gmm_metrics[3]:.6f}")

        print("\nGMM + MRF:")
        print(f"Dice:      {mrf_metrics[0]:.6f}")
        print(f"IoU:       {mrf_metrics[1]:.6f}")
        print(f"Precision: {mrf_metrics[2]:.6f}")
        print(f"Recall:    {mrf_metrics[3]:.6f}")

        # --------------------------------------------------
        # SAVE COMPARISON IMAGE
        # --------------------------------------------------

        fig, axes = plt.subplots(1, 5, figsize=(23, 5))

        axes[0].imshow(normalized, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Original OCT")

        axes[1].imshow(roi_mask, cmap="gray")
        axes[1].set_title("Retinal Tissue Mask")

        axes[2].imshow(roi_image, cmap="gray", vmin=0, vmax=1)
        axes[2].imshow(
            np.ma.masked_where(
                gmm_prediction == 0, gmm_prediction
            ),
            cmap="Reds",
            alpha=0.7,
            vmin=0,
            vmax=1,
        )
        axes[2].set_title(
            f"GMM Only\nDice = {gmm_metrics[0]:.3f}"
        )

        axes[3].imshow(roi_image, cmap="gray", vmin=0, vmax=1)
        axes[3].imshow(
            np.ma.masked_where(
                mrf_prediction == 0, mrf_prediction
            ),
            cmap="Reds",
            alpha=0.7,
            vmin=0,
            vmax=1,
        )
        axes[3].set_title(
            f"GMM + MRF\nDice = {mrf_metrics[0]:.3f}"
        )

        axes[4].imshow(roi_image, cmap="gray", vmin=0, vmax=1)
        axes[4].imshow(
            np.ma.masked_where(
                roi_expert == 0, roi_expert
            ),
            cmap="Greens",
            alpha=0.7,
            vmin=0,
            vmax=1,
        )
        axes[4].set_title("Expert Annotation")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"Subject 6, Scan {scan_number}: "
            f"GMM vs GMM + MRF"
        )

        plt.tight_layout()

        image_path = os.path.join(
            IMAGE_DIR, f"comparison_scan_{scan_number:02d}.png"
        )

        plt.savefig(image_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print("\nComparison image saved:", image_path)

        results.append([
            scan_number,
            *gmm_metrics[:4],
            *mrf_metrics[:4],
        ])

    if not results:
        raise RuntimeError("No scans were successfully compared.")

    # --------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------

    csv_path = os.path.join(OUTPUT_DIR, "comparison_metrics.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Scan",
            "GMM_Dice",
            "GMM_IoU",
            "GMM_Precision",
            "GMM_Recall",
            "MRF_Dice",
            "MRF_IoU",
            "MRF_Precision",
            "MRF_Recall",
        ])

        writer.writerows(results)

    # --------------------------------------------------
    # MEAN METRICS
    # --------------------------------------------------

    values = np.asarray(results, dtype=float)

    gmm_means = np.mean(values[:, 1:5], axis=0)
    mrf_means = np.mean(values[:, 5:9], axis=0)

    metric_names = ["Dice", "IoU", "Precision", "Recall"]

    print("\n" + "=" * 65)
    print("FINAL COMPARISON: MEAN METRICS")
    print("=" * 65)

    print(f"{'Metric':<15}{'GMM Only':>15}{'GMM + MRF':>15}")
    print("-" * 45)

    for i, name in enumerate(metric_names):
        print(
            f"{name:<15}"
            f"{gmm_means[i]:>15.6f}"
            f"{mrf_means[i]:>15.6f}"
        )

    summary_path = os.path.join(OUTPUT_DIR, "comparison_summary.txt")

    with open(summary_path, "w", encoding="utf-8") as f:

        f.write("GMM ONLY vs GMM + MRF COMPARISON\n")
        f.write("=" * 45 + "\n")
        f.write("Validation subject: 6 (previously used for tuning)\n")
        f.write(f"Scans evaluated: {len(results)}\n")
        f.write(f"GMM-only threshold: {GMM_THRESHOLD}\n\n")

        for i, name in enumerate(metric_names):
            f.write(
                f"{name}: GMM={gmm_means[i]:.6f}, "
                f"GMM+MRF={mrf_means[i]:.6f}\n"
            )

        f.write(
            "\nThese are validation results, not independent test results.\n"
        )

    print("\nSaved CSV:", csv_path)
    print("Saved summary:", summary_path)
    print("Saved images:", IMAGE_DIR)
    print(f"\nElapsed time: {time.time() - start:.1f} seconds")
    print("\nComparison completed successfully!")


if __name__ == "__main__":
    main()
