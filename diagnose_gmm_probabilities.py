"""
Descriptive GMM probability diagnostic for Subject 7, scans 14, 19 and 20.

Run from the project root:
    python src/diagnose_gmm_probabilities.py

This script does NOT train models, tune thresholds, or alter parameters.
It calculates the same prior-adjusted GMM posterior used by run_graph_cut()
and compares its distribution with each expert annotation. Subject 7 remains
a test set; use these results for diagnosis/reporting only, not model tuning.
"""

import os
import csv
import numpy as np
import scipy.io as sio
import joblib
import matplotlib.pyplot as plt

from final_mrf_evaluation_masked import (
    DATASET_PATH,
    FLUID_MODEL_PATH,
    NONFLUID_MODEL_PATH,
    PRIORS_PATH,
    PRIOR_STRENGTH,
    normalize_image,
    detect_retinal_tissue,
    crop_to_mask,
    load_class_priors,
)

TEST_SUBJECT_INDEX = 6
SCAN_NUMBERS = [14, 19, 20]
THRESHOLDS = [0.10, 0.25, 0.50, 0.75, 0.90]
OUTPUT_DIR = "results/gmm_probability_diagnostic_subject7"


def posterior_probability(roi_image, fluid_gmm, nonfluid_gmm,
                          fluid_prior, nonfluid_prior):
    """Match the posterior calculation inside the existing graph-cut code."""
    pixels = roi_image.reshape(-1, 1).astype(np.float64)

    fluid_log = fluid_gmm.score_samples(pixels)
    nonfluid_log = nonfluid_gmm.score_samples(pixels)

    log_fluid = fluid_log + PRIOR_STRENGTH * np.log(fluid_prior + 1e-12)
    log_nonfluid = nonfluid_log + PRIOR_STRENGTH * np.log(nonfluid_prior + 1e-12)

    log_difference = np.clip(log_fluid - log_nonfluid, -50, 50)
    return (1.0 / (1.0 + np.exp(-log_difference))).reshape(roi_image.shape)


def describe(values):
    if values.size == 0:
        return {
            "Count": 0, "Mean": float("nan"), "Median": float("nan"),
            "P90": float("nan"), "P95": float("nan"), "Maximum": float("nan")
        }
    return {
        "Count": int(values.size),
        "Mean": float(np.mean(values)),
        "Median": float(np.median(values)),
        "P90": float(np.percentile(values, 90)),
        "P95": float(np.percentile(values, 95)),
        "Maximum": float(np.max(values)),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading frozen GMM models and class priors...")
    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)
    fluid_prior, nonfluid_prior = load_class_priors(PRIORS_PATH)

    print(f"Fluid prior: {fluid_prior:.10f}")
    print(f"Non-fluid prior: {nonfluid_prior:.10f}")
    print(f"Prior strength: {PRIOR_STRENGTH}")
    print("Loading dataset...")

    data = sio.loadmat(DATASET_PATH)
    images = data["AllSubjects"][0, TEST_SUBJECT_INDEX]
    experts = [
        data["ManualFluid1"][0, TEST_SUBJECT_INDEX],
        data["ManualFluid2"][0, TEST_SUBJECT_INDEX],
    ]

    distribution_rows = []
    threshold_rows = []

    for scan_number in SCAN_NUMBERS:
        scan_idx = scan_number - 1
        normalized = normalize_image(images[:, :, scan_idx])
        full_mask = detect_retinal_tissue(normalized)

        if not np.any(full_mask):
            print(f"Scan {scan_number}: no retinal tissue detected; skipped.")
            continue

        roi_image, roi_mask, bounds = crop_to_mask(
            normalized, full_mask, margin=10
        )
        r1, r2, c1, c2 = bounds

        probability = posterior_probability(
            roi_image, fluid_gmm, nonfluid_gmm,
            fluid_prior, nonfluid_prior
        )

        valid_prob = probability[roi_mask]
        print(f"\n{'=' * 66}")
        print(f"SUBJECT 7 — SCAN {scan_number}")
        print(f"Retinal-mask pixels: {valid_prob.size:,}")
        print(f"Probability min/max: {valid_prob.min():.6f} / {valid_prob.max():.6f}")

        # Save a visual diagnostic without changing the model.
        fig, axes = plt.subplots(1, 4, figsize=(19, 5))
        axes[0].imshow(roi_image, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("OCT ROI")
        axes[1].imshow(
            np.ma.masked_where(~roi_mask, probability),
            cmap="hot", vmin=0, vmax=1
        )
        axes[1].set_title("Prior-adjusted GMM probability")

        for expert_number, annotations in enumerate(experts, start=1):
            expert_full = annotations[:, :, scan_idx] == 1
            expert_roi = expert_full[r1:r2, c1:c2] & roi_mask
            fluid_values = probability[expert_roi]
            nonfluid_values = probability[roi_mask & ~expert_roi]

            for label, values in (
                ("ExpertFluid", fluid_values),
                ("ExpertNonFluid", nonfluid_values),
            ):
                stats = describe(values)
                distribution_rows.append({
                    "Scan": scan_number,
                    "Expert": expert_number,
                    "Class": label,
                    **stats,
                })

            # Each expert's threshold counts are descriptive only.
            for threshold in THRESHOLDS:
                predicted = (probability >= threshold) & roi_mask
                tp = int(np.count_nonzero(predicted & expert_roi))
                fp = int(np.count_nonzero(predicted & ~expert_roi & roi_mask))
                fn = int(np.count_nonzero(~predicted & expert_roi))
                threshold_rows.append({
                    "Scan": scan_number,
                    "Expert": expert_number,
                    "Threshold": threshold,
                    "TP": tp, "FP": fp, "FN": fn,
                    "PredictedFluidPixels": int(np.count_nonzero(predicted)),
                })

            print(f"\nExpert {expert_number}:")
            print(f"  Expert-fluid pixels in mask: {fluid_values.size:,}")
            print(f"  Non-fluid pixels in mask: {nonfluid_values.size:,}")
            if fluid_values.size:
                print(
                    "  Fluid probability: "
                    f"mean={np.mean(fluid_values):.6f}, "
                    f"median={np.median(fluid_values):.6f}, "
                    f"P90={np.percentile(fluid_values, 90):.6f}"
                )
            if nonfluid_values.size:
                print(
                    "  Non-fluid probability: "
                    f"mean={np.mean(nonfluid_values):.6f}, "
                    f"median={np.median(nonfluid_values):.6f}, "
                    f"P90={np.percentile(nonfluid_values, 90):.6f}"
                )

            # Show Expert 1/2 annotation over the OCT in separate panels.
            axes[2 + (expert_number - 1)].imshow(
                roi_image, cmap="gray", vmin=0, vmax=1
            )
            axes[2 + (expert_number - 1)].imshow(
                np.ma.masked_where(~expert_roi, expert_roi),
                cmap="Greens", alpha=0.7, vmin=0, vmax=1
            )
            axes[2 + (expert_number - 1)].set_title(
                f"Expert {expert_number} annotation"
            )

        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        image_path = os.path.join(
            OUTPUT_DIR, f"scan_{scan_number:02d}_gmm_diagnostic.png"
        )
        plt.savefig(image_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved diagnostic image:", image_path)

    def save_csv(filename, rows):
        if not rows:
            return
        path = os.path.join(OUTPUT_DIR, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("Saved:", path)

    save_csv("probability_distributions.csv", distribution_rows)
    save_csv("threshold_counts_descriptive_only.csv", threshold_rows)

    print("\n" + "=" * 66)
    print("GMM PROBABILITY DIAGNOSTIC COMPLETE")
    print("No model parameters or thresholds were changed.")
    print("Subject 7 must remain a held-out test set.")
    print("Output folder:", OUTPUT_DIR)
    print("=" * 66)


if __name__ == "__main__":
    main()
