"""
Final MRF + GMM retinal-fluid segmentation and validation.

Run from the project root:
    python src/final_mrf_evaluation.py

Training subjects: 1-5
Validation subject: 6
The expert annotation is used ONLY for evaluation, never for ROI detection
or predicted-label generation.
"""

import os
import csv
import time
import joblib
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import maxflow

from scipy import ndimage


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = "dataset/UMN_Dataset.mat"
FLUID_MODEL_PATH = "models/fluid_gmm.pkl"
NONFLUID_MODEL_PATH = "models/nonfluid_gmm.pkl"
PRIORS_PATH = "models/class_priors.npz"

VALIDATION_SUBJECT_INDEX = 5  # Subject 6 (zero-indexed)

# Best values from the parameter-tuning experiment.
PRIOR_STRENGTH = 0.5
LAMBDA_SMOOTH = 2.0

# These settings are from the supplied automatic-ROI script.
ROW_PROFILE_SIGMA = 5.0
RETINAL_MARGIN = 15

OUTPUT_DIR = "results/final_mrf_evaluation"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMAGE_DIR, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_image(image):
    """Robust percentile normalization to [0, 1]."""
    image = np.asarray(image, dtype=np.float32)
    p1, p99 = np.percentile(image, [1, 99])
    return np.clip((image - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)


def detect_retinal_roi(image):
    """
    Detect the retinal band using image intensity only.

    This follows the user's supplied ROI procedure:
    smoothed row profile, adaptive threshold relative to baseline/peak,
    connected row region containing the peak, and a vertical margin.

    Returns:
        normalized: full normalized OCT image
        roi_image: cropped retinal-band image
        bounds: (r1, r2, c1, c2)
        retina_mask: intensity/morphology tissue mask in full coordinates
    """
    normalized = normalize_image(image)

    smooth_image = ndimage.gaussian_filter(normalized, sigma=2.0)

    row_profile = np.mean(smooth_image, axis=1)
    row_profile_smooth = ndimage.gaussian_filter(
        row_profile, sigma=ROW_PROFILE_SIGMA
    )

    peak_row = int(np.argmax(row_profile_smooth))
    baseline = float(np.percentile(row_profile_smooth, 10))
    peak_value = float(row_profile_smooth[peak_row])

    row_threshold = baseline + 0.30 * (peak_value - baseline)
    candidate_rows = row_profile_smooth > row_threshold

    row_labels, _ = ndimage.label(candidate_rows)
    peak_label = int(row_labels[peak_row])

    if peak_label == 0:
        raise ValueError(
            "Automatic retinal-band detection failed: "
            "the peak row was not part of a candidate region."
        )

    retinal_rows = np.where(row_labels == peak_label)[0]
    r1 = max(0, int(retinal_rows.min()) - RETINAL_MARGIN)
    r2 = min(
        normalized.shape[0],
        int(retinal_rows.max()) + RETINAL_MARGIN + 1
    )

    if r2 <= r1:
        raise ValueError(f"Invalid automatically detected ROI: {r1}:{r2}")

    # Reproduce the supplied script's tissue-mask construction.
    band_image = smooth_image[r1:r2, :]
    intensity_threshold = max(0.12, float(np.percentile(band_image, 35)))
    binary_mask = band_image > intensity_threshold

    structure = np.ones((5, 15), dtype=bool)
    cleaned_mask = ndimage.binary_closing(
        binary_mask, structure=structure
    )
    cleaned_mask = ndimage.binary_opening(
        cleaned_mask, structure=np.ones((3, 3), dtype=bool)
    )

    labeled_mask, number_of_components = ndimage.label(cleaned_mask)
    component_sizes = np.bincount(labeled_mask.ravel())

    if component_sizes.size:
        component_sizes[0] = 0

    minimum_size = 100
    valid_components = np.where(component_sizes >= minimum_size)[0]
    retina_mask_band = np.isin(labeled_mask, valid_components)

    retina_mask = np.zeros(normalized.shape, dtype=bool)
    retina_mask[r1:r2, :] = retina_mask_band

    roi_image = normalized[r1:r2, :]

    if roi_image.size == 0:
        raise ValueError("Automatic retinal ROI is empty.")

    return normalized, roi_image, (r1, r2, 0, normalized.shape[1]), retina_mask


def load_class_priors(path):
    """Load the priors saved by the Gaussian training script."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Run the updated Gaussian training script "
            "that saves models/class_priors.npz first."
        )

    with np.load(path) as prior_data:
        required = {"fluid_prior", "nonfluid_prior"}
        if not required.issubset(prior_data.files):
            raise ValueError(
                f"{path} must contain fluid_prior and nonfluid_prior. "
                f"Found: {prior_data.files}"
            )
        fluid_prior = float(np.asarray(prior_data["fluid_prior"]).squeeze())
        nonfluid_prior = float(np.asarray(prior_data["nonfluid_prior"]).squeeze())

    if fluid_prior <= 0 or nonfluid_prior <= 0:
        raise ValueError("Both class priors must be greater than zero.")

    total = fluid_prior + nonfluid_prior
    return fluid_prior / total, nonfluid_prior / total


def calculate_metrics(predicted, expert):
    """Calculate binary Dice, IoU, precision, and recall."""
    predicted = predicted.astype(bool)
    expert = expert.astype(bool)

    intersection = int(np.logical_and(predicted, expert).sum())
    predicted_area = int(predicted.sum())
    expert_area = int(expert.sum())

    dice = (2.0 * intersection) / (predicted_area + expert_area + 1e-8)
    iou = intersection / (
        predicted_area + expert_area - intersection + 1e-8
    )
    precision = intersection / (predicted_area + 1e-8)
    recall = intersection / (expert_area + 1e-8)

    return dice, iou, precision, recall, predicted_area, expert_area


def run_graph_cut(roi_image, fluid_gmm, nonfluid_gmm,
                  fluid_prior, nonfluid_prior):
    """
    Perform binary MRF segmentation using GMM unary costs and
    contrast-sensitive Potts pairwise costs, optimized by graph cut.
    """
    height, width = roi_image.shape
    number_of_nodes = height * width

    print(f"    ROI dimensions: {height} x {width}")
    print(f"    Graph nodes: {number_of_nodes:,}")

    # ----- Unary potentials from GMM likelihoods -----
    pixels = roi_image.reshape(-1, 1).astype(np.float64)

    fluid_log = fluid_gmm.score_samples(pixels)
    nonfluid_log = nonfluid_gmm.score_samples(pixels)

    log_fluid = (
        fluid_log + PRIOR_STRENGTH * np.log(fluid_prior + 1e-12)
    )
    log_nonfluid = (
        nonfluid_log + PRIOR_STRENGTH * np.log(nonfluid_prior + 1e-12)
    )

    log_difference = np.clip(log_fluid - log_nonfluid, -50, 50)
    fluid_probability = (
        1.0 / (1.0 + np.exp(-log_difference))
    ).reshape(height, width)

    fluid_cost = -log_fluid
    nonfluid_cost = -log_nonfluid

    # Subtract a per-pixel constant from both label costs.
    # This preserves the minimizing labeling and keeps costs nonnegative.
    minimum_cost = np.minimum(fluid_cost, nonfluid_cost)
    fluid_cost = (fluid_cost - minimum_cost).reshape(height, width)
    nonfluid_cost = (nonfluid_cost - minimum_cost).reshape(height, width)

    # ----- Contrast-sensitive pairwise potentials -----
    differences_h = np.diff(roi_image, axis=1)
    differences_v = np.diff(roi_image, axis=0)

    all_differences = np.concatenate(
        [differences_h.ravel(), differences_v.ravel()]
    )

    beta = 1.0 / (
        2.0 * float(np.mean(all_differences ** 2)) + 1e-8
    )

    horizontal_weights = (
        LAMBDA_SMOOTH * np.exp(-beta * differences_h ** 2)
    )
    vertical_weights = (
        LAMBDA_SMOOTH * np.exp(-beta * differences_v ** 2)
    )

    # ----- Build graph -----
    graph = maxflow.Graph[float](
        number_of_nodes,
        2 * number_of_nodes
    )
    nodes = graph.add_nodes(number_of_nodes)

    print("    Adding unary and pairwise graph edges...")
    for r in range(height):
        row_offset = r * width

        for c in range(width):
            idx = row_offset + c
            node = nodes[idx]

            # Source side = fluid; sink side = non-fluid.
            # PyMaxflow t-edge capacities are (source, sink).
            graph.add_tedge(
                node,
                float(nonfluid_cost[r, c]),
                float(fluid_cost[r, c])
            )

            if c + 1 < width:
                graph.add_edge(
                    node,
                    nodes[idx + 1],
                    float(horizontal_weights[r, c]),
                    float(horizontal_weights[r, c])
                )

            if r + 1 < height:
                graph.add_edge(
                    node,
                    nodes[idx + width],
                    float(vertical_weights[r, c]),
                    float(vertical_weights[r, c])
                )

    print("    Running minimum graph cut...")
    energy = float(graph.maxflow())

    predicted = np.zeros((height, width), dtype=np.uint8)
    for r in range(height):
        row_offset = r * width
        for c in range(width):
            if graph.get_segment(nodes[row_offset + c]) == 0:
                predicted[r, c] = 1

    return predicted, fluid_probability, energy, beta


def save_visualization(full_image, full_prediction, expert_mask,
                       probability_roi, bounds, scan_number, metrics):
    """Save a full-size visualization in original OCT coordinates."""
    r1, r2, c1, c2 = bounds

    fig, axes = plt.subplots(1, 4, figsize=(21, 6))

    axes[0].imshow(full_image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original OCT")

    probability_full = np.zeros(full_image.shape, dtype=np.float32)
    probability_full[r1:r2, c1:c2] = probability_roi
    axes[1].imshow(probability_full, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("GMM Fluid Probability")

    axes[2].imshow(full_image, cmap="gray", vmin=0, vmax=1)
    prediction_overlay = np.ma.masked_where(
        full_prediction == 0, full_prediction
    )
    axes[2].imshow(prediction_overlay, cmap="Reds", alpha=0.65, vmin=0, vmax=1)
    axes[2].set_title("MRF + Graph Cut Prediction")

    axes[3].imshow(full_image, cmap="gray", vmin=0, vmax=1)
    expert_overlay = np.ma.masked_where(
        expert_mask == 0, expert_mask
    )
    axes[3].imshow(expert_overlay, cmap="Greens", alpha=0.65, vmin=0, vmax=1)
    axes[3].set_title("Expert Annotation")

    dice, iou, precision, recall = metrics
    fig.suptitle(
        f"Scan {scan_number} | Dice={dice:.4f}, IoU={iou:.4f}, "
        f"Precision={precision:.4f}, Recall={recall:.4f}",
        fontsize=12
    )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    output_path = os.path.join(IMAGE_DIR, f"scan_{scan_number:02d}.png")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ============================================================
# 3. LOAD MODELS, PRIORS, AND DATASET
# ============================================================

def main():
    start_time = time.time()

    print("=" * 65)
    print("FINAL MRF + GMM RETINAL FLUID EVALUATION")
    print("=" * 65)

    print("\nLoading trained GMM models...")
    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)
    print("GMM models loaded.")

    print("\nLoading saved class priors...")
    fluid_prior, nonfluid_prior = load_class_priors(PRIORS_PATH)
    print(f"Fluid prior:     {fluid_prior:.8f}")
    print(f"Non-fluid prior: {nonfluid_prior:.8f}")

    print("\nLoading OCT dataset...")
    data = sio.loadmat(DATASET_PATH)
    subjects = data["AllSubjects"]
    masks = data["ManualFluid1"]

    images = subjects[0, VALIDATION_SUBJECT_INDEX]
    annotations = masks[0, VALIDATION_SUBJECT_INDEX]

    print(f"Validation subject: {VALIDATION_SUBJECT_INDEX + 1}")

    valid_scans = [
        i for i in range(annotations.shape[2])
        if np.any(annotations[:, :, i] == 1)
    ]

    if not valid_scans:
        raise ValueError("No annotated validation scans found.")

    print(f"Annotated scans with fluid: {len(valid_scans)}")
    print(f"Prior strength: {PRIOR_STRENGTH}")
    print(f"Lambda smoothness: {LAMBDA_SMOOTH}")

    results = []

    # ========================================================
    # 4. PROCESS EACH VALIDATION SCAN
    # ========================================================

    for position, scan_idx in enumerate(valid_scans, start=1):
        scan_number = scan_idx + 1

        print("\n" + "-" * 65)
        print(f"Processing scan {scan_number} ({position}/{len(valid_scans)})")
        print("-" * 65)

        original_image = images[:, :, scan_idx].astype(np.float32)
        expert_mask = (
            annotations[:, :, scan_idx] == 1
        ).astype(np.uint8)

        # IMPORTANT: ROI is generated from the OCT image only.
        normalized_image, roi_image, bounds, retina_mask = (
            detect_retinal_roi(original_image)
        )
        r1, r2, c1, c2 = bounds
        roi_expert = expert_mask[r1:r2, c1:c2]

        print(f"    Automatic ROI rows: {r1} to {r2}")
        print(f"    Automatic ROI shape: {roi_image.shape}")
        print("    Expert mask is used only after prediction for evaluation.")

        predicted_roi, probability_roi, energy, beta = run_graph_cut(
            roi_image,
            fluid_gmm,
            nonfluid_gmm,
            fluid_prior,
            nonfluid_prior
        )

        # Restore prediction to original full OCT dimensions.
        full_prediction = np.zeros(expert_mask.shape, dtype=np.uint8)
        full_prediction[r1:r2, c1:c2] = predicted_roi

        # Evaluate only within the automatically detected ROI.
        # This keeps the comparison consistent with the region segmented.
        dice, iou, precision, recall, pred_area, expert_area = (
            calculate_metrics(predicted_roi, roi_expert)
        )

        print("\n    SCAN METRICS")
        print(f"    Dice:      {dice:.6f}")
        print(f"    IoU:       {iou:.6f}")
        print(f"    Precision: {precision:.6f}")
        print(f"    Recall:    {recall:.6f}")
        print(f"    Predicted fluid pixels in ROI: {pred_area}")
        print(f"    Expert fluid pixels in ROI:    {expert_area}")
        print(f"    Graph energy: {energy:.6f}")
        print(f"    Beta: {beta:.8f}")

        image_path = save_visualization(
            normalized_image,
            full_prediction,
            expert_mask,
            probability_roi,
            bounds,
            scan_number,
            (dice, iou, precision, recall)
        )
        print(f"    Saved visualization: {image_path}")

        results.append([
            scan_number,
            dice,
            iou,
            precision,
            recall,
            pred_area,
            expert_area,
            energy,
            r1,
            r2
        ])

    # ========================================================
    # 5. SAVE PER-SCAN CSV
    # ========================================================

    csv_path = os.path.join(OUTPUT_DIR, "metrics.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "Scan",
            "Dice",
            "IoU",
            "Precision",
            "Recall",
            "Predicted_Fluid_Pixels_ROI",
            "Expert_Fluid_Pixels_ROI",
            "Graph_Energy",
            "ROI_Top_Row",
            "ROI_Bottom_Row"
        ])
        writer.writerows(results)

    # ========================================================
    # 6. PRINT AND SAVE MEAN METRICS
    # ========================================================

    result_array = np.asarray(results, dtype=np.float64)

    mean_dice = float(np.mean(result_array[:, 1]))
    mean_iou = float(np.mean(result_array[:, 2]))
    mean_precision = float(np.mean(result_array[:, 3]))
    mean_recall = float(np.mean(result_array[:, 4]))

    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    summary_lines = [
        "FINAL MRF + GMM VALIDATION SUMMARY",
        "=" * 45,
        f"Validation subject: {VALIDATION_SUBJECT_INDEX + 1}",
        f"Number of annotated scans: {len(results)}",
        f"Prior strength: {PRIOR_STRENGTH}",
        f"Lambda smoothness: {LAMBDA_SMOOTH}",
        f"Fluid prior: {fluid_prior:.10f}",
        f"Non-fluid prior: {nonfluid_prior:.10f}",
        "",
        f"Mean Dice: {mean_dice:.6f}",
        f"Mean IoU: {mean_iou:.6f}",
        f"Mean Precision: {mean_precision:.6f}",
        f"Mean Recall: {mean_recall:.6f}",
        "",
        "Note: Subject 6 was used for parameter tuning. These are",
        "validation/tuning results, not an independent test-set result."
    ]

    with open(summary_path, "w", encoding="utf-8") as summary_file:
        summary_file.write("\n".join(summary_lines))

    print("\n" + "=" * 65)
    print("MULTI-SCAN VALIDATION SUMMARY")
    print("=" * 65)
    print(f"Number of scans: {len(results)}")
    print(f"Mean Dice:      {mean_dice:.6f}")
    print(f"Mean IoU:       {mean_iou:.6f}")
    print(f"Mean Precision: {mean_precision:.6f}")
    print(f"Mean Recall:    {mean_recall:.6f}")
    print(f"\nMetrics CSV: {csv_path}")
    print(f"Summary:      {summary_path}")
    print(f"Images:       {IMAGE_DIR}")
    print(f"Elapsed time: {time.time() - start_time:.1f} seconds")
    print("\nFINAL MRF EVALUATION COMPLETE!")


if __name__ == "__main__":
    main()
