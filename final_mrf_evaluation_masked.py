"""
Corrected GMM + MRF + Graph Cut evaluation.

Uses the SAME threshold-based retinal tissue detector as gaussian_model.py.
The expert annotation is used only for evaluation, never for ROI detection
or prediction.

Run from the project root:
    python src/final_mrf_evaluation_masked.py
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
# CONFIGURATION
# ============================================================

DATASET_PATH = "dataset/UMN_Dataset.mat"
FLUID_MODEL_PATH = "models/fluid_gmm.pkl"
NONFLUID_MODEL_PATH = "models/nonfluid_gmm.pkl"
PRIORS_PATH = "models/class_priors.npz"

VALIDATION_SUBJECT_INDEX = 5  # Subject 6
PRIOR_STRENGTH = 0.5
LAMBDA_SMOOTH = 2.0

OUTPUT_DIR = "results/final_mrf_evaluation_masked"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")


# ============================================================
# IMAGE NORMALIZATION AND ROI DETECTION
# Must match gaussian_model.py
# ============================================================

def normalize_image(image):
    image = np.asarray(image, dtype=np.float32)
    p1, p99 = np.percentile(image, [1, 99])
    return np.clip((image - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)


def detect_retinal_tissue(image):
    """Same intensity/morphology detector used by gaussian_model.py."""
    smoothed = ndimage.gaussian_filter(image, sigma=1.5)
    binary_mask = smoothed > 0.18

    cleaned = ndimage.binary_closing(
        binary_mask,
        structure=np.ones((5, 15), dtype=bool)
    )
    cleaned = ndimage.binary_fill_holes(cleaned)

    labeled, number = ndimage.label(cleaned)
    if number == 0:
        return np.zeros(image.shape, dtype=bool)

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    tissue_mask = labeled == np.argmax(sizes)

    tissue_mask = ndimage.binary_opening(
        tissue_mask,
        structure=np.ones((3, 5), dtype=bool)
    )
    return tissue_mask


def crop_to_mask(image, mask, margin=10):
    rows, cols = np.where(mask)
    if rows.size == 0 or cols.size == 0:
        raise ValueError("No retinal tissue detected; cannot create ROI.")

    r1 = max(0, int(rows.min()) - margin)
    r2 = min(image.shape[0], int(rows.max()) + margin + 1)
    c1 = max(0, int(cols.min()) - margin)
    c2 = min(image.shape[1], int(cols.max()) + margin + 1)

    return image[r1:r2, c1:c2], mask[r1:r2, c1:c2], (r1, r2, c1, c2)


# ============================================================
# PRIORS AND METRICS
# ============================================================

def load_class_priors(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing class priors: {path}")

    with np.load(path) as values:
        fluid_prior = float(np.asarray(values["fluid_prior"]).squeeze())
        nonfluid_prior = float(np.asarray(values["nonfluid_prior"]).squeeze())

    if fluid_prior <= 0 or nonfluid_prior <= 0:
        raise ValueError("Both saved class priors must be positive.")

    total = fluid_prior + nonfluid_prior
    return fluid_prior / total, nonfluid_prior / total


def calculate_metrics(predicted, expert, valid_mask):
    predicted = predicted.astype(bool) & valid_mask
    expert = expert.astype(bool) & valid_mask

    intersection = int(np.count_nonzero(predicted & expert))
    pred_count = int(np.count_nonzero(predicted))
    expert_count = int(np.count_nonzero(expert))

    dice = 2 * intersection / (pred_count + expert_count + 1e-8)
    iou = intersection / (pred_count + expert_count - intersection + 1e-8)
    precision = intersection / (pred_count + 1e-8)
    recall = intersection / (expert_count + 1e-8)

    return dice, iou, precision, recall, pred_count, expert_count


# ============================================================
# MRF + GRAPH CUT
# ============================================================

def run_graph_cut(roi_image, roi_mask, fluid_gmm, nonfluid_gmm,
                  fluid_prior, nonfluid_prior):
    """
    Source side = fluid; sink side = non-fluid.
    Pixels outside roi_mask are forced to non-fluid.
    Pairwise links are added only between valid retinal-mask neighbours.
    """
    height, width = roi_image.shape
    n_nodes = height * width

    if roi_mask.shape != roi_image.shape:
        raise ValueError("ROI image and ROI mask dimensions do not match.")
    if not np.any(roi_mask):
        raise ValueError("The cropped retinal mask is empty.")

    pixels = roi_image.reshape(-1, 1).astype(np.float64)

    fluid_log = fluid_gmm.score_samples(pixels)
    nonfluid_log = nonfluid_gmm.score_samples(pixels)

    log_fluid = fluid_log + PRIOR_STRENGTH * np.log(fluid_prior + 1e-12)
    log_nonfluid = nonfluid_log + PRIOR_STRENGTH * np.log(nonfluid_prior + 1e-12)

    log_difference = np.clip(log_fluid - log_nonfluid, -50, 50)
    probability = (1.0 / (1.0 + np.exp(-log_difference))).reshape(height, width)

    fluid_cost = -log_fluid
    nonfluid_cost = -log_nonfluid

    # Subtract the same per-pixel constant from both labels.
    minimum = np.minimum(fluid_cost, nonfluid_cost)
    fluid_cost = (fluid_cost - minimum).reshape(height, width)
    nonfluid_cost = (nonfluid_cost - minimum).reshape(height, width)

    # Contrast-sensitive Potts pairwise terms.
    diff_h = np.diff(roi_image, axis=1)
    diff_v = np.diff(roi_image, axis=0)
    all_diff = np.concatenate((diff_h.ravel(), diff_v.ravel()))
    beta = 1.0 / (2.0 * float(np.mean(all_diff ** 2)) + 1e-8)

    weight_h = LAMBDA_SMOOTH * np.exp(-beta * diff_h ** 2)
    weight_v = LAMBDA_SMOOTH * np.exp(-beta * diff_v ** 2)

    # Do not connect nodes if either endpoint is outside the retina mask.
    valid_h = roi_mask[:, :-1] & roi_mask[:, 1:]
    valid_v = roi_mask[:-1, :] & roi_mask[1:, :]
    weight_h *= valid_h
    weight_v *= valid_v

    # Force every outside-mask pixel to the non-fluid (sink) label.
    # For add_tedge(source_capacity, sink_capacity), a source assignment
    # pays sink_capacity; a sink assignment pays source_capacity.
    max_unary = max(float(fluid_cost.max()), float(nonfluid_cost.max()), 1.0)
    force_cost = (max_unary + LAMBDA_SMOOTH + 1.0) * (height + width + 1)
    fluid_cost[~roi_mask] = force_cost
    nonfluid_cost[~roi_mask] = 0.0

    graph = maxflow.Graph[float](n_nodes, 2 * n_nodes)
    nodes = graph.add_nodes(n_nodes)

    for r in range(height):
        offset = r * width
        for c in range(width):
            idx = offset + c
            graph.add_tedge(
                nodes[idx],
                float(nonfluid_cost[r, c]),
                float(fluid_cost[r, c])
            )

            if c + 1 < width and valid_h[r, c]:
                w = float(weight_h[r, c])
                graph.add_edge(nodes[idx], nodes[idx + 1], w, w)

            if r + 1 < height and valid_v[r, c]:
                w = float(weight_v[r, c])
                graph.add_edge(nodes[idx], nodes[idx + width], w, w)

    energy = float(graph.maxflow())

    prediction = np.zeros((height, width), dtype=np.uint8)
    for r in range(height):
        offset = r * width
        for c in range(width):
            if roi_mask[r, c] and graph.get_segment(nodes[offset + c]) == 0:
                prediction[r, c] = 1

    probability[~roi_mask] = 0.0
    return prediction, probability, energy, beta


# ============================================================
# VISUALIZATION
# ============================================================

def save_visualization(full_image, full_prediction, full_mask, expert,
                       probability_roi, bounds, scan_number, metrics):
    r1, r2, c1, c2 = bounds
    probability_full = np.zeros(full_image.shape, dtype=np.float32)
    probability_full[r1:r2, c1:c2] = probability_roi

    fig, axes = plt.subplots(1, 5, figsize=(24, 6))
    axes[0].imshow(full_image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original OCT")

    axes[1].imshow(full_mask, cmap="gray")
    axes[1].set_title("Automatic retinal mask")

    axes[2].imshow(probability_full, cmap="hot", vmin=0, vmax=1)
    axes[2].set_title("GMM fluid probability")

    axes[3].imshow(full_image, cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(
        np.ma.masked_where(full_prediction == 0, full_prediction),
        cmap="Reds", alpha=0.65, vmin=0, vmax=1
    )
    axes[3].set_title("Masked MRF prediction")

    axes[4].imshow(full_image, cmap="gray", vmin=0, vmax=1)
    axes[4].imshow(
        np.ma.masked_where(expert == 0, expert),
        cmap="Greens", alpha=0.65, vmin=0, vmax=1
    )
    axes[4].set_title("Expert annotation")

    dice, iou, precision, recall = metrics
    fig.suptitle(
        f"Subject 6, Scan {scan_number} | "
        f"Dice={dice:.4f}, IoU={iou:.4f}, "
        f"Precision={precision:.4f}, Recall={recall:.4f}"
    )
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    path = os.path.join(IMAGE_DIR, f"scan_{scan_number:02d}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    start = time.time()
    os.makedirs(IMAGE_DIR, exist_ok=True)

    print("=" * 68)
    print("MASK-ENFORCED GMM + MRF + GRAPH CUT VALIDATION")
    print("=" * 68)

    print("\nLoading GMM models and class priors...")
    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)
    fluid_prior, nonfluid_prior = load_class_priors(PRIORS_PATH)
    print(f"Fluid prior: {fluid_prior:.8f}")
    print(f"Non-fluid prior: {nonfluid_prior:.8f}")
    print(f"Prior strength: {PRIOR_STRENGTH}")
    print(f"Lambda smoothness: {LAMBDA_SMOOTH}")

    print("\nLoading OCT dataset...")
    data = sio.loadmat(DATASET_PATH)
    images = data["AllSubjects"][0, VALIDATION_SUBJECT_INDEX]
    annotations = data["ManualFluid1"][0, VALIDATION_SUBJECT_INDEX]

    scan_indices = [
        i for i in range(annotations.shape[2])
        if np.any(annotations[:, :, i] == 1)
    ]
    if not scan_indices:
        raise ValueError("No annotated scans found for validation subject.")

    results = []

    for position, scan_idx in enumerate(scan_indices, start=1):
        scan_number = scan_idx + 1
        print(f"\n[{position}/{len(scan_indices)}] Subject 6, Scan {scan_number}")

        original = images[:, :, scan_idx].astype(np.float32)
        normalized = normalize_image(original)
        expert = (annotations[:, :, scan_idx] == 1)

        # ROI is detected from the OCT image only.
        full_mask = detect_retinal_tissue(normalized)
        if not np.any(full_mask):
            print("No tissue detected; scan skipped.")
            continue

        roi_image, roi_mask, bounds = crop_to_mask(normalized, full_mask)
        r1, r2, c1, c2 = bounds
        roi_expert = expert[r1:r2, c1:c2]

        total_expert = int(np.count_nonzero(expert))
        expert_inside = int(np.count_nonzero(expert & full_mask))
        coverage = 100.0 * expert_inside / (total_expert + 1e-8)

        print(f"ROI crop shape: {roi_image.shape}")
        print(f"Retinal mask area: {100*np.mean(full_mask):.2f}% of full image")
        print(f"Expert-fluid coverage by mask: {coverage:.2f}%")

        prediction_roi, probability_roi, energy, beta = run_graph_cut(
            roi_image, roi_mask, fluid_gmm, nonfluid_gmm,
            fluid_prior, nonfluid_prior
        )

        # Restore prediction to full image coordinates.
        full_prediction = np.zeros(expert.shape, dtype=np.uint8)
        full_prediction[r1:r2, c1:c2] = prediction_roi
        full_prediction[~full_mask] = 0

        # Metrics are computed only inside the automatic retinal mask.
        dice, iou, precision, recall, pred_count, expert_count = (
            calculate_metrics(prediction_roi, roi_expert, roi_mask)
        )

        print(f"Dice: {dice:.6f} | IoU: {iou:.6f}")
        print(f"Precision: {precision:.6f} | Recall: {recall:.6f}")
        print(f"Predicted fluid pixels in mask: {pred_count}")
        print(f"Expert fluid pixels in mask: {expert_count}")
        print(f"Graph energy: {energy:.4f} | beta: {beta:.8f}")

        image_path = save_visualization(
            normalized, full_prediction, full_mask, expert,
            probability_roi, bounds, scan_number,
            (dice, iou, precision, recall)
        )
        print("Saved:", image_path)

        results.append([
            scan_number, dice, iou, precision, recall,
            pred_count, expert_count, coverage, energy,
            int(np.count_nonzero(full_mask))
        ])

    if not results:
        raise RuntimeError("No scans were successfully evaluated.")

    csv_path = os.path.join(OUTPUT_DIR, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Scan", "Dice", "IoU", "Precision", "Recall",
            "Predicted_Fluid_Pixels_In_Mask",
            "Expert_Fluid_Pixels_In_Mask",
            "Expert_Fluid_Mask_Coverage_Percent",
            "Graph_Energy", "Retinal_Mask_Pixels"
        ])
        writer.writerows(results)

    values = np.asarray(results, dtype=float)
    means = np.mean(values[:, 1:5], axis=0)

    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("MASK-ENFORCED GMM + MRF VALIDATION SUMMARY\n")
        f.write("=" * 48 + "\n")
        f.write("Validation subject: 6 (previously used for tuning)\n")
        f.write(f"Scans evaluated: {len(results)}\n")
        f.write(f"Prior strength: {PRIOR_STRENGTH}\n")
        f.write(f"Lambda smoothness: {LAMBDA_SMOOTH}\n")
        f.write(f"Fluid prior: {fluid_prior:.10f}\n")
        f.write(f"Non-fluid prior: {nonfluid_prior:.10f}\n\n")
        f.write(f"Mean Dice: {means[0]:.6f}\n")
        f.write(f"Mean IoU: {means[1]:.6f}\n")
        f.write(f"Mean Precision: {means[2]:.6f}\n")
        f.write(f"Mean Recall: {means[3]:.6f}\n\n")
        f.write("These are validation results, not independent test results.\n")

    print("\n" + "=" * 68)
    print("MASK-ENFORCED VALIDATION SUMMARY")
    print("=" * 68)
    print(f"Scans evaluated: {len(results)}")
    print(f"Mean Dice:      {means[0]:.6f}")
    print(f"Mean IoU:       {means[1]:.6f}")
    print(f"Mean Precision: {means[2]:.6f}")
    print(f"Mean Recall:    {means[3]:.6f}")
    print("Metrics:", csv_path)
    print("Summary:", summary_path)
    print("Images:", IMAGE_DIR)
    print(f"Elapsed: {time.time() - start:.1f} seconds")
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
