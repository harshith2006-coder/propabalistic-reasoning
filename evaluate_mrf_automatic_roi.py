import os
import csv
import joblib
import scipy.io as sio
import numpy as np
import maxflow
import matplotlib.pyplot as plt

from scipy import ndimage


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "dataset/UMN_Dataset.mat"
FLUID_MODEL_PATH = "models/fluid_gmm.pkl"
NONFLUID_MODEL_PATH = "models/nonfluid_gmm.pkl"

VALIDATION_SUBJECT_INDEX = 5   # Subject 6; subjects 1-5 train GMMs
TRAINING_SUBJECTS = range(5)

PRIOR_STRENGTH = 1.0
LAMBDA_SMOOTH = 1.0

OUTPUT_DIR = "results/automatic_roi_validation"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")


# ============================================================
# 1. AUTOMATIC RETINAL ROI DETECTION
# ============================================================

def detect_retinal_roi(image):
    """
    Detect a retinal band from the OCT image only.

    IMPORTANT:
    - Does not use the expert fluid annotation.
    - Returns the cropped image and its row/column boundaries.
    - The current implementation uses a smoothed vertical intensity
      profile to estimate the retinal band, then adds a small margin.
    """

    image = np.asarray(image, dtype=np.float32)

    # Robust intensity normalization
    p1, p99 = np.percentile(image, [1, 99])
    normalized = np.clip(
        (image - p1) / (p99 - p1 + 1e-8),
        0.0,
        1.0
    )

    # Suppress speckle noise while preserving the broad retinal band
    smoothed = ndimage.gaussian_filter(normalized, sigma=(2.0, 5.0))

    # Average brightness for each image row
    row_profile = np.mean(smoothed, axis=1)
    row_profile = ndimage.gaussian_filter1d(row_profile, sigma=4.0)

    # Estimate the retinal band using a threshold relative to the
    # strongest row response. A small absolute floor avoids selecting
    # very dark background rows.
    peak = float(np.max(row_profile))
    threshold = max(0.025, 0.18 * peak)

    candidate_rows = np.where(row_profile >= threshold)[0]

    if candidate_rows.size == 0:
        raise ValueError(
            "Automatic retinal ROI detection failed: no candidate rows. "
            "Inspect the image or adjust the row-profile threshold."
        )

    # Keep the broad vertical extent of the detected retinal signal.
    top = int(candidate_rows.min())
    bottom = int(candidate_rows.max()) + 1

    # Add a margin so the ROI includes the full retinal layers and
    # nearby context. This margin is independent of the expert mask.
    vertical_margin = 12
    r1 = max(0, top - vertical_margin)
    r2 = min(normalized.shape[0], bottom + vertical_margin)

    # The OCT B-scan spans the full horizontal field of view.
    c1 = 0
    c2 = normalized.shape[1]

    roi = normalized[r1:r2, c1:c2]

    if roi.size == 0 or roi.shape[0] < 10:
        raise ValueError(
            f"Automatic retinal ROI is invalid: resulting shape {roi.shape}"
        )

    return normalized, roi, (r1, r2, c1, c2), row_profile, threshold


# ============================================================
# 2. LOAD TRAINED GMM MODELS
# ============================================================

print("Loading trained GMM models...")

fluid_gmm = joblib.load(FLUID_MODEL_PATH)
nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)

print("GMM models loaded successfully!")


# ============================================================
# 3. LOAD OCT DATASET
# ============================================================

print("\nLoading OCT dataset...")

data = sio.loadmat(DATASET_PATH)
subjects = data["AllSubjects"]
masks = data["ManualFluid1"]

subject_idx = VALIDATION_SUBJECT_INDEX
images = subjects[0, subject_idx]
annotations = masks[0, subject_idx]

print("Validation subject:", subject_idx + 1)


# ============================================================
# 4. ESTIMATE CLASS PRIORS FROM TRAINING SUBJECTS ONLY
# ============================================================

print("\nEstimating class priors from training subjects...")

total_fluid_pixels = 0
total_roi_pixels = 0

for s in TRAINING_SUBJECTS:
    train_masks = masks[0, s]

    for scan in range(train_masks.shape[2]):
        train_mask = train_masks[:, :, scan]
        rows, cols = np.where(train_mask == 1)

        if rows.size == 0:
            continue

        # This is used only to estimate the training class frequency.
        # No validation annotation is used here.
        margin = 40
        r1 = max(0, int(rows.min()) - margin)
        r2 = min(train_mask.shape[0], int(rows.max()) + margin + 1)
        c1 = max(0, int(cols.min()) - margin)
        c2 = min(train_mask.shape[1], int(cols.max()) + margin + 1)

        training_crop = train_mask[r1:r2, c1:c2]
        total_fluid_pixels += int(np.sum(training_crop == 1))
        total_roi_pixels += int(training_crop.size)

if total_roi_pixels == 0:
    raise ValueError("Could not estimate class priors from training subjects.")

fluid_prior = total_fluid_pixels / total_roi_pixels
nonfluid_prior = 1.0 - fluid_prior

# Avoid log(0) in case a class is absent in the training sample.
fluid_prior = float(np.clip(fluid_prior, 1e-8, 1.0 - 1e-8))
nonfluid_prior = float(np.clip(nonfluid_prior, 1e-8, 1.0 - 1e-8))

print("Fluid prior:", fluid_prior)
print("Non-fluid prior:", nonfluid_prior)


# ============================================================
# 5. CREATE OUTPUT DIRECTORIES AND FIND VALIDATION SCANS
# ============================================================

os.makedirs(IMAGE_DIR, exist_ok=True)

valid_scans = [
    i for i in range(annotations.shape[2])
    if np.any(annotations[:, :, i] == 1)
]

print("\nNumber of annotated validation scans:", len(valid_scans))

if not valid_scans:
    raise ValueError("No annotated validation scans found for this subject.")


# ============================================================
# 6. PROCESS EACH VALIDATION SCAN
# ============================================================

results = []

for scan_idx in valid_scans:
    print("\n" + "=" * 55)
    print("Processing scan:", scan_idx + 1)
    print("=" * 55)

    raw_image = images[:, :, scan_idx].astype(np.float32)
    expert_mask_full = annotations[:, :, scan_idx].astype(np.uint8)

    # --------------------------------------------------------
    # 6A. AUTOMATIC ROI: IMAGE ONLY
    # --------------------------------------------------------

    print("Detecting retinal ROI automatically...")

    normalized_image, roi_image, bounds, row_profile, roi_threshold = (
        detect_retinal_roi(raw_image)
    )

    r1, r2, c1, c2 = bounds

    # The expert mask is cropped using the image-derived coordinates
    # only after ROI detection. It is used solely for evaluation.
    roi_expert = expert_mask_full[r1:r2, c1:c2]

    height, width = roi_image.shape

    print("Automatic ROI boundaries:", bounds)
    print("Automatic ROI shape:", roi_image.shape)
    print("Expert mask used only for evaluation.")

    # --------------------------------------------------------
    # 6B. GMM UNARY POTENTIALS
    # --------------------------------------------------------

    print("Calculating unary potentials...")

    pixels = roi_image.reshape(-1, 1)

    fluid_log = fluid_gmm.score_samples(pixels)
    nonfluid_log = nonfluid_gmm.score_samples(pixels)

    log_fluid = (
        fluid_log
        + PRIOR_STRENGTH * np.log(fluid_prior)
    )
    log_nonfluid = (
        nonfluid_log
        + PRIOR_STRENGTH * np.log(nonfluid_prior)
    )

    # Relative fluid probability for visualization
    log_difference = np.clip(log_fluid - log_nonfluid, -50, 50)
    fluid_probability = (
        1.0 / (1.0 + np.exp(-log_difference))
    ).reshape(height, width)

    # Negative log posterior scores form the unary costs
    fluid_cost = -log_fluid
    nonfluid_cost = -log_nonfluid

    # Subtract the per-pixel minimum. This does not change the
    # minimizing labeling, but keeps costs non-negative and stable.
    minimum_cost = np.minimum(fluid_cost, nonfluid_cost)
    fluid_cost = (fluid_cost - minimum_cost).reshape(height, width)
    nonfluid_cost = (nonfluid_cost - minimum_cost).reshape(height, width)

    print("Unary potentials calculated.")

    # --------------------------------------------------------
    # 6C. CONTRAST-SENSITIVE PAIRWISE POTENTIALS
    # --------------------------------------------------------

    print("Calculating pairwise potentials...")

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

    print("Pairwise potentials calculated.")
    print("Beta:", beta)
    print("Lambda:", LAMBDA_SMOOTH)

    # --------------------------------------------------------
    # 6D. BUILD THE GRAPH
    # --------------------------------------------------------

    print("Building graph...")

    number_of_nodes = height * width
    graph = maxflow.Graph[float](
        number_of_nodes,
        2 * number_of_nodes
    )
    nodes = graph.add_nodes(number_of_nodes)

    print("Adding unary and pairwise edges...")

    for r in range(height):
        for c in range(width):
            idx = r * width + c
            node = nodes[idx]

            # PyMaxflow terminal-edge convention:
            # add_tedge(node, cap_source, cap_sink)
            # With this assignment, segment 0 corresponds to fluid.
            graph.add_tedge(
                node,
                float(nonfluid_cost[r, c]),
                float(fluid_cost[r, c])
            )

            if c + 1 < width:
                right_node = nodes[idx + 1]
                weight = float(horizontal_weights[r, c])
                graph.add_edge(node, right_node, weight, weight)

            if r + 1 < height:
                bottom_node = nodes[idx + width]
                weight = float(vertical_weights[r, c])
                graph.add_edge(node, bottom_node, weight, weight)

    print("Graph construction complete.")

    # --------------------------------------------------------
    # 6E. GRAPH CUT
    # --------------------------------------------------------

    print("Running Graph Cut...")
    energy = graph.maxflow()
    print("Graph Cut completed. Minimum energy:", energy)

    # --------------------------------------------------------
    # 6F. GENERATE PREDICTED FLUID MASK
    # --------------------------------------------------------

    print("Generating segmentation mask...")

    predicted_mask = np.zeros((height, width), dtype=np.uint8)

    for r in range(height):
        for c in range(width):
            idx = r * width + c
            if graph.get_segment(nodes[idx]) == 0:
                predicted_mask[r, c] = 1

    print("Segmentation generated.")

    # --------------------------------------------------------
    # 6G. EVALUATION
    # --------------------------------------------------------

    intersection = int(
        np.logical_and(predicted_mask == 1, roi_expert == 1).sum()
    )
    predicted_area = int(np.sum(predicted_mask == 1))
    expert_area = int(np.sum(roi_expert == 1))

    dice = (
        2.0 * intersection /
        (predicted_area + expert_area + 1e-8)
    )
    iou = (
        intersection /
        (predicted_area + expert_area - intersection + 1e-8)
    )
    precision = intersection / (predicted_area + 1e-8)
    recall = intersection / (expert_area + 1e-8)

    print("\nSEGMENTATION METRICS")
    print("--------------------------------")
    print(f"Dice: {dice:.6f}")
    print(f"IoU: {iou:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print("Predicted fluid pixels:", predicted_area)
    print("Expert fluid pixels:", expert_area)

    results.append([
        scan_idx + 1,
        dice,
        iou,
        precision,
        recall,
        predicted_area,
        expert_area,
        energy,
        r1,
        r2,
        c1,
        c2
    ])

    # --------------------------------------------------------
    # 6H. SAVE VISUALIZATION
    # --------------------------------------------------------

    print("Saving visualization...")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(roi_image, cmap="gray")
    axes[0].set_title("Original OCT - Automatic ROI")

    axes[1].imshow(fluid_probability, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Relative Fluid Probability")

    axes[2].imshow(predicted_mask, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("MRF + Graph Cut")

    axes[3].imshow(roi_expert, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Expert Annotation")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output_path = os.path.join(
        IMAGE_DIR,
        f"scan_{scan_idx + 1}.png"
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", output_path)


# ============================================================
# 7. SAVE CSV RESULTS
# ============================================================

csv_path = os.path.join(OUTPUT_DIR, "metrics.csv")

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Scan",
        "Dice",
        "IoU",
        "Precision",
        "Recall",
        "Predicted Pixels",
        "Expert Pixels",
        "Energy",
        "ROI Top",
        "ROI Bottom",
        "ROI Left",
        "ROI Right"
    ])
    writer.writerows(results)

print("\nCSV results saved:", csv_path)


# ============================================================
# 8. MULTI-SCAN SUMMARY
# ============================================================

results_array = np.asarray(results, dtype=float)

print("\n" + "=" * 55)
print("AUTOMATIC-ROI MULTI-SCAN VALIDATION SUMMARY")
print("=" * 55)
print("Number of scans:", len(results))
print("Mean Dice:", np.mean(results_array[:, 1]))
print("Mean IoU:", np.mean(results_array[:, 2]))
print("Mean Precision:", np.mean(results_array[:, 3]))
print("Mean Recall:", np.mean(results_array[:, 4]))
print("\nAll results saved in:", OUTPUT_DIR)
print("AUTOMATIC-ROI MRF EVALUATION COMPLETE!")
