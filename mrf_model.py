
import os
import joblib
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import maxflow

from scipy import ndimage


# ==========================================
# 1. CONFIGURATION
# ==========================================

PRIOR_STRENGTH = 1.0
LAMBDA_SMOOTH = 1.0
VALIDATION_SUBJECT = 5       # Subject 6 (zero-indexed)
RANDOM_STATE = 42

OUTPUT_DIR = "results/updated_mrf"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

print("Loading updated Gaussian models...")

fluid_gmm = joblib.load("models/fluid_gmm.pkl")
nonfluid_gmm = joblib.load("models/nonfluid_gmm.pkl")

print("GMM models loaded successfully!")


# ==========================================
# LOAD CLASS PRIORS FROM LATEST GMM TRAINING
# ==========================================

fluid_prior = 0.034761478274592035
nonfluid_prior = 0.9652385217254079

print("Using class priors from latest Gaussian training.")

print("Fluid prior:", fluid_prior)
print("Non-fluid prior:", nonfluid_prior)

# Normalize priors
prior_sum = fluid_prior + nonfluid_prior
fluid_prior /= prior_sum
nonfluid_prior /= prior_sum

print("Fluid prior:", fluid_prior)
print("Non-fluid prior:", nonfluid_prior)


# ==========================================
# 3. LOAD OCT DATASET
# ==========================================

print("\nLoading OCT dataset...")

data = sio.loadmat("dataset/UMN_Dataset.mat")

subjects = data["AllSubjects"]
masks = data["ManualFluid1"]

images = subjects[0, VALIDATION_SUBJECT]
annotations = masks[0, VALIDATION_SUBJECT]

valid_scans = [
    i for i in range(annotations.shape[2])
    if np.any(annotations[:, :, i] == 1)
]

if len(valid_scans) == 0:
    raise ValueError("No annotated validation scans found.")

print("Validation subject:", VALIDATION_SUBJECT + 1)
print("Annotated scans:", len(valid_scans))


# ==========================================
# 4. IMAGE NORMALIZATION
# ==========================================

def normalize_image(image):

    image = image.astype(np.float32)

    p1, p99 = np.percentile(image, [1, 99])

    image = np.clip(
        (image - p1) / (p99 - p1 + 1e-8),
        0,
        1
    )

    return image


# ==========================================
# 5. AUTOMATIC RETINAL ROI DETECTION
# ==========================================

def detect_retinal_roi(image):

    """
    Estimate the retinal band using image intensity.
    Does not use expert fluid annotations.
    """

    smoothed = ndimage.gaussian_filter(
        image,
        sigma=2
    )

    row_profile = np.mean(smoothed, axis=1)

    row_profile = ndimage.gaussian_filter1d(
        row_profile,
        sigma=5
    )

    threshold = max(
        0.08,
        0.35 * np.max(row_profile)
    )

    retinal_rows = row_profile > threshold

    # Close small gaps
    retinal_rows = ndimage.binary_closing(
        retinal_rows,
        structure=np.ones(11, dtype=bool)
    )

    labeled, number = ndimage.label(retinal_rows)

    if number == 0:
        raise ValueError(
            "Automatic retinal band detection failed."
        )

    sizes = np.bincount(labeled)
    sizes[0] = 0

    largest = np.argmax(sizes)

    selected_rows = np.where(labeled == largest)[0]

    if len(selected_rows) == 0:
        raise ValueError("No retinal rows detected.")

    margin = 5

    r1 = max(0, selected_rows.min() - margin)
    r2 = min(
        image.shape[0],
        selected_rows.max() + margin + 1
    )

    c1 = 0
    c2 = image.shape[1]

    roi = image[r1:r2, c1:c2]

    return roi, (r1, r2, c1, c2)


# ==========================================
# 6. CALCULATE GMM UNARY POTENTIALS
# ==========================================

def calculate_unary_costs(roi):

    pixels = roi.reshape(-1, 1)

    fluid_log = fluid_gmm.score_samples(pixels)
    nonfluid_log = nonfluid_gmm.score_samples(pixels)

    fluid_cost = (
        -fluid_log
        - PRIOR_STRENGTH * np.log(fluid_prior + 1e-12)
    )

    nonfluid_cost = (
        -nonfluid_log
        - PRIOR_STRENGTH * np.log(nonfluid_prior + 1e-12)
    )

    # Numerical stability
    minimum = np.minimum(
        fluid_cost,
        nonfluid_cost
    )

    fluid_cost -= minimum
    nonfluid_cost -= minimum

    height, width = roi.shape

    return (
        fluid_cost.reshape(height, width),
        nonfluid_cost.reshape(height, width),
        fluid_log.reshape(height, width),
        nonfluid_log.reshape(height, width)
    )


# ==========================================
# 7. CALCULATE PAIRWISE POTENTIALS
# ==========================================

def calculate_pairwise_weights(roi):

    differences_h = np.diff(roi, axis=1)
    differences_v = np.diff(roi, axis=0)

    all_differences = np.concatenate([
        differences_h.ravel(),
        differences_v.ravel()
    ])

    beta = 1.0 / (
        2.0 * np.mean(all_differences ** 2) + 1e-8
    )

    horizontal_weights = np.exp(
        -beta * differences_h ** 2
    )

    vertical_weights = np.exp(
        -beta * differences_v ** 2
    )

    horizontal_weights *= LAMBDA_SMOOTH
    vertical_weights *= LAMBDA_SMOOTH

    return horizontal_weights, vertical_weights, beta


# ==========================================
# 8. GRAPH CUT SEGMENTATION
# ==========================================

def perform_graph_cut(
    fluid_cost,
    nonfluid_cost,
    horizontal_weights,
    vertical_weights
):

    height, width = fluid_cost.shape

    number_of_nodes = height * width

    print("Number of graph nodes:", number_of_nodes)

    graph = maxflow.Graph[float](
        number_of_nodes,
        number_of_nodes * 2
    )

    nodes = graph.add_nodes(number_of_nodes)

    print("Adding unary and pairwise edges...")

    for r in range(height):

        for c in range(width):

            idx = r * width + c
            node = nodes[idx]

            # SOURCE = FLUID
            # SINK = NON-FLUID
            graph.add_tedge(
                node,
                float(nonfluid_cost[r, c]),
                float(fluid_cost[r, c])
            )

            # Horizontal connection
            if c + 1 < width:

                right_node = nodes[idx + 1]

                weight = float(
                    horizontal_weights[r, c]
                )

                graph.add_edge(
                    node,
                    right_node,
                    weight,
                    weight
                )

            # Vertical connection
            if r + 1 < height:

                bottom_node = nodes[idx + width]

                weight = float(
                    vertical_weights[r, c]
                )

                graph.add_edge(
                    node,
                    bottom_node,
                    weight,
                    weight
                )

    print("Graph construction complete!")

    print("Running Graph Cut...")

    energy = graph.maxflow()

    print("Graph Cut completed!")
    print("Minimum energy:", energy)

    predicted = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for r in range(height):

        for c in range(width):

            idx = r * width + c

            if graph.get_segment(nodes[idx]) == 0:
                predicted[r, c] = 1

    return predicted


# ==========================================
# 9. EVALUATION METRICS
# ==========================================

def calculate_metrics(predicted, expert):

    intersection = np.logical_and(
        predicted == 1,
        expert == 1
    ).sum()

    predicted_area = np.sum(predicted == 1)
    expert_area = np.sum(expert == 1)

    dice = (
        2.0 * intersection /
        (predicted_area + expert_area + 1e-8)
    )

    iou = (
        intersection /
        (predicted_area + expert_area - intersection + 1e-8)
    )

    precision = (
        intersection /
        (predicted_area + 1e-8)
    )

    recall = (
        intersection /
        (expert_area + 1e-8)
    )

    return dice, iou, precision, recall


# ==========================================
# 10. PROCESS VALIDATION SCANS
# ==========================================

all_results = []

for scan_idx in valid_scans:

    print("\n" + "=" * 55)
    print("PROCESSING SCAN:", scan_idx + 1)
    print("=" * 55)

    # Load and normalize image
    image = normalize_image(
        images[:, :, scan_idx]
    )

    expert_mask = annotations[:, :, scan_idx].astype(
        np.uint8
    )

    # Detect retinal ROI automatically
    print("\nDetecting retinal ROI...")

    roi, bounds = detect_retinal_roi(image)

    r1, r2, c1, c2 = bounds

    roi_expert = expert_mask[r1:r2, c1:c2]

    print("Automatic ROI boundaries:", bounds)
    print("ROI shape:", roi.shape)

    # GMM unary costs
    print("\nCalculating unary potentials...")

    fluid_cost, nonfluid_cost, fluid_log, nonfluid_log = (
        calculate_unary_costs(roi)
    )

    # Relative probability map
    maximum = np.maximum(fluid_log, nonfluid_log)

    fluid_relative = np.exp(fluid_log - maximum)
    nonfluid_relative = np.exp(nonfluid_log - maximum)

    probability_map = fluid_relative / (
        fluid_relative + nonfluid_relative + 1e-12
    )

    # Pairwise costs
    print("Calculating pairwise potentials...")

    horizontal, vertical, beta = (
        calculate_pairwise_weights(roi)
    )

    print("Beta:", beta)
    print("Lambda:", LAMBDA_SMOOTH)

    # Graph cut
    predicted_mask = perform_graph_cut(
        fluid_cost,
        nonfluid_cost,
        horizontal,
        vertical
    )

    # Evaluation
    dice, iou, precision, recall = calculate_metrics(
        predicted_mask,
        roi_expert
    )

    print("\nSEGMENTATION METRICS")
    print("--------------------------------")
    print(f"Dice: {dice:.6f}")
    print(f"IoU: {iou:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print("Predicted fluid pixels:", predicted_mask.sum())
    print("Expert fluid pixels:", roi_expert.sum())

    all_results.append([
        scan_idx + 1,
        dice,
        iou,
        precision,
        recall
    ])

    # ======================================
    # 11. SAVE VISUALIZATION
    # ======================================

    fig, axes = plt.subplots(
        1, 4,
        figsize=(20, 5)
    )

    axes[0].imshow(roi, cmap="gray")
    axes[0].set_title("Original OCT - Automatic ROI")

    axes[1].imshow(
        probability_map,
        cmap="hot",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Relative Fluid Probability")

    axes[2].imshow(predicted_mask, cmap="gray")
    axes[2].set_title("MRF + Graph Cut")

    axes[3].imshow(roi_expert, cmap="gray")
    axes[3].set_title("Expert Annotation")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"scan_{scan_idx + 1}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Visualization saved:", output_path)


# ==========================================
# 12. SAVE METRICS
# ==========================================

print("\nSaving evaluation metrics...")

import csv

csv_path = os.path.join(
    OUTPUT_DIR,
    "metrics.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Scan",
        "Dice",
        "IoU",
        "Precision",
        "Recall"
    ])

    writer.writerows(all_results)


# ==========================================
# 13. FINAL SUMMARY
# ==========================================

results_array = np.array(
    [row[1:] for row in all_results]
)

print("\n" + "=" * 55)
print("UPDATED MRF VALIDATION SUMMARY")
print("=" * 55)

print("Number of scans:", len(all_results))

print("Mean Dice:", np.mean(results_array[:, 0]))
print("Mean IoU:", np.mean(results_array[:, 1]))
print("Mean Precision:", np.mean(results_array[:, 2]))
print("Mean Recall:", np.mean(results_array[:, 3]))

print("\nResults saved in:", OUTPUT_DIR)
print("UPDATED MRF EVALUATION COMPLETE!")
