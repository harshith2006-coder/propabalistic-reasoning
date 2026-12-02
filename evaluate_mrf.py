
import os
import csv
import joblib
import scipy.io as sio
import numpy as np
import maxflow
import matplotlib.pyplot as plt


# ==========================================
# 1. LOAD TRAINED GMM MODELS
# ==========================================

print("Loading trained GMM models...")

fluid_gmm = joblib.load("models/fluid_gmm.pkl")
nonfluid_gmm = joblib.load("models/nonfluid_gmm.pkl")

print("GMM models loaded successfully!")


# ==========================================
# 2. LOAD OCT DATASET
# ==========================================

print("\nLoading OCT dataset...")

data = sio.loadmat("dataset/UMN_Dataset.mat")

subjects = data["AllSubjects"]
masks = data["ManualFluid1"]

# Subject 6 is reserved for validation
subject_idx = 5

images = subjects[0, subject_idx]
annotations = masks[0, subject_idx]

print("Validation subject:", subject_idx + 1)


# ==========================================
# 3. ESTIMATE CLASS PRIORS
# ==========================================

print("\nEstimating class priors...")

total_fluid_pixels = 0
total_roi_pixels = 0

# Use training subjects 1 to 5 only
for s in range(5):

    train_masks = masks[0, s]

    for scan in range(train_masks.shape[2]):

        mask = train_masks[:, :, scan]

        rows, cols = np.where(mask == 1)

        if len(rows) == 0:
            continue

        margin = 40

        r1 = max(0, rows.min() - margin)
        r2 = min(mask.shape[0], rows.max() + margin + 1)

        c1 = max(0, cols.min() - margin)
        c2 = min(mask.shape[1], cols.max() + margin + 1)

        roi_mask = mask[r1:r2, c1:c2]

        total_fluid_pixels += np.sum(roi_mask == 1)
        total_roi_pixels += roi_mask.size

if total_roi_pixels == 0:
    raise ValueError("Could not estimate class priors.")

fluid_prior = total_fluid_pixels / total_roi_pixels
nonfluid_prior = 1.0 - fluid_prior

print("Fluid prior:", fluid_prior)
print("Non-fluid prior:", nonfluid_prior)


# ==========================================
# 4. CREATE OUTPUT DIRECTORIES
# ==========================================

os.makedirs("results/validation", exist_ok=True)
os.makedirs("results/validation/images", exist_ok=True)


# ==========================================
# 5. SELECT ANNOTATED SCANS
# ==========================================

valid_scans = [
    i for i in range(annotations.shape[2])
    if np.any(annotations[:, :, i] == 1)
]

print("\nNumber of annotated scans:", len(valid_scans))

if len(valid_scans) == 0:
    raise ValueError("No annotated validation scans found.")


# ==========================================
# 6. INITIALIZE RESULTS
# ==========================================

results = []


# ==========================================
# 7. PROCESS EACH VALIDATION SCAN
# ==========================================

for scan_idx in valid_scans:

    print("\n" + "=" * 45)
    print("Processing scan:", scan_idx + 1)
    print("=" * 45)

    image = images[:, :, scan_idx].astype(np.float32)
    expert_mask = annotations[:, :, scan_idx].astype(np.uint8)

    # --------------------------------------
    # PREPROCESSING
    # --------------------------------------

    p1, p99 = np.percentile(image, [1, 99])

    image = np.clip(
        (image - p1) / (p99 - p1 + 1e-8),
        0,
        1
    )

    # --------------------------------------
    # SELECT DIAGNOSTIC ROI
    # --------------------------------------

    # Expert annotation is used ONLY to locate
    # a crop for preliminary diagnostic testing.
    # It is NOT used to generate predicted labels.

    rows, cols = np.where(expert_mask == 1)

    margin = 50

    r1 = max(0, rows.min() - margin)
    r2 = min(image.shape[0], rows.max() + margin + 1)

    c1 = max(0, cols.min() - margin)
    c2 = min(image.shape[1], cols.max() + margin + 1)

    roi_image = image[r1:r2, c1:c2]
    roi_expert = expert_mask[r1:r2, c1:c2]

    height, width = roi_image.shape

    print("ROI shape:", roi_image.shape)


    # ======================================
    # 7A. CALCULATE GMM UNARY POTENTIALS
    # ======================================

    print("Calculating unary potentials...")

    pixels = roi_image.reshape(-1, 1)

    # GMM log-likelihoods
    fluid_log = fluid_gmm.score_samples(pixels)
    nonfluid_log = nonfluid_gmm.score_samples(pixels)

    # Adjustable class prior strength
    prior_strength = 1.0

    # Incorporate class priors ONCE
    log_fluid = (
        fluid_log +
        prior_strength * np.log(fluid_prior + 1e-12)
    )

    log_nonfluid = (
        nonfluid_log +
        prior_strength * np.log(nonfluid_prior + 1e-12)
    )

    # Calculate relative fluid probability
    log_difference = np.clip(
        log_fluid - log_nonfluid,
        -50,
        50
    )

    fluid_probability = (
        1.0 / (1.0 + np.exp(-log_difference))
    ).reshape(height, width)

    # Negative log probabilities become unary costs
    fluid_cost = -log_fluid
    nonfluid_cost = -log_nonfluid

    # Normalize costs for numerical stability
    minimum_cost = np.minimum(fluid_cost, nonfluid_cost)

    fluid_cost -= minimum_cost
    nonfluid_cost -= minimum_cost

    # Reshape unary costs
    fluid_cost = fluid_cost.reshape(height, width)
    nonfluid_cost = nonfluid_cost.reshape(height, width)

    print("Prior strength:", prior_strength)
    print("Unary potentials calculated!")


    # ======================================
    # 7B. CALCULATE PAIRWISE POTENTIALS
    # ======================================

    print("Calculating pairwise potentials...")

    differences_h = np.diff(roi_image, axis=1)
    differences_v = np.diff(roi_image, axis=0)

    all_differences = np.concatenate([
        differences_h.ravel(),
        differences_v.ravel()
    ])

    beta = 1.0 / (
        2.0 * np.mean(all_differences ** 2) + 1e-8
    )

    # Spatial smoothness parameter
    lambda_smooth = 1.0

    # Contrast-sensitive horizontal weights
    horizontal_weights = (
        np.exp(-beta * differences_h ** 2)
        * lambda_smooth
    )

    # Contrast-sensitive vertical weights
    vertical_weights = (
        np.exp(-beta * differences_v ** 2)
        * lambda_smooth
    )

    print("Pairwise potentials calculated!")
    print("Beta:", beta)
    print("Lambda:", lambda_smooth)


    # ======================================
    # 7C. BUILD GRAPH
    # ======================================

    print("Building graph...")

    number_of_nodes = height * width

    graph = maxflow.Graph[float](
        number_of_nodes,
        number_of_nodes * 2
    )

    nodes = graph.add_nodes(number_of_nodes)


    # ======================================
    # 7D. ADD UNARY AND PAIRWISE EDGES
    # ======================================

    print("Adding graph edges...")

    for r in range(height):

        for c in range(width):

            # Convert 2D coordinates into 1D node index
            idx = r * width + c
            node = nodes[idx]

            # SOURCE = FLUID
            # SINK = NON-FLUID
            graph.add_tedge(
                node,
                float(nonfluid_cost[r, c]),
                float(fluid_cost[r, c])
            )

            # Horizontal neighbouring pixel
            if c + 1 < width:

                right_node = nodes[idx + 1]

                weight = float(horizontal_weights[r, c])

                graph.add_edge(
                    node,
                    right_node,
                    weight,
                    weight
                )

            # Vertical neighbouring pixel
            if r + 1 < height:

                bottom_node = nodes[idx + width]

                weight = float(vertical_weights[r, c])

                graph.add_edge(
                    node,
                    bottom_node,
                    weight,
                    weight
                )

    print("Graph construction complete!")


    # ======================================
    # 7E. PERFORM GRAPH CUT
    # ======================================

    print("Running Graph Cut...")

    energy = graph.maxflow()

    print("Graph Cut completed!")
    print("Minimum energy:", energy)


    # ======================================
    # 7F. GENERATE PREDICTED MASK
    # ======================================

    print("Generating segmentation mask...")

    predicted_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for r in range(height):

        for c in range(width):

            idx = r * width + c

            # Source segment represents fluid
            if graph.get_segment(nodes[idx]) == 0:
                predicted_mask[r, c] = 1

    print("Segmentation generated!")


    # ======================================
    # 7G. EVALUATION METRICS
    # ======================================

    print("Evaluating segmentation...")

    intersection = np.logical_and(
        predicted_mask == 1,
        roi_expert == 1
    ).sum()

    predicted_area = np.sum(predicted_mask == 1)
    expert_area = np.sum(roi_expert == 1)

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

    print("\nSEGMENTATION METRICS")
    print("--------------------------------")
    print("Dice:", dice)
    print("IoU:", iou)
    print("Precision:", precision)
    print("Recall:", recall)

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
        energy
    ])


    # ======================================
    # 7H. SAVE VISUALIZATION
    # ======================================

    print("Saving segmentation visualization...")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(roi_image, cmap="gray")
    axes[0].set_title("Original OCT ROI")

    axes[1].imshow(fluid_probability, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Relative Fluid Probability")

    axes[2].imshow(predicted_mask, cmap="gray")
    axes[2].set_title("MRF + Graph Cut")

    axes[3].imshow(roi_expert, cmap="gray")
    axes[3].set_title("Expert Annotation")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output_path = (
        f"results/validation/images/scan_{scan_idx + 1}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# ==========================================
# 8. SAVE CSV RESULTS
# ==========================================

csv_path = "results/validation/metrics.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Scan",
        "Dice",
        "IoU",
        "Precision",
        "Recall",
        "Predicted Pixels",
        "Expert Pixels",
        "Energy"
    ])

    writer.writerows(results)

print("\nCSV results saved!")


# ==========================================
# 9. CALCULATE AVERAGE METRICS
# ==========================================

results_array = np.array(results, dtype=float)

print("\n" + "=" * 50)
print("MULTI-SCAN VALIDATION SUMMARY")
print("=" * 50)

print("Number of scans:", len(results))

print("Mean Dice:", np.mean(results_array[:, 1]))
print("Mean IoU:", np.mean(results_array[:, 2]))
print("Mean Precision:", np.mean(results_array[:, 3]))
print("Mean Recall:", np.mean(results_array[:, 4]))

print("\nCSV saved at:", csv_path)
print("\nMULTI-SCAN EVALUATION COMPLETE!")
