
import os
import csv
import joblib
import scipy.io as sio
import numpy as np
import maxflow


# ==========================================
# 1. LOAD TRAINED GMM MODELS
# ==========================================

print("Loading trained GMM models...")

fluid_gmm = joblib.load("models/fluid_gmm.pkl")
nonfluid_gmm = joblib.load("models/nonfluid_gmm.pkl")

print("GMM models loaded successfully!")


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading OCT dataset...")

data = sio.loadmat("dataset/UMN_Dataset.mat")

subjects = data["AllSubjects"]
masks = data["ManualFluid1"]

# Subject 6 is used for parameter tuning
subject_idx = 5

images = subjects[0, subject_idx]
annotations = masks[0, subject_idx]

print("Tuning subject:", subject_idx + 1)


# ==========================================
# 3. ESTIMATE CLASS PRIORS
# ==========================================

print("\nEstimating class priors...")

total_fluid_pixels = 0
total_roi_pixels = 0

# Training subjects 1 to 5 only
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
# 4. SELECT ANNOTATED SCANS
# ==========================================

valid_scans = [
    i for i in range(annotations.shape[2])
    if np.any(annotations[:, :, i] == 1)
]

print("\nNumber of annotated scans:", len(valid_scans))

if not valid_scans:
    raise ValueError("No annotated scans found.")


# ==========================================
# 5. DEFINE PARAMETER COMBINATIONS
# ==========================================

prior_strengths = [0.25, 0.5, 1.0]
lambda_values = [0.5, 1.0, 2.0]

experiments = [
    (prior, smooth)
    for prior in prior_strengths
    for smooth in lambda_values
]

print("\nTotal experiments:", len(experiments))


# ==========================================
# 6. SEGMENTATION FUNCTION
# ==========================================

def perform_segmentation(
    roi_image,
    fluid_prior,
    nonfluid_prior,
    prior_strength,
    lambda_smooth
):

    height, width = roi_image.shape

    # --------------------------------------
    # UNARY POTENTIALS
    # --------------------------------------

    pixels = roi_image.reshape(-1, 1)

    fluid_log = fluid_gmm.score_samples(pixels)
    nonfluid_log = nonfluid_gmm.score_samples(pixels)

    fluid_cost = (
        -fluid_log
        - prior_strength * np.log(fluid_prior + 1e-12)
    )

    nonfluid_cost = (
        -nonfluid_log
        - prior_strength * np.log(nonfluid_prior + 1e-12)
    )

    # Shift costs to non-negative values
    minimum_cost = np.minimum(fluid_cost, nonfluid_cost)

    fluid_cost -= minimum_cost
    nonfluid_cost -= minimum_cost

    fluid_cost = fluid_cost.reshape(height, width)
    nonfluid_cost = nonfluid_cost.reshape(height, width)

    # --------------------------------------
    # PAIRWISE POTENTIALS
    # --------------------------------------

    differences_h = np.diff(roi_image, axis=1)
    differences_v = np.diff(roi_image, axis=0)

    all_differences = np.concatenate([
        differences_h.ravel(),
        differences_v.ravel()
    ])

    beta = 1.0 / (
        2.0 * np.mean(all_differences ** 2) + 1e-8
    )

    horizontal_weights = (
        np.exp(-beta * differences_h ** 2)
        * lambda_smooth
    )

    vertical_weights = (
        np.exp(-beta * differences_v ** 2)
        * lambda_smooth
    )

    # --------------------------------------
    # BUILD GRAPH
    # --------------------------------------

    number_of_nodes = height * width

    graph = maxflow.Graph[float](
        number_of_nodes,
        number_of_nodes * 2
    )

    nodes = graph.add_nodes(number_of_nodes)

    for r in range(height):

        for c in range(width):

            idx = r * width + c
            node = nodes[idx]

            # Source = fluid
            # Sink = non-fluid
            graph.add_tedge(
                node,
                float(nonfluid_cost[r, c]),
                float(fluid_cost[r, c])
            )

            # Horizontal connection
            if c + 1 < width:

                graph.add_edge(
                    node,
                    nodes[idx + 1],
                    float(horizontal_weights[r, c]),
                    float(horizontal_weights[r, c])
                )

            # Vertical connection
            if r + 1 < height:

                graph.add_edge(
                    node,
                    nodes[idx + width],
                    float(vertical_weights[r, c]),
                    float(vertical_weights[r, c])
                )

    # --------------------------------------
    # GRAPH CUT
    # --------------------------------------

    energy = graph.maxflow()

    predicted_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for r in range(height):

        for c in range(width):

            idx = r * width + c

            if graph.get_segment(nodes[idx]) == 0:
                predicted_mask[r, c] = 1

    return predicted_mask, energy


# ==========================================
# 7. RUN ALL EXPERIMENTS
# ==========================================

all_results = []

experiment_number = 0

for prior_strength, lambda_smooth in experiments:

    experiment_number += 1

    print("\n" + "=" * 55)
    print("EXPERIMENT:", experiment_number)
    print("Prior strength:", prior_strength)
    print("Lambda:", lambda_smooth)
    print("=" * 55)

    scan_results = []

    for scan_idx in valid_scans:

        print("\nProcessing scan:", scan_idx + 1)

        image = images[:, :, scan_idx].astype(np.float32)

        expert_mask = annotations[:, :, scan_idx].astype(np.uint8)

        # ----------------------------------
        # PREPROCESSING
        # ----------------------------------

        p1, p99 = np.percentile(image, [1, 99])

        image = np.clip(
            (image - p1) / (p99 - p1 + 1e-8),
            0,
            1
        )

        # ----------------------------------
        # DIAGNOSTIC ROI
        # ----------------------------------

        # Expert annotation is used only to
        # select a diagnostic crop.
        # It does not generate predicted labels.

        rows, cols = np.where(expert_mask == 1)

        margin = 50

        r1 = max(0, rows.min() - margin)
        r2 = min(image.shape[0], rows.max() + margin + 1)

        c1 = max(0, cols.min() - margin)
        c2 = min(image.shape[1], cols.max() + margin + 1)

        roi_image = image[r1:r2, c1:c2]
        roi_expert = expert_mask[r1:r2, c1:c2]

        # ----------------------------------
        # RUN MRF SEGMENTATION
        # ----------------------------------

        predicted_mask, energy = perform_segmentation(
            roi_image,
            fluid_prior,
            nonfluid_prior,
            prior_strength,
            lambda_smooth
        )

        # ----------------------------------
        # CALCULATE METRICS
        # ----------------------------------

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
            intersection / (predicted_area + 1e-8)
        )

        recall = (
            intersection / (expert_area + 1e-8)
        )

        scan_results.append([
            dice,
            iou,
            precision,
            recall
        ])

        print(
            f"Scan {scan_idx + 1}: "
            f"Dice={dice:.4f}, "
            f"IoU={iou:.4f}"
        )

    # --------------------------------------
    # AVERAGE METRICS FOR THIS EXPERIMENT
    # --------------------------------------

    scan_array = np.array(scan_results)

    mean_dice = np.mean(scan_array[:, 0])
    mean_iou = np.mean(scan_array[:, 1])
    mean_precision = np.mean(scan_array[:, 2])
    mean_recall = np.mean(scan_array[:, 3])

    print("\nEXPERIMENT SUMMARY")
    print("Mean Dice:", mean_dice)
    print("Mean IoU:", mean_iou)
    print("Mean Precision:", mean_precision)
    print("Mean Recall:", mean_recall)

    all_results.append([
        prior_strength,
        lambda_smooth,
        mean_dice,
        mean_iou,
        mean_precision,
        mean_recall
    ])


# ==========================================
# 8. SAVE EXPERIMENT RESULTS
# ==========================================

os.makedirs("results/tuning", exist_ok=True)

csv_path = "results/tuning/parameter_comparison.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Prior Strength",
        "Lambda",
        "Mean Dice",
        "Mean IoU",
        "Mean Precision",
        "Mean Recall"
    ])

    writer.writerows(all_results)

print("\nAll experiment results saved!")
print("CSV:", csv_path)


# ==========================================
# 9. FIND BEST CONFIGURATION
# ==========================================

best_result = max(
    all_results,
    key=lambda result: result[2]
)

print("\n" + "=" * 55)
print("BEST PARAMETER CONFIGURATION")
print("=" * 55)

print("Prior strength:", best_result[0])
print("Lambda:", best_result[1])
print("Mean Dice:", best_result[2])
print("Mean IoU:", best_result[3])
print("Mean Precision:", best_result[4])
print("Mean Recall:", best_result[5])

print("\nPARAMETER TUNING COMPLETE!")
