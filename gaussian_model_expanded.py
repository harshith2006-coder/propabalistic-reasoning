"""
Train Gaussian Mixture Models (GMMs) for retinal-fluid segmentation.

Run from the project root:
    python src/gaussian_model.py

Training:
    Subjects 1-5 (zero-indexed indices 0-4)

Validation diagnostic:
    Subject 16 (zero-indexed index 15)

Important:
    Expert annotations are used to select training samples and to calculate
    validation metrics only. Retinal-tissue detection uses OCT image
    intensities, not expert annotations.
"""

import os
import joblib
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

from scipy import ndimage
from sklearn.mixture import GaussianMixture


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_COMPONENTS = 4

# Expanded experiment
TRAIN_SUBJECTS = 15

# Subject 16 is used for the training script's visual diagnostic.
# Subjects 16–18 will be reserved for the separate validation evaluation.
VALIDATION_SUBJECT_INDEX = 15

FLUID_SAMPLES_PER_SCAN = 1000
NONFLUID_SAMPLES_PER_SCAN = 3000

DATASET_PATH = "dataset/UMN_Dataset.mat"

# Separate model files — do not overwrite the baseline!
FLUID_MODEL_PATH = "models/expanded_15_subjects/fluid_gmm.pkl"
NONFLUID_MODEL_PATH = "models/expanded_15_subjects/nonfluid_gmm.pkl"
PRIORS_PATH = "models/expanded_15_subjects/class_priors.npz"

# Separate diagnostic output
DIAGNOSTIC_PATH = "results/expanded_15_subjects/images/gmm_comparison.png"

os.makedirs("models/expanded_15_subjects", exist_ok=True)
os.makedirs("results/expanded_15_subjects/images", exist_ok=True)


# ============================================================
# 2. IMAGE PREPROCESSING AND RETINAL-TISSUE DETECTION
# ============================================================

def normalize_image(image):
    """Normalize one OCT scan to the range [0, 1]."""
    image = np.asarray(image, dtype=np.float32)

    p1, p99 = np.percentile(image, [1, 99])
    normalized = (image - p1) / (p99 - p1 + 1e-8)

    return np.clip(normalized, 0.0, 1.0)


def detect_retinal_tissue(image):
    """
    Detect retinal tissue from the OCT image only.

    The expert fluid annotation is deliberately not used here.
    Returns a Boolean mask with the same dimensions as image.
    """
    smoothed = ndimage.gaussian_filter(image, sigma=1.5)

    binary_mask = smoothed > 0.18

    structure = np.ones((5, 15), dtype=bool)
    cleaned = ndimage.binary_closing(
        binary_mask,
        structure=structure
    )
    cleaned = ndimage.binary_fill_holes(cleaned)

    labeled, number = ndimage.label(cleaned)

    if number == 0:
        return np.zeros(image.shape, dtype=bool)

    component_sizes = np.bincount(labeled.ravel())
    component_sizes[0] = 0

    largest_component = int(np.argmax(component_sizes))
    tissue_mask = labeled == largest_component

    tissue_mask = ndimage.binary_opening(
        tissue_mask,
        structure=np.ones((3, 5), dtype=bool)
    )

    return tissue_mask.astype(bool)


def get_binary_expert_mask(annotation):
    """Convert the dataset annotation to a Boolean fluid mask."""
    return np.asarray(annotation) == 1


# ============================================================
# 3. LOAD DATASET
# ============================================================

def load_dataset():
    print("Loading OCT dataset...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Run this script from the project root folder."
        )

    data = sio.loadmat(DATASET_PATH)

    required_variables = {"AllSubjects", "ManualFluid1"}
    missing = required_variables.difference(data.keys())

    if missing:
        raise KeyError(
            f"Dataset is missing required MATLAB variables: {sorted(missing)}"
        )

    subjects = data["AllSubjects"]
    annotations = data["ManualFluid1"]

    available_subjects = subjects.shape[1]
    if available_subjects < TRAIN_SUBJECTS:
        raise ValueError(
            f"Expected at least {TRAIN_SUBJECTS} subjects, "
            f"but found {available_subjects}."
        )

    if available_subjects <= VALIDATION_SUBJECT_INDEX:
        raise ValueError(
            "Subject 16 is unavailable for the validation diagnostic."
        )

    return subjects, annotations


# ============================================================
# 4. COLLECT TRAINING SAMPLES AND ESTIMATE CLASS PRIORS
# ============================================================

def collect_training_samples(subjects, annotations):
    print("\nCollecting training samples...")

    # Reproducible random sampling
    rng = np.random.default_rng(RANDOM_STATE)

    fluid_samples = []
    nonfluid_samples = []

    # These counts estimate the actual pixel frequency inside detected
    # retinal tissue. They are NOT based on the balanced sampled arrays.
    total_fluid_pixels = 0
    total_retinal_pixels = 0
    total_expert_fluid_pixels = 0
    total_expert_fluid_inside_tissue = 0

    processed_scans = 0
    skipped_empty_tissue = 0
    scans_without_trainable_classes = 0

    for subject_idx in range(TRAIN_SUBJECTS):
        print(f"\nProcessing training subject {subject_idx + 1}...")

        images = subjects[0, subject_idx]
        subject_annotations = annotations[0, subject_idx]

        if images.shape != subject_annotations.shape:
            raise ValueError(
                f"Image/annotation shape mismatch for subject "
                f"{subject_idx + 1}: {images.shape} vs "
                f"{subject_annotations.shape}"
            )

        for scan_idx in range(images.shape[2]):
            image = normalize_image(images[:, :, scan_idx])
            expert_mask = get_binary_expert_mask(
                subject_annotations[:, :, scan_idx]
            )

            tissue_mask = detect_retinal_tissue(image)

            if not np.any(tissue_mask):
                skipped_empty_tissue += 1
                print(
                    f"  Scan {scan_idx + 1}: no retinal tissue detected; "
                    "skipping."
                )
                continue

            processed_scans += 1

            # CRITICAL CORRECTION:
            # Fluid training pixels must be both expert-labelled fluid
            # AND inside the automatically detected retinal-tissue mask.
            fluid_region = expert_mask & tissue_mask

            # Non-fluid training pixels must be inside the detected retina
            # and outside the expert fluid annotation.
            nonfluid_region = tissue_mask & (~expert_mask)

            # Count the real pixel totals before sampling. This ensures
            # class priors represent pixel prevalence, not sample balance.
            total_expert_fluid_pixels += int(np.count_nonzero(expert_mask))
            total_expert_fluid_inside_tissue += int(
                np.count_nonzero(fluid_region)
            )
            total_fluid_pixels += int(np.count_nonzero(fluid_region))
            total_retinal_pixels += int(np.count_nonzero(tissue_mask))

            fluid = image[fluid_region]
            nonfluid = image[nonfluid_region]

            if fluid.size == 0 or nonfluid.size == 0:
                scans_without_trainable_classes += 1
                print(
                    f"  Scan {scan_idx + 1}: one class has no eligible "
                    "pixels; it contributes to prior counts but not GMM "
                    "sample fitting."
                )
                continue

            fluid_count = min(fluid.size, FLUID_SAMPLES_PER_SCAN)
            nonfluid_count = min(nonfluid.size, NONFLUID_SAMPLES_PER_SCAN)

            selected_fluid = rng.choice(
                fluid,
                size=fluid_count,
                replace=False
            )
            selected_nonfluid = rng.choice(
                nonfluid,
                size=nonfluid_count,
                replace=False
            )

            fluid_samples.extend(selected_fluid.tolist())
            nonfluid_samples.extend(selected_nonfluid.tolist())

        print(f"Subject {subject_idx + 1} collection complete.")

    fluid_samples = np.asarray(fluid_samples, dtype=np.float32).reshape(-1, 1)
    nonfluid_samples = np.asarray(
        nonfluid_samples, dtype=np.float32
    ).reshape(-1, 1)

    print("\nTRAINING DATA SUMMARY")
    print("-" * 50)
    print("Scans with detected retinal tissue:", processed_scans)
    print("Scans skipped (no tissue detected):", skipped_empty_tissue)
    print("Scans without both trainable classes:", scans_without_trainable_classes)
    print("Fluid training samples:", len(fluid_samples))
    print("Non-fluid training samples:", len(nonfluid_samples))
    print("Total retinal pixels:", total_retinal_pixels)
    print("Expert fluid pixels (all locations):", total_expert_fluid_pixels)
    print("Expert fluid pixels inside detected tissue:", total_expert_fluid_inside_tissue)

    if total_retinal_pixels == 0:
        raise ValueError("No retinal pixels were collected.")

    if fluid_samples.shape[0] < N_COMPONENTS:
        raise ValueError(
            f"Only {fluid_samples.shape[0]} fluid samples were collected; "
            f"{N_COMPONENTS} or more are required."
        )

    if nonfluid_samples.shape[0] < N_COMPONENTS:
        raise ValueError(
            f"Only {nonfluid_samples.shape[0]} non-fluid samples were "
            f"collected; {N_COMPONENTS} or more are required."
        )

    fluid_coverage = (
        total_expert_fluid_inside_tissue /
        (total_expert_fluid_pixels + 1e-12)
    )

    fluid_prior = total_fluid_pixels / (total_retinal_pixels + 1e-12)
    fluid_prior = float(np.clip(fluid_prior, 1e-6, 1.0 - 1e-6))
    nonfluid_prior = float(1.0 - fluid_prior)

    print("\nCLASS-PRIOR SUMMARY")
    print("-" * 50)
    print(f"Fluid prior:     {fluid_prior:.10f}")
    print(f"Non-fluid prior: {nonfluid_prior:.10f}")
    print(f"Expert-fluid coverage by tissue mask: {fluid_coverage:.4%}")

    if fluid_coverage < 0.95:
        print(
            "WARNING: The automatic tissue mask excludes more than 5% "
            "of expert-annotated fluid pixels. Inspect the tissue-mask "
            "diagnostic before trusting the segmentation."
        )

    return (
        fluid_samples,
        nonfluid_samples,
        fluid_prior,
        nonfluid_prior
    )


# ============================================================
# 5. TRAIN AND SAVE THE TWO GMM MODELS
# ============================================================

def train_and_save_models(fluid_samples, nonfluid_samples,
                          fluid_prior, nonfluid_prior):
    print("\nTraining fluid GMM...")

    fluid_gmm = GaussianMixture(
        n_components=N_COMPONENTS,
        covariance_type="full",
        random_state=RANDOM_STATE,
        n_init=5,
        reg_covar=1e-5
    )
    fluid_gmm.fit(fluid_samples)
    print("Fluid GMM trained successfully.")

    print("\nTraining non-fluid GMM...")

    nonfluid_gmm = GaussianMixture(
        n_components=N_COMPONENTS,
        covariance_type="full",
        random_state=RANDOM_STATE,
        n_init=5,
        reg_covar=1e-5
    )
    nonfluid_gmm.fit(nonfluid_samples)
    print("Non-fluid GMM trained successfully.")

    print("\nSaving models and class priors...")

    joblib.dump(fluid_gmm, FLUID_MODEL_PATH)
    joblib.dump(nonfluid_gmm, NONFLUID_MODEL_PATH)

    np.savez(
        PRIORS_PATH,
        fluid_prior=fluid_prior,
        nonfluid_prior=nonfluid_prior
    )

    print(f"Fluid GMM saved:     {FLUID_MODEL_PATH}")
    print(f"Non-fluid GMM saved: {NONFLUID_MODEL_PATH}")
    print(f"Class priors saved:  {PRIORS_PATH}")

    return fluid_gmm, nonfluid_gmm


# ============================================================
# 6. VALIDATION DIAGNOSTIC
# ============================================================

def run_validation_diagnostic(subjects, annotations,
                              fluid_gmm, nonfluid_gmm,
                              fluid_prior, nonfluid_prior):
    print(f"\nRunning validation diagnostic on Subject {VALIDATION_SUBJECT_INDEX + 1}...")

    validation_images = subjects[0, VALIDATION_SUBJECT_INDEX]
    validation_annotations = annotations[0, VALIDATION_SUBJECT_INDEX]

    valid_scans = [
        idx
        for idx in range(validation_annotations.shape[2])
        if np.any(get_binary_expert_mask(
            validation_annotations[:, :, idx]
        ))
    ]

    if not valid_scans:
        print("No annotated fluid scans found in Subject 16; diagnostic skipped.")
        return

    scan_idx = valid_scans[0]

    original_image = validation_images[:, :, scan_idx]
    normalized_image = normalize_image(original_image)
    expert_mask = get_binary_expert_mask(
        validation_annotations[:, :, scan_idx]
    )

    tissue_mask = detect_retinal_tissue(normalized_image)

    if not np.any(tissue_mask):
        raise ValueError(
            "No retinal tissue detected in the validation scan. "
            "Inspect the automatic tissue detector."
        )

    rows, cols = np.where(tissue_mask)
    margin = 10

    r1 = max(0, int(rows.min()) - margin)
    r2 = min(normalized_image.shape[0], int(rows.max()) + margin + 1)
    c1 = max(0, int(cols.min()) - margin)
    c2 = min(normalized_image.shape[1], int(cols.max()) + margin + 1)

    roi_image = normalized_image[r1:r2, c1:c2]
    roi_tissue_mask = tissue_mask[r1:r2, c1:c2]
    roi_expert = expert_mask[r1:r2, c1:c2]

    pixels = roi_image.reshape(-1, 1).astype(np.float64)

    fluid_log = fluid_gmm.score_samples(pixels).reshape(roi_image.shape)
    nonfluid_log = nonfluid_gmm.score_samples(pixels).reshape(roi_image.shape)

    log_fluid = fluid_log + np.log(fluid_prior)
    log_nonfluid = nonfluid_log + np.log(nonfluid_prior)

    log_difference = np.clip(log_fluid - log_nonfluid, -50, 50)
    fluid_probability = 1.0 / (1.0 + np.exp(-log_difference))

    # Pixels outside the automatic retinal-tissue mask are excluded.
    fluid_probability[~roi_tissue_mask] = 0.0

    expert_fluid_inside_tissue = roi_expert & roi_tissue_mask
    expert_fluid_outside_tissue = roi_expert & (~roi_tissue_mask)

    total_expert_fluid = int(np.count_nonzero(roi_expert))
    covered_expert_fluid = int(np.count_nonzero(expert_fluid_inside_tissue))
    excluded_expert_fluid = int(np.count_nonzero(expert_fluid_outside_tissue))

    coverage = covered_expert_fluid / (total_expert_fluid + 1e-12)

    inside_values = fluid_probability[expert_fluid_inside_tissue]
    outside_values = fluid_probability[roi_tissue_mask & (~roi_expert)]

    print("\nVALIDATION DIAGNOSTIC")
    print("-" * 50)
    print(f"Validation subject: {VALIDATION_SUBJECT_INDEX + 1}")
    print(f"Validation scan: {scan_idx + 1}")
    print(f"ROI shape: {roi_image.shape}")
    print(f"Expert fluid pixels in ROI: {total_expert_fluid}")
    print(f"Expert fluid pixels inside tissue mask: {covered_expert_fluid}")
    print(f"Expert fluid pixels outside tissue mask: {excluded_expert_fluid}")
    print(f"Expert-fluid coverage: {coverage:.4%}")

    if inside_values.size:
        print(
            "Mean probability inside expert fluid AND tissue mask:",
            f"{float(np.mean(inside_values)):.6f}"
        )
    else:
        print("No expert-fluid pixels fall inside the detected tissue mask.")

    if outside_values.size:
        print(
            "Mean probability in non-fluid tissue:",
            f"{float(np.mean(outside_values)):.6f}"
        )

    # Six panels make the tissue-mask coverage issue visible.
    fig, axes = plt.subplots(1, 5, figsize=(23, 6))

    axes[0].imshow(roi_image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original OCT ROI")

    axes[1].imshow(roi_tissue_mask, cmap="gray")
    axes[1].set_title("Automatic Tissue Mask")

    axes[2].imshow(fluid_probability, cmap="hot", vmin=0, vmax=1)
    axes[2].set_title("GMM Fluid Probability")

    axes[3].imshow(roi_image, cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(
        np.ma.masked_where(~roi_expert, roi_expert),
        cmap="Greens",
        alpha=0.7,
        vmin=0,
        vmax=1
    )
    axes[3].set_title("Expert Fluid Annotation")

    axes[4].imshow(roi_image, cmap="gray", vmin=0, vmax=1)
    axes[4].imshow(
        np.ma.masked_where(~expert_fluid_outside_tissue,
                           expert_fluid_outside_tissue),
        cmap="Reds",
        alpha=0.8,
        vmin=0,
        vmax=1
    )
    axes[4].set_title("Expert Fluid Outside Tissue Mask")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Subject {VALIDATION_SUBJECT_INDEX + 1}, Scan {scan_idx + 1} | "
        f"Expert-fluid tissue-mask coverage: {coverage:.2%}"
    )
    plt.tight_layout()
    plt.savefig(DIAGNOSTIC_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Diagnostic image saved: {DIAGNOSTIC_PATH}")


# ============================================================
# 7. MAIN
# ============================================================

def main():
    print("=" * 65)
    print("GMM TRAINING FOR RETINAL-FLUID SEGMENTATION")
    print("=" * 65)

    subjects, annotations = load_dataset()

    (
        fluid_samples,
        nonfluid_samples,
        fluid_prior,
        nonfluid_prior
    ) = collect_training_samples(subjects, annotations)

    fluid_gmm, nonfluid_gmm = train_and_save_models(
        fluid_samples,
        nonfluid_samples,
        fluid_prior,
        nonfluid_prior
    )

    run_validation_diagnostic(
        subjects,
        annotations,
        fluid_gmm,
        nonfluid_gmm,
        fluid_prior,
        nonfluid_prior
    )

    print("\n" + "=" * 65)
    print("GMM TRAINING AND DIAGNOSTIC COMPLETE")
    print("=" * 65)
    print("Next: inspect the tissue-mask coverage and diagnostic image.")
    print("Do not run final MRF evaluation until its ROI detector is made")
    print("consistent with this script and the tissue mask is enforced.")


if __name__ == "__main__":
    main()
