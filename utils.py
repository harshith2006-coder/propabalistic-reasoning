
from pathlib import Path
import sys
import joblib
import numpy as np
import scipy.io as sio

# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import final_mrf_evaluation_masked as pipeline

DATASET_PATH = PROJECT_ROOT / "dataset" / "UMN_Dataset.mat"
FLUID_MODEL_PATH = PROJECT_ROOT / "models" / "fluid_gmm.pkl"
NONFLUID_MODEL_PATH = PROJECT_ROOT / "models" / "nonfluid_gmm.pkl"
PRIORS_PATH = PROJECT_ROOT / "models" / "class_priors.npz"


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

def load_models():
    """Load the existing trained GMM models and class priors."""

    fluid_gmm = joblib.load(FLUID_MODEL_PATH)
    nonfluid_gmm = joblib.load(NONFLUID_MODEL_PATH)

    fluid_prior, nonfluid_prior = pipeline.load_class_priors(
        str(PRIORS_PATH)
    )

    return fluid_gmm, nonfluid_gmm, fluid_prior, nonfluid_prior


# --------------------------------------------------
# LOAD OCT DATASET
# --------------------------------------------------

def load_dataset():
    """Load OCT volumes and both expert annotation sets."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    data = sio.loadmat(str(DATASET_PATH))

    required = ["AllSubjects", "ManualFluid1", "ManualFluid2"]

    for variable in required:
        if variable not in data:
            raise KeyError(f"Missing dataset variable: {variable}")

    return (
        data["AllSubjects"],
        data["ManualFluid1"],
        data["ManualFluid2"]
    )


def get_dataset_scan(subjects, subject_index, scan_index):
    """Get one OCT scan using zero-based subject and scan indices."""

    volume = np.asarray(subjects[0, subject_index])

    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D subject volume, got shape {volume.shape}"
        )

    if scan_index < 0 or scan_index >= volume.shape[2]:
        raise IndexError("Scan index is outside the available volume.")

    return volume[:, :, scan_index]


def get_expert_annotation(
    annotations,
    subject_index,
    scan_index
):
    """Get one expert annotation as a binary mask."""

    volume = np.asarray(annotations[0, subject_index])

    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D annotation volume, got shape {volume.shape}"
        )

    annotation = volume[:, :, scan_index]

    return np.asarray(annotation) == 1


# --------------------------------------------------
# MRF SEGMENTATION
# --------------------------------------------------

def segment_image(
    image,
    fluid_gmm,
    nonfluid_gmm,
    fluid_prior,
    nonfluid_prior
):
    """
    Run the existing GMM + MRF + Graph Cut pipeline
    on a single grayscale OCT image.
    """

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            "Please provide a 2D grayscale OCT image."
        )

    normalized = pipeline.normalize_image(image)

    tissue_mask = pipeline.detect_retinal_tissue(normalized)

    if not np.any(tissue_mask):
        raise ValueError(
            "No retinal tissue region was detected in this image."
        )

    roi_image, roi_mask, bounds = pipeline.crop_to_mask(
        normalized,
        tissue_mask
    )

    prediction_roi, probability_roi, energy, beta = (
        pipeline.run_graph_cut(
            roi_image,
            roi_mask,
            fluid_gmm,
            nonfluid_gmm,
            fluid_prior,
            nonfluid_prior
        )
    )

    # Restore the cropped outputs to the original image size.
    prediction = np.zeros(normalized.shape, dtype=np.uint8)
    probability = np.zeros(normalized.shape, dtype=np.float32)

    r1, r2, c1, c2 = bounds

    prediction[r1:r2, c1:c2] = prediction_roi
    probability[r1:r2, c1:c2] = probability_roi

    return {
        "original": normalized,
        "tissue_mask": tissue_mask,
        "probability": probability,
        "prediction": prediction,
        "energy": energy,
        "beta": beta
    }


# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

def evaluate_prediction(prediction, expert_mask, tissue_mask):
    """Calculate Dice, IoU, precision and recall."""

    if prediction.shape != expert_mask.shape:
        raise ValueError(
            "Prediction and expert annotation dimensions do not match."
        )

    if prediction.shape != tissue_mask.shape:
        raise ValueError(
            "Prediction and tissue mask dimensions do not match."
        )

    return pipeline.calculate_metrics(
        prediction,
        expert_mask,
        tissue_mask
    )
