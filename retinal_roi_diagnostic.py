import os
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

from scipy import ndimage
from scipy.ndimage import median_filter, gaussian_filter1d

# ============================================================
# RETINAL ROI DIAGNOSTIC
# Subject 6, Scan 3
#
# This script DOES NOT modify or overwrite any trained model.
# It compares:
#   1. Current intensity-threshold tissue mask
#   2. An experimental boundary-based retinal-band candidate
#
# The boundary-based mask is only a diagnostic candidate. Inspect
# the saved figure before deciding whether to use it for training.
# ============================================================

DATASET_PATH = "dataset/UMN_Dataset.mat"
OUTPUT_PATH = "results/images/retinal_roi_diagnostic_subject6_scan3.png"

SUBJECT_INDEX = 5  # Subject 6
SCAN_INDEX = 2     # Scan 3

# Expected broad vertical search region for the retina in this scan.
# These are diagnostic search limits, not expert annotations.
SEARCH_TOP = 35
SEARCH_BOTTOM = 310

# ============================================================
# 1. HELPERS
# ============================================================

def normalize_image(image):
    image = np.asarray(image, dtype=np.float32)
    p1, p99 = np.percentile(image, [1, 99])
    return np.clip((image - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)


def detect_current_tissue_mask(image):
    """Reproduce the current threshold-based tissue detector."""
    smoothed = ndimage.gaussian_filter(image, sigma=1.5)
    binary = smoothed > 0.18

    cleaned = ndimage.binary_closing(
        binary,
        structure=np.ones((5, 15), dtype=bool)
    )
    cleaned = ndimage.binary_fill_holes(cleaned)

    labels, count = ndimage.label(cleaned)
    if count == 0:
        return np.zeros(image.shape, dtype=bool)

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == np.argmax(sizes)

    return ndimage.binary_opening(
        mask,
        structure=np.ones((3, 5), dtype=bool)
    )


def detect_candidate_band(image):
    """
    Experimental per-column boundary detector.

    It looks for:
      - a strong dark-to-bright transition for the upper boundary
      - a strong bright-to-dark transition below it for the lower boundary

    Boundaries are smoothed across columns to reduce jagged changes.
    This is a diagnostic approximation, not a validated retinal-layer
    segmentation method.
    """
    height, width = image.shape
    smooth = ndimage.gaussian_filter(image, sigma=(2.0, 1.0))

    vertical_gradient = np.gradient(smooth, axis=0)

    top_boundary = np.full(width, np.nan, dtype=np.float32)
    bottom_boundary = np.full(width, np.nan, dtype=np.float32)

    top_start = max(1, SEARCH_TOP)
    top_end = min(height - 1, 180)
    bottom_limit = min(height - 1, SEARCH_BOTTOM)

    for col in range(width):
        grad_col = vertical_gradient[:, col]

        # Upper retinal boundary: strongest positive gradient.
        upper_region = grad_col[top_start:top_end]
        if upper_region.size == 0:
            continue

        top = top_start + int(np.argmax(upper_region))

        # Lower retinal boundary: strongest negative gradient below top.
        lower_start = min(top + 25, bottom_limit - 1)
        lower_region = grad_col[lower_start:bottom_limit]

        if lower_region.size == 0:
            continue

        bottom = lower_start + int(np.argmin(lower_region))

        # Reject implausibly narrow or excessively broad bands.
        if 25 <= (bottom - top) <= 190:
            top_boundary[col] = top
            bottom_boundary[col] = bottom

    valid = np.isfinite(top_boundary) & np.isfinite(bottom_boundary)

    if np.count_nonzero(valid) < width * 0.5:
        raise RuntimeError(
            "The experimental detector could not find boundaries in "
            "enough image columns. Do not use this candidate mask."
        )

    columns = np.arange(width)

    # Interpolate missing columns, then smooth across the scan.
    top_boundary = np.interp(
        columns, columns[valid], top_boundary[valid]
    )
    bottom_boundary = np.interp(
        columns, columns[valid], bottom_boundary[valid]
    )

    top_boundary = median_filter(top_boundary, size=41)
    bottom_boundary = median_filter(bottom_boundary, size=41)

    top_boundary = gaussian_filter1d(top_boundary, sigma=8)
    bottom_boundary = gaussian_filter1d(bottom_boundary, sigma=8)

    candidate_mask = np.zeros((height, width), dtype=bool)

    for col in range(width):
        top = int(np.clip(round(top_boundary[col]), 0, height - 1))
        bottom = int(np.clip(round(bottom_boundary[col]), 0, height - 1))

        if bottom > top:
            candidate_mask[top:bottom + 1, col] = True

    return candidate_mask, top_boundary, bottom_boundary


# ============================================================
# 2. LOAD SCAN AND ANNOTATIONS
# ============================================================

print("Loading UMN OCT dataset...")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Cannot find {DATASET_PATH}. Run this script from the project root."
    )

data = sio.loadmat(DATASET_PATH)

image = data["AllSubjects"][0, SUBJECT_INDEX][:, :, SCAN_INDEX]
expert1 = data["ManualFluid1"][0, SUBJECT_INDEX][:, :, SCAN_INDEX] == 1
expert2 = data["ManualFluid2"][0, SUBJECT_INDEX][:, :, SCAN_INDEX] == 1

image = normalize_image(image)

print("Subject: 6")
print("Scan: 3")
print("Image shape:", image.shape)

# ============================================================
# 3. GENERATE MASKS
# ============================================================

print("\nGenerating current threshold mask...")
current_mask = detect_current_tissue_mask(image)

print("Generating experimental boundary-based candidate...")
candidate_mask, top_line, bottom_line = detect_candidate_band(image)

# ============================================================
# 4. COVERAGE AND AREA DIAGNOSTICS
# ============================================================

def coverage(annotation, roi):
    total = int(np.count_nonzero(annotation))
    inside = int(np.count_nonzero(annotation & roi))
    return total, inside, inside / (total + 1e-12)


for label, mask in [
    ("Current threshold mask", current_mask),
    ("Experimental band candidate", candidate_mask)
]:
    total1, inside1, cov1 = coverage(expert1, mask)
    total2, inside2, cov2 = coverage(expert2, mask)

    print(f"\n{label}")
    print("-" * 48)
    print(f"Mask pixels: {np.count_nonzero(mask):,}")
    print(f"Mask area (% image): {100*np.mean(mask):.2f}%")
    print(f"Expert 1 fluid coverage: {100*cov1:.2f}% "
          f"({inside1}/{total1})")
    print(f"Expert 2 fluid coverage: {100*cov2:.2f}% "
          f"({inside2}/{total2})")

# ============================================================
# 5. VISUALIZE SIDE-BY-SIDE
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(19, 10))

axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[0, 0].set_title("Original OCT")

axes[0, 1].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[0, 1].imshow(
    np.ma.masked_where(~current_mask, current_mask),
    cmap="autumn",
    alpha=0.45,
    vmin=0,
    vmax=1
)
axes[0, 1].set_title("Current Threshold Mask Overlay")

axes[0, 2].imshow(current_mask, cmap="gray")
axes[0, 2].set_title(
    f"Current Mask\nArea: {100*np.mean(current_mask):.1f}%"
)

axes[1, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[1, 0].plot(top_line, color="cyan", linewidth=1.2,
                label="Candidate upper boundary")
axes[1, 0].plot(bottom_line, color="yellow", linewidth=1.2,
                label="Candidate lower boundary")
axes[1, 0].legend(loc="upper right", fontsize=8)
axes[1, 0].set_title("Experimental Boundary Lines")

axes[1, 1].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[1, 1].imshow(
    np.ma.masked_where(~candidate_mask, candidate_mask),
    cmap="winter",
    alpha=0.40,
    vmin=0,
    vmax=1
)
axes[1, 1].contour(
    candidate_mask.astype(float),
    levels=[0.5],
    colors=["yellow"],
    linewidths=0.7
)
axes[1, 1].set_title("Experimental Band Candidate Overlay")

axes[1, 2].imshow(candidate_mask, cmap="gray")
axes[1, 2].set_title(
    f"Experimental Candidate\nArea: {100*np.mean(candidate_mask):.1f}%"
)

for ax in axes.ravel():
    ax.axis("off")

fig.suptitle(
    "Retinal ROI Diagnostic — Subject 6, Scan 3\n"
    "Experimental candidate only; not yet approved for model training",
    fontsize=14
)

plt.tight_layout()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=170, bbox_inches="tight")
plt.show()
plt.close(fig)

print("\nDiagnostic completed.")
print("Saved visualization:", OUTPUT_PATH)
print("\nIMPORTANT: Do not replace the existing tissue detector yet.")
