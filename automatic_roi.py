
import os
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

from scipy import ndimage
from scipy.ndimage import gaussian_filter


# ==========================================
# 1. LOAD OCT DATASET
# ==========================================

print("Loading OCT dataset...")

data = sio.loadmat("dataset/UMN_Dataset.mat")

subjects = data["AllSubjects"]

# Subject 6 - validation subject
subject_idx = 5

images = subjects[0, subject_idx]

# Scan 3
scan_idx = 2

image = images[:, :, scan_idx].astype(np.float32)

print("Subject:", subject_idx + 1)
print("Scan:", scan_idx + 1)
print("Original shape:", image.shape)


# ==========================================
# 2. NORMALIZE IMAGE
# ==========================================

print("\nNormalizing OCT image...")

p1, p99 = np.percentile(image, [1, 99])

image = np.clip(
    (image - p1) / (p99 - p1 + 1e-8),
    0,
    1
)


# ==========================================
# 3. SMOOTH IMAGE
# ==========================================

print("\nSmoothing OCT image...")

smooth_image = gaussian_filter(
    image,
    sigma=2
)


# ==========================================
# 4. DETECT RETINAL BAND USING ROW INTENSITY
# ==========================================

print("\nDetecting retinal band...")

# Average brightness of every image row
row_profile = np.mean(smooth_image, axis=1)

# Smooth the row profile
row_profile_smooth = gaussian_filter(
    row_profile,
    sigma=5
)

# Find the brightest row
peak_row = np.argmax(row_profile_smooth)

# Estimate background and peak intensity
baseline = np.percentile(row_profile_smooth, 10)
peak_value = row_profile_smooth[peak_row]

# Adaptive threshold
row_threshold = baseline + 0.30 * (
    peak_value - baseline
)

# Find rows belonging to the retinal band
candidate_rows = (
    row_profile_smooth > row_threshold
)

# Identify the continuous region containing the peak row
row_labels, number_of_regions = ndimage.label(
    candidate_rows
)

peak_label = row_labels[peak_row]

if peak_label == 0:
    raise ValueError(
        "Could not detect retinal band. "
        "Check the OCT image and threshold."
    )

retinal_rows = np.where(
    row_labels == peak_label
)[0]

# Add safety margin
margin = 15

r1 = max(
    0,
    retinal_rows.min() - margin
)

r2 = min(
    image.shape[0],
    retinal_rows.max() + margin + 1
)

print("Detected retinal rows:", r1, "to", r2)


# ==========================================
# 5. CREATE RETINAL CANDIDATE MASK
# ==========================================

print("\nCreating retinal tissue mask...")

band_image = smooth_image[r1:r2, :]

# Adaptive intensity threshold inside retinal band
threshold = max(
    0.12,
    np.percentile(band_image, 35)
)

binary_mask = band_image > threshold


# ==========================================
# 6. MORPHOLOGICAL CLEANING
# ==========================================

print("\nCleaning tissue mask...")

structure = np.ones(
    (5, 15),
    dtype=bool
)

cleaned_mask = ndimage.binary_closing(
    binary_mask,
    structure=structure
)

cleaned_mask = ndimage.binary_opening(
    cleaned_mask,
    structure=np.ones((3, 3), dtype=bool)
)


# ==========================================
# 7. REMOVE SMALL CONNECTED COMPONENTS
# ==========================================

print("\nRemoving small background regions...")

labeled_mask, number_of_components = ndimage.label(
    cleaned_mask
)

component_sizes = np.bincount(
    labeled_mask.ravel()
)

component_sizes[0] = 0

# Keep only components larger than a minimum size
minimum_size = 100

valid_components = np.where(
    component_sizes >= minimum_size
)[0]

retina_mask_band = np.isin(
    labeled_mask,
    valid_components
)

# Map mask back to original image coordinates
retina_mask = np.zeros(
    image.shape,
    dtype=bool
)

retina_mask[r1:r2, :] = retina_mask_band

print("Connected components detected:", number_of_components)
print("Components retained:", len(valid_components))


# ==========================================
# 8. EXTRACT AUTOMATIC RETINAL ROI
# ==========================================

print("\nExtracting automatic retinal ROI...")

# Crop using the detected retinal band.
# Keep the complete horizontal width to avoid
# accidentally removing fluid regions near the edges.

roi_image = image[r1:r2, :]

roi_mask = retina_mask[r1:r2, :]

print("Automatic ROI shape:", roi_image.shape)


# ==========================================
# 9. VISUALIZE RESULTS
# ==========================================

print("\nDisplaying automatic ROI results...")

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 6)
)

# Original OCT
axes[0].imshow(
    image,
    cmap="gray"
)

axes[0].set_title(
    "Original OCT Image"
)


# Detected retinal tissue
axes[1].imshow(
    image,
    cmap="gray"
)

overlay = np.ma.masked_where(
    ~retina_mask,
    retina_mask
)

axes[1].imshow(
    overlay,
    cmap="Reds",
    alpha=0.4
)

axes[1].set_title(
    "Automatically Detected Retinal Tissue"
)


# Automatic ROI
axes[2].imshow(
    roi_image,
    cmap="gray"
)

axes[2].set_title(
    "Automatic Retinal ROI"
)


for ax in axes:
    ax.axis("off")


plt.tight_layout()

os.makedirs(
    "results/auto_roi",
    exist_ok=True
)

plt.savefig(
    "results/auto_roi/scan_3_auto_roi.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()


print("\nAUTOMATIC ROI DETECTION COMPLETE!")
print(
    "Saved: results/auto_roi/scan_3_auto_roi.png"
)
