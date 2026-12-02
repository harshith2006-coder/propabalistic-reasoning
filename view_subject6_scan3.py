import os
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# DISPLAY SUBJECT 6, SCAN 3 WITH BOTH EXPERT MASKS
# =====================================================

DATASET_PATH = "dataset/UMN_Dataset.mat"
OUTPUT_PATH = "results/images/subject6_scan3_original_and_masks.png"

print("Loading OCT dataset...")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Please run this script from your project root folder."
    )

data = sio.loadmat(DATASET_PATH)

# Subject 6 -> Python index 5
# Scan 3    -> Python index 2
subject_index = 5
scan_index = 2

oct_subject = data["AllSubjects"][0, subject_index]
mask1_subject = data["ManualFluid1"][0, subject_index]
mask2_subject = data["ManualFluid2"][0, subject_index]

oct_image = oct_subject[:, :, scan_index]
mask1 = mask1_subject[:, :, scan_index]
mask2 = mask2_subject[:, :, scan_index]

print("\nSELECTED IMAGE")
print("Subject: 6")
print("Scan: 3")
print("OCT image shape:", oct_image.shape)
print("Expert 1 mask shape:", mask1.shape)
print("Expert 2 mask shape:", mask2.shape)
print("OCT intensity range:", np.min(oct_image), "to", np.max(oct_image))
print("Expert 1 mask values:", np.unique(mask1))
print("Expert 2 mask values:", np.unique(mask2))

# Ensure output directory exists
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Display original scan and both expert annotations
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(oct_image, cmap="gray")
axes[0].set_title("Original OCT - Subject 6, Scan 3")

axes[1].imshow(oct_image, cmap="gray")
axes[1].imshow(
    np.ma.masked_where(mask1 == 0, mask1),
    cmap="Greens",
    alpha=0.65,
    vmin=0,
    vmax=1
)
axes[1].set_title("Expert 1 Fluid Annotation")

axes[2].imshow(oct_image, cmap="gray")
axes[2].imshow(
    np.ma.masked_where(mask2 == 0, mask2),
    cmap="Blues",
    alpha=0.65,
    vmin=0,
    vmax=1
)
axes[2].set_title("Expert 2 Fluid Annotation")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
plt.show()
plt.close(fig)

print("\nVisualization saved successfully!")
print("Saved at:", OUTPUT_PATH)
