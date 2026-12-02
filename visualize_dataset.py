
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import os

DATASET_PATH = "dataset/UMN_Dataset.mat"

print("Loading OCT dataset...")

data = sio.loadmat(DATASET_PATH)

# Select the first subject
oct_subject = data["AllSubjects"][0, 0]
mask1_subject = data["ManualFluid1"][0, 0]
mask2_subject = data["ManualFluid2"][0, 0]

# Select the middle B-scan
scan_index = 12

oct_image = oct_subject[:, :, scan_index]
mask1 = mask1_subject[:, :, scan_index]
mask2 = mask2_subject[:, :, scan_index]

print("\nIMAGE INFORMATION")
print("OCT image shape:", oct_image.shape)
print("Mask 1 shape:", mask1.shape)
print("Mask 2 shape:", mask2.shape)

print("\nOCT intensity range:",
      np.min(oct_image), "to", np.max(oct_image))

print("Mask 1 unique values:", np.unique(mask1))
print("Mask 2 unique values:", np.unique(mask2))

# Create output directory
os.makedirs("results/images", exist_ok=True)

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(oct_image, cmap="gray")
axes[0].set_title("Original OCT Image")

axes[1].imshow(mask1, cmap="gray")
axes[1].set_title("Expert 1 - Fluid Mask")

axes[2].imshow(mask2, cmap="gray")
axes[2].set_title("Expert 2 - Fluid Mask")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "results/images/first_oct_visualization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nVisualization saved successfully!")
