
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import os

DATASET_PATH = "dataset/UMN_Dataset.mat"

print("Loading dataset...")
data = sio.loadmat(DATASET_PATH)

# First subject, middle B-scan
image = data["AllSubjects"][0, 0][:, :, 12]
mask1 = data["ManualFluid1"][0, 0][:, :, 12]
mask2 = data["ManualFluid2"][0, 0][:, :, 12]

# Count fluid pixels
fluid1 = np.sum(mask1 == 1)
fluid2 = np.sum(mask2 == 1)

total_pixels = mask1.size

print("\nANNOTATION STATISTICS")
print("=" * 45)

print("Total pixels:", total_pixels)

print("\nExpert 1")
print("Fluid pixels:", fluid1)
print("Fluid percentage:", round(fluid1 / total_pixels * 100, 3), "%")

print("\nExpert 2")
print("Fluid pixels:", fluid2)
print("Fluid percentage:", round(fluid2 / total_pixels * 100, 3), "%")

# Compare expert annotations
intersection = np.sum((mask1 == 1) & (mask2 == 1))
union = np.sum((mask1 == 1) | (mask2 == 1))

dice = (2 * intersection) / (fluid1 + fluid2 + 1e-8)
iou = intersection / (union + 1e-8)

print("\nEXPERT AGREEMENT")
print("=" * 45)
print("Dice score:", round(dice, 4))
print("IoU:", round(iou, 4))

# Create overlay
plt.figure(figsize=(10, 6))
plt.imshow(image, cmap="gray")

# Expert 1: red, Expert 2: green
overlay = np.zeros((*image.shape, 3), dtype=np.float32)
overlay[:, :, 0] = mask1
overlay[:, :, 1] = mask2

plt.imshow(overlay, alpha=0.45)
plt.title("OCT Image with Expert Annotation Overlay")
plt.axis("off")

os.makedirs("results/images", exist_ok=True)

plt.savefig(
    "results/images/expert_overlay.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nOverlay saved successfully!")
