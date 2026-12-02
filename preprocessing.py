
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
import os

# Load dataset
print("Loading dataset...")

data = sio.loadmat("dataset/UMN_Dataset.mat")

# Select first subject and middle B-scan
image = data["AllSubjects"][0, 0][:, :, 12]

# Convert image to floating-point values
image = image.astype(np.float32)

# --------------------------------
# 1. Intensity normalization
# --------------------------------

# Percentile-based contrast scaling
p1 = np.percentile(image, 1)
p99 = np.percentile(image, 99)

normalized = (image - p1) / (p99 - p1 + 1e-8)

# Clip values between 0 and 1
normalized = np.clip(normalized, 0, 1)

# --------------------------------
# 2. Noise reduction experiment
# --------------------------------

filtered = median_filter(normalized, size=3)

# --------------------------------
# 3. Display results
# --------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original OCT Image")

axes[1].imshow(normalized, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Normalized OCT Image")

axes[2].imshow(filtered, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Median Filtered Image")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

os.makedirs("results/images", exist_ok=True)

plt.savefig(
    "results/images/preprocessing_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nPREPROCESSING INFORMATION")
print("Original range:", image.min(), "to", image.max())
print("Normalized range:", normalized.min(), "to", normalized.max())
print("Filtered range:", filtered.min(), "to", filtered.max())

print("\nPreprocessing comparison saved!")
