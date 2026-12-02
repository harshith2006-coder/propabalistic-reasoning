
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

# Load first subject, middle B-scan
data = sio.loadmat("dataset/UMN_Dataset.mat")

image = data["AllSubjects"][0, 0][:, :, 12].astype(np.float32)
mask = data["ManualFluid1"][0, 0][:, :, 12]

# Normalize image
p1, p99 = np.percentile(image, [1, 99])
image = np.clip((image - p1) / (p99 - p1 + 1e-8), 0, 1)

# Find the fluid region's bounding box
rows, cols = np.where(mask == 1)

margin = 40

r1 = max(0, rows.min() - margin)
r2 = min(image.shape[0], rows.max() + margin + 1)
c1 = max(0, cols.min() - margin)
c2 = min(image.shape[1], cols.max() + margin + 1)

# Restrict analysis to a local region around the fluid
roi_image = image[r1:r2, c1:c2]
roi_mask = mask[r1:r2, c1:c2]

# Separate fluid and non-fluid pixels
fluid_pixels = roi_image[roi_mask == 1]
nonfluid_pixels = roi_image[roi_mask == 0]

# Calculate statistics
print("FLUID INTENSITY STATISTICS")
print("Mean:", np.mean(fluid_pixels))
print("Standard deviation:", np.std(fluid_pixels))

print("\nNON-FLUID INTENSITY STATISTICS")
print("Mean:", np.mean(nonfluid_pixels))
print("Standard deviation:", np.std(nonfluid_pixels))

# Plot intensity distributions
plt.figure(figsize=(10, 6))

plt.hist(
    nonfluid_pixels,
    bins=50,
    density=True,
    alpha=0.6,
    label="Non-fluid"
)

plt.hist(
    fluid_pixels,
    bins=50,
    density=True,
    alpha=0.6,
    label="Fluid"
)

plt.xlabel("Normalized Pixel Intensity")
plt.ylabel("Probability Density")
plt.title("Fluid vs Non-fluid Intensity Distributions")
plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("results/images/intensity_distributions.png", dpi=150)
plt.show()
