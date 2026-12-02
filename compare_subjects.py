
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

print("Loading dataset...")
data = sio.loadmat("dataset/UMN_Dataset.mat")

subjects = data["AllSubjects"]
masks = data["ManualFluid1"]

fluid_values = []
nonfluid_values = []

# Examine 5 subjects and 5 scans per subject
subject_indices = [0, 1, 2, 3, 4]
scan_indices = [0, 6, 12, 18, 24]

for subject_idx in subject_indices:

    print(f"Processing subject {subject_idx + 1}...")

    images = subjects[0, subject_idx]
    annotations = masks[0, subject_idx]

    for scan_idx in scan_indices:

        image = images[:, :, scan_idx].astype(np.float32)
        mask = annotations[:, :, scan_idx]

        # Normalize using the image percentiles
        p1, p99 = np.percentile(image, [1, 99])
        image = np.clip(
            (image - p1) / (p99 - p1 + 1e-8),
            0, 1
        )

        # Restrict analysis to a region around annotated fluid
        rows, cols = np.where(mask == 1)

        if len(rows) == 0:
            continue

        margin = 40

        r1 = max(0, rows.min() - margin)
        r2 = min(image.shape[0], rows.max() + margin + 1)
        c1 = max(0, cols.min() - margin)
        c2 = min(image.shape[1], cols.max() + margin + 1)

        roi = image[r1:r2, c1:c2]
        roi_mask = mask[r1:r2, c1:c2]

        fluid = roi[roi_mask == 1]
        nonfluid = roi[roi_mask == 0]

        fluid_values.extend(fluid.tolist())

        # Sample non-fluid pixels to limit memory usage
        if len(nonfluid) > 5000:
            rng = np.random.default_rng(
                subject_idx * 100 + scan_idx
            )
            nonfluid = rng.choice(
                nonfluid, 5000, replace=False
            )

        nonfluid_values.extend(nonfluid.tolist())

fluid_values = np.asarray(fluid_values)
nonfluid_values = np.asarray(nonfluid_values)

print("\nMULTI-SUBJECT STATISTICS")
print("=" * 45)

print("Fluid pixels:", len(fluid_values))
print("Non-fluid samples:", len(nonfluid_values))

print("\nFluid mean:", np.mean(fluid_values))
print("Fluid std:", np.std(fluid_values))

print("\nNon-fluid mean:", np.mean(nonfluid_values))
print("Non-fluid std:", np.std(nonfluid_values))

# Plot distributions
plt.figure(figsize=(10, 6))

plt.hist(
    nonfluid_values,
    bins=60,
    density=True,
    alpha=0.6,
    label="Non-fluid"
)

plt.hist(
    fluid_values,
    bins=60,
    density=True,
    alpha=0.6,
    label="Fluid"
)

plt.xlabel("Normalized intensity")
plt.ylabel("Probability density")
plt.title("Intensity Distributions Across Five Subjects")
plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    "results/images/multi_subject_intensity.png",
    dpi=150
)
plt.show()

print("\nMulti-subject analysis complete!")
