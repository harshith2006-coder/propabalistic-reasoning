
import scipy.io as sio
import numpy as np

from sklearn.mixture import GaussianMixture

print("Loading dataset...")

data = sio.loadmat("dataset/UMN_Dataset.mat")

subjects = data["AllSubjects"]
masks = data["ManualFluid1"]

fluid_values = []
nonfluid_values = []

rng = np.random.default_rng(42)

# Use the same five subjects and five scans
subject_indices = [0, 1, 2, 3, 4]
scan_indices = [0, 6, 12, 18, 24]

for subject_idx in subject_indices:

    images = subjects[0, subject_idx]
    annotations = masks[0, subject_idx]

    for scan_idx in scan_indices:

        image = images[:, :, scan_idx].astype(np.float32)
        mask = annotations[:, :, scan_idx]

        # Normalize image
        p1, p99 = np.percentile(image, [1, 99])

        image = np.clip(
            (image - p1) / (p99 - p1 + 1e-8),
            0, 1
        )

        # Restrict to a region around annotated fluid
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

        # Sample up to 5000 pixels per class per scan
        fluid = rng.choice(
            fluid,
            min(len(fluid), 5000),
            replace=False
        )

        nonfluid = rng.choice(
            nonfluid,
            min(len(nonfluid), 5000),
            replace=False
        )

        fluid_values.extend(fluid)
        nonfluid_values.extend(nonfluid)

# Convert into sklearn input format
fluid_data = np.array(fluid_values).reshape(-1, 1)
nonfluid_data = np.array(nonfluid_values).reshape(-1, 1)

print("\nPIXEL SAMPLES")
print("Fluid:", len(fluid_data))
print("Non-fluid:", len(nonfluid_data))


def compare_models(values, class_name):

    print(f"\n{class_name.upper()} GAUSSIAN MODEL")
    print("-" * 45)

    results = []

    for components in range(1, 5):

        model = GaussianMixture(
            n_components=components,
            covariance_type="full",
            random_state=42,
            n_init=3,
            reg_covar=1e-5
        )

        model.fit(values)

        bic = model.bic(values)
        aic = model.aic(values)

        results.append((components, bic, aic))

        print(
            f"Components: {components} | "
            f"BIC: {bic:.2f} | "
            f"AIC: {aic:.2f}"
        )

    best = min(results, key=lambda x: x[1])

    print(
        f"\nBest component count for {class_name}: "
        f"{best[0]}"
    )

    return results


fluid_results = compare_models(fluid_data, "Fluid")

nonfluid_results = compare_models(
    nonfluid_data,
    "Non-fluid"
)

print("\nMODEL SELECTION COMPLETE")
