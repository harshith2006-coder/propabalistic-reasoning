import os
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

from scipy import ndimage
from scipy.ndimage import median_filter, gaussian_filter1d

# ============================================================
# BATCH RETINAL ROI CHECK
# Subject 6, scans used in the previous MRF evaluation.
#
# This is diagnostic only. It does not train models or overwrite
# any existing project file.
# ============================================================

DATASET_PATH = "dataset/UMN_Dataset.mat"
OUTPUT_DIR = "results/images/roi_batch_diagnostic"
SUBJECT_INDEX = 5  # Subject 6

# Same annotated scans used in the previous MRF evaluation.
SCAN_NUMBERS = [3, 4, 15, 16, 17, 18, 19, 20]
SCAN_INDICES = [n - 1 for n in SCAN_NUMBERS]

SEARCH_TOP = 35
SEARCH_BOTTOM = 310


def normalize_image(image):
    image = np.asarray(image, dtype=np.float32)
    p1, p99 = np.percentile(image, [1, 99])
    return np.clip((image - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)


def detect_current_tissue_mask(image):
    smoothed = ndimage.gaussian_filter(image, sigma=1.5)
    binary = smoothed > 0.18
    cleaned = ndimage.binary_closing(
        binary, structure=np.ones((5, 15), dtype=bool)
    )
    cleaned = ndimage.binary_fill_holes(cleaned)

    labels, count = ndimage.label(cleaned)
    if count == 0:
        return np.zeros(image.shape, dtype=bool)

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == np.argmax(sizes)

    return ndimage.binary_opening(
        mask, structure=np.ones((3, 5), dtype=bool)
    )


def detect_candidate_band(image):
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

        upper_region = grad_col[top_start:top_end]
        if upper_region.size == 0:
            continue

        top = top_start + int(np.argmax(upper_region))

        lower_start = min(top + 25, bottom_limit - 1)
        lower_region = grad_col[lower_start:bottom_limit]
        if lower_region.size == 0:
            continue

        bottom = lower_start + int(np.argmin(lower_region))

        if 25 <= (bottom - top) <= 190:
            top_boundary[col] = top
            bottom_boundary[col] = bottom

    valid = np.isfinite(top_boundary) & np.isfinite(bottom_boundary)
    if np.count_nonzero(valid) < width * 0.5:
        return None, None, None

    columns = np.arange(width)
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

    candidate = np.zeros((height, width), dtype=bool)
    for col in range(width):
        top = int(np.clip(round(top_boundary[col]), 0, height - 1))
        bottom = int(np.clip(round(bottom_boundary[col]), 0, height - 1))
        if bottom > top:
            candidate[top:bottom + 1, col] = True

    return candidate, top_boundary, bottom_boundary


def calculate_coverage(annotation, mask):
    total = int(np.count_nonzero(annotation))
    inside = int(np.count_nonzero(annotation & mask))
    percentage = 100.0 * inside / total if total else float("nan")
    return total, inside, percentage


def main():
    print("Loading dataset...")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}. "
            "Run this script from the project root."
        )

    data = sio.loadmat(DATASET_PATH)
    images = data["AllSubjects"][0, SUBJECT_INDEX]
    masks1 = data["ManualFluid1"][0, SUBJECT_INDEX]
    masks2 = data["ManualFluid2"][0, SUBJECT_INDEX]

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    rows = []
    figure, axes = plt.subplots(
        len(SCAN_NUMBERS), 3,
        figsize=(17, 4.2 * len(SCAN_NUMBERS))
    )

    for row, (scan_number, scan_index) in enumerate(
        zip(SCAN_NUMBERS, SCAN_INDICES)
    ):
        image = normalize_image(images[:, :, scan_index])
        expert1 = masks1[:, :, scan_index] == 1
        expert2 = masks2[:, :, scan_index] == 1

        current = detect_current_tissue_mask(image)
        candidate, top_line, bottom_line = detect_candidate_band(image)

        if candidate is None:
            print(
                f"Scan {scan_number}: candidate detector failed "
                "(not enough valid columns)."
            )
            candidate = np.zeros(image.shape, dtype=bool)

        _, _, current_cov1 = calculate_coverage(expert1, current)
        _, _, current_cov2 = calculate_coverage(expert2, current)
        _, _, candidate_cov1 = calculate_coverage(expert1, candidate)
        _, _, candidate_cov2 = calculate_coverage(expert2, candidate)

        current_area = 100.0 * np.mean(current)
        candidate_area = 100.0 * np.mean(candidate)

        rows.append((
            scan_number, current_area, current_cov1, current_cov2,
            candidate_area, candidate_cov1, candidate_cov2
        ))

        print(f"\nSUBJECT 6, SCAN {scan_number}")
        print("-" * 55)
        print(f"Current mask area: {current_area:.2f}%")
        print(f"  Expert 1 coverage: {current_cov1:.2f}%")
        print(f"  Expert 2 coverage: {current_cov2:.2f}%")
        print(f"Candidate mask area: {candidate_area:.2f}%")
        print(f"  Expert 1 coverage: {candidate_cov1:.2f}%")
        print(f"  Expert 2 coverage: {candidate_cov2:.2f}%")

        ax = axes[row, 0]
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Scan {scan_number}: Original OCT")

        ax = axes[row, 1]
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.imshow(
            np.ma.masked_where(~current, current),
            cmap="autumn", alpha=0.38, vmin=0, vmax=1
        )
        ax.set_title(
            f"Current mask: {current_area:.1f}% area\n"
            f"E1 {current_cov1:.1f}% | E2 {current_cov2:.1f}%"
        )

        ax = axes[row, 2]
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.imshow(
            np.ma.masked_where(~candidate, candidate),
            cmap="winter", alpha=0.38, vmin=0, vmax=1
        )
        ax.set_title(
            f"Candidate band: {candidate_area:.1f}% area\n"
            f"E1 {candidate_cov1:.1f}% | E2 {candidate_cov2:.1f}%"
        )

        for ax in axes[row]:
            ax.axis("off")

    plt.suptitle(
        "Subject 6: Retinal ROI comparison across annotated scans\n"
        "Orange = current threshold mask | Blue-green = experimental band",
        fontsize=15
    )
    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR, "subject6_roi_batch_comparison.png"
    )
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(figure)

    print("\n" + "=" * 72)
    print("BATCH DIAGNOSTIC COMPLETE")
    print("=" * 72)
    print("Scan | Current area | Current E1/E2 | Candidate area | Candidate E1/E2")
    for item in rows:
        scan, ca, ce1, ce2, ba, be1, be2 = item
        print(
            f"{scan:>4} | {ca:>11.2f}% | "
            f"{ce1:>6.2f}/{ce2:>6.2f}% | "
            f"{ba:>13.2f}% | {be1:>6.2f}/{be2:>6.2f}%"
        )

    print("\nSaved comparison image:", output_path)
    print("Diagnostic only: no model or existing script was changed.")


if __name__ == "__main__":
    main()
