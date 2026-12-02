
import scipy.io as sio
import numpy as np

DATASET_PATH = "dataset/UMN_Dataset.mat"

data = sio.loadmat(DATASET_PATH)

for expert_name in ["ManualFluid1", "ManualFluid2"]:
    print(f"\n{'=' * 55}")
    print(f"{expert_name}")
    print("=" * 55)

    subjects = data[expert_name]

    for subject_index in range(7, 24):
        subject = subjects[0, subject_index]
        subject = np.asarray(subject)

        if subject.dtype == object:
            scans = subject.flatten()
        elif subject.ndim == 3:
            scans = [subject[:, :, i] for i in range(subject.shape[2])]
        else:
            scans = [subject]

        annotated_scans = 0
        total_fluid_pixels = 0

        for scan in scans:
            scan = np.asarray(scan)

            if scan.size > 0 and np.any(scan > 0):
                annotated_scans += 1
                total_fluid_pixels += np.count_nonzero(scan)

        print(
            f"Subject {subject_index + 1:02d}: "
            f"{annotated_scans:2d} annotated scans | "
            f"{total_fluid_pixels:,} fluid pixels"
        )
