
import scipy.io as sio
from PIL import Image
from pathlib import Path
import numpy as np

# Load the existing UMN dataset
data = sio.loadmat("dataset/UMN_Dataset.mat")
subjects = data["AllSubjects"]

# Folder where individual OCT images will be saved
output_dir = Path("test_images")
output_dir.mkdir(exist_ok=True)

# Select 10 scans from different subjects
selected_scans = [
    (7, 1),
    (7, 5),
    (7, 10),
    (8, 3),
    (8, 12),
    (9, 5),
    (10, 8),
    (11, 15),
    (12, 20),
    (13, 10),
]

for subject_num, scan_num in selected_scans:

    # MATLAB indexing starts at 1; Python starts at 0
    volume = subjects[0, subject_num - 1]
    image = volume[:, :, scan_num - 1]

    # Save as an individual grayscale PNG
    image = np.asarray(image, dtype=np.uint8)
    filename = f"Subject_{subject_num}_Scan_{scan_num}.png"

    Image.fromarray(image).save(output_dir / filename)

    print(f"Saved: {filename}")

print("\nSuccessfully exported all selected OCT images!")
