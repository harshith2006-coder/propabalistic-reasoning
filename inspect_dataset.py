
import scipy.io as sio
import numpy as np

DATASET_PATH = "dataset/UMN_Dataset.mat"

print("Loading dataset...")

data = sio.loadmat(DATASET_PATH)

# Extract the three variables
subjects = data["AllSubjects"]
fluid1 = data["ManualFluid1"]
fluid2 = data["ManualFluid2"]

print("\nDATASET STRUCTURE")
print("=" * 50)

# Inspect first subject
for name, array in [
    ("AllSubjects", subjects),
    ("ManualFluid1", fluid1),
    ("ManualFluid2", fluid2)
]:
    print(f"\n{name}")
    print("Overall shape:", array.shape)
    print("First subject type:", type(array[0, 0]))

    first = array[0, 0]

    if isinstance(first, np.ndarray):
        print("First subject shape:", first.shape)
        print("First subject dtype:", first.dtype)
    else:
        print("First subject value:", first)

print("\nINSPECTION COMPLETE")
