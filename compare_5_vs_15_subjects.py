"""
Paired comparison: 5-subject baseline GMM vs 15-subject expanded GMM.

Both models are evaluated on exactly the same annotated scans from
Subjects 19-24, with identical preprocessing and MRF/Graph Cut settings.

Run from the project root:
    python .\src\compare_5_vs_15_subjects.py

Requires the existing:
    src/evaluate_expanded_15_subjects.py
    baseline_5_subjects/models/{fluid_gmm.pkl,nonfluid_gmm.pkl,class_priors.npz}
    models/expanded_15_subjects/{fluid_gmm.pkl,nonfluid_gmm.pkl,class_priors.npz}

Outputs:
    results/model_comparison_5_vs_15_subjects/
"""

import os
import csv
import time
import importlib.util
import joblib
import scipy.io as sio
import numpy as np

# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
DATASET_PATH = "dataset/UMN_Dataset.mat"

BASELINE_DIR = "baseline_5_subjects/models"
EXPANDED_DIR = "models/expanded_15_subjects"

SUBJECTS_TO_EVALUATE = [19, 20, 21, 22, 23, 24]

PRIOR_STRENGTH = 0.5
LAMBDA_SMOOTH = 2.0

OUTPUT_ROOT = "results/model_comparison_5_vs_15_subjects"
BASELINE_OUTPUT = os.path.join(OUTPUT_ROOT, "baseline_5_subjects")
EXPANDED_OUTPUT = os.path.join(OUTPUT_ROOT, "expanded_15_subjects")

HELPER_SCRIPT = os.path.join("src", "evaluate_expanded_15_subjects.py")


def load_helper_module():
    """Reuse the already-tested preprocessing, Graph Cut and metric functions."""
    if not os.path.exists(HELPER_SCRIPT):
        raise FileNotFoundError(
            f"Could not find {HELPER_SCRIPT}. Keep this comparison script "
            "inside the project and retain evaluate_expanded_15_subjects.py."
        )

    spec = importlib.util.spec_from_file_location("expanded_eval_helpers", HELPER_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # These are module-level values used inside run_graph_cut().
    module.PRIOR_STRENGTH = PRIOR_STRENGTH
    module.LAMBDA_SMOOTH = LAMBDA_SMOOTH
    return module


def check_files():
    required = [
        DATASET_PATH,
        HELPER_SCRIPT,
        os.path.join(BASELINE_DIR, "fluid_gmm.pkl"),
        os.path.join(BASELINE_DIR, "nonfluid_gmm.pkl"),
        os.path.join(BASELINE_DIR, "class_priors.npz"),
        os.path.join(EXPANDED_DIR, "fluid_gmm.pkl"),
        os.path.join(EXPANDED_DIR, "nonfluid_gmm.pkl"),
        os.path.join(EXPANDED_DIR, "class_priors.npz"),
    ]
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "Required file(s) missing:\n" + "\n".join(missing)
        )


def load_model_set(directory, helper):
    fluid = joblib.load(os.path.join(directory, "fluid_gmm.pkl"))
    nonfluid = joblib.load(os.path.join(directory, "nonfluid_gmm.pkl"))
    fluid_prior, nonfluid_prior = helper.load_class_priors(
        os.path.join(directory, "class_priors.npz")
    )
    return {
        "fluid": fluid,
        "nonfluid": nonfluid,
        "fluid_prior": fluid_prior,
        "nonfluid_prior": nonfluid_prior,
    }


def evaluate_model_on_scan(helper, model, roi_image, roi_mask, roi_expert):
    prediction, probability, energy, beta = helper.run_graph_cut(
        roi_image,
        roi_mask,
        model["fluid"],
        model["nonfluid"],
        model["fluid_prior"],
        model["nonfluid_prior"],
    )
    dice, iou, precision, recall, pred_count, expert_count = (
        helper.calculate_metrics(prediction, roi_expert, roi_mask)
    )
    return {
        "prediction": prediction,
        "probability": probability,
        "energy": energy,
        "beta": beta,
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "predicted_pixels": pred_count,
        "expert_pixels": expert_count,
    }


def write_csv(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    start = time.time()
    print("=" * 72)
    print("PAIRED GMM + MRF + GRAPH CUT COMPARISON: 5 SUBJECTS vs 15 SUBJECTS")
    print("=" * 72)
    print("Evaluation subjects:", SUBJECTS_TO_EVALUATE)
    print("Prior strength:", PRIOR_STRENGTH)
    print("Lambda smoothness:", LAMBDA_SMOOTH)

    check_files()
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    os.makedirs(BASELINE_OUTPUT, exist_ok=True)
    os.makedirs(EXPANDED_OUTPUT, exist_ok=True)

    helper = load_helper_module()

    print("\nLoading original baseline model (trained on Subjects 1-5)...")
    baseline = load_model_set(BASELINE_DIR, helper)
    print("Baseline fluid prior:", f'{baseline["fluid_prior"]:.8f}')

    print("\nLoading expanded model (trained on Subjects 1-15)...")
    expanded = load_model_set(EXPANDED_DIR, helper)
    print("Expanded fluid prior:", f'{expanded["fluid_prior"]:.8f}')

    print("\nLoading OCT dataset...")
    data = sio.loadmat(DATASET_PATH)
    if "AllSubjects" not in data or "ManualFluid1" not in data:
        raise KeyError("Dataset must contain AllSubjects and ManualFluid1.")

    subjects = data["AllSubjects"]
    annotations_all = data["ManualFluid1"]

    for subject_number in SUBJECTS_TO_EVALUATE:
        if subject_number < 1 or subject_number > subjects.shape[1]:
            raise ValueError(
                f"Subject {subject_number} is outside the dataset range."
            )

    all_rows = []
    skipped_rows = []
    per_subject_rows = []

    model_specs = [
        ("baseline_5_subjects", baseline, BASELINE_OUTPUT),
        ("expanded_15_subjects", expanded, EXPANDED_OUTPUT),
    ]

    for subject_number in SUBJECTS_TO_EVALUATE:
        subject_index = subject_number - 1
        images = subjects[0, subject_index]
        annotations = annotations_all[0, subject_index]

        if images.shape != annotations.shape:
            raise ValueError(
                f"Image/annotation shape mismatch for Subject {subject_number}: "
                f"{images.shape} vs {annotations.shape}"
            )

        scan_indices = [
            i for i in range(annotations.shape[2])
            if np.any(annotations[:, :, i] == 1)
        ]
        print("\n" + "-" * 72)
        print(f"SUBJECT {subject_number}: {len(scan_indices)} annotated scans")
        print("-" * 72)

        subject_metric_values = {
            "baseline_5_subjects": [],
            "expanded_15_subjects": [],
        }

        for position, scan_idx in enumerate(scan_indices, start=1):
            scan_number = scan_idx + 1
            print(
                f"\n[{position}/{len(scan_indices)}] "
                f"Subject {subject_number}, Scan {scan_number}"
            )

            original = images[:, :, scan_idx].astype(np.float32)
            normalized = helper.normalize_image(original)
            expert = annotations[:, :, scan_idx] == 1

            # Detect the ROI once, using only the OCT image. Both models
            # receive the exact same normalized image, mask and annotation.
            full_mask = helper.detect_retinal_tissue(normalized)
            if not np.any(full_mask):
                print("No retinal tissue detected; scan skipped for both models.")
                skipped_rows.append([subject_number, scan_number, "no_tissue"])
                continue

            roi_image, roi_mask, bounds = helper.crop_to_mask(
                normalized, full_mask
            )
            r1, r2, c1, c2 = bounds
            roi_expert = expert[r1:r2, c1:c2]

            for model_name, model, output_dir in model_specs:
                result = evaluate_model_on_scan(
                    helper, model, roi_image, roi_mask, roi_expert
                )

                subject_metric_values[model_name].append([
                    result["dice"], result["iou"],
                    result["precision"], result["recall"]
                ])

                image_dir = os.path.join(
                    output_dir, f"subject{subject_number}", "images"
                )
                os.makedirs(image_dir, exist_ok=True)

                full_prediction = np.zeros(expert.shape, dtype=np.uint8)
                full_prediction[r1:r2, c1:c2] = result["prediction"]
                full_prediction[~full_mask] = 0

                image_path = helper.save_visualization(
                    normalized,
                    full_prediction,
                    full_mask,
                    expert,
                    result["probability"],
                    bounds,
                    subject_number,
                    scan_number,
                    (
                        result["dice"], result["iou"],
                        result["precision"], result["recall"]
                    ),
                    image_dir,
                )

                all_rows.append([
                    subject_number,
                    scan_number,
                    model_name,
                    result["dice"],
                    result["iou"],
                    result["precision"],
                    result["recall"],
                    result["predicted_pixels"],
                    result["expert_pixels"],
                    result["energy"],
                    result["beta"],
                    image_path,
                ])

                print(
                    f"  {model_name}: Dice={result['dice']:.5f}, "
                    f"IoU={result['iou']:.5f}, "
                    f"Precision={result['precision']:.5f}, "
                    f"Recall={result['recall']:.5f}"
                )

        # Subject-level means, calculated independently for each model.
        for model_name, _, _ in model_specs:
            values = np.asarray(subject_metric_values[model_name], dtype=float)
            if values.size == 0:
                raise RuntimeError(
                    f"No scans evaluated for Subject {subject_number}, "
                    f"model {model_name}."
                )
            means = np.mean(values, axis=0)
            per_subject_rows.append([
                subject_number, model_name, len(values),
                means[0], means[1], means[2], means[3]
            ])

    if not all_rows:
        raise RuntimeError("No scans were evaluated.")

    header = [
        "Subject", "Scan", "Model", "Dice", "IoU", "Precision", "Recall",
        "Predicted_Fluid_Pixels_In_Mask", "Expert_Fluid_Pixels_In_Mask",
        "Graph_Energy", "Beta", "Visualization_Path"
    ]
    write_csv(os.path.join(OUTPUT_ROOT, "all_scan_metrics.csv"), all_rows, header)

    per_subject_header = [
        "Subject", "Model", "Scans_Evaluated",
        "Mean_Dice", "Mean_IoU", "Mean_Precision", "Mean_Recall"
    ]
    write_csv(
        os.path.join(OUTPUT_ROOT, "per_subject_summary.csv"),
        per_subject_rows,
        per_subject_header,
    )

    if skipped_rows:
        write_csv(
            os.path.join(OUTPUT_ROOT, "skipped_scans.csv"),
            skipped_rows,
            ["Subject", "Scan", "Reason"],
        )

    # Paired comparison: the same scan must have results for both models.
    paired = {}
    for row in all_rows:
        key = (int(row[0]), int(row[1]))
        paired.setdefault(key, {})[row[2]] = row

    paired_rows = []
    for (subject_number, scan_number), model_results in sorted(paired.items()):
        if (
            "baseline_5_subjects" not in model_results
            or "expanded_15_subjects" not in model_results
        ):
            continue
        base = model_results["baseline_5_subjects"]
        exp = model_results["expanded_15_subjects"]
        paired_rows.append([
            subject_number, scan_number,
            base[3], exp[3], exp[3] - base[3],
            base[4], exp[4], exp[4] - base[4],
            base[5], exp[5], exp[5] - base[5],
            base[6], exp[6], exp[6] - base[6],
        ])

    paired_header = [
        "Subject", "Scan",
        "Baseline_Dice", "Expanded_Dice", "Dice_Change",
        "Baseline_IoU", "Expanded_IoU", "IoU_Change",
        "Baseline_Precision", "Expanded_Precision", "Precision_Change",
        "Baseline_Recall", "Expanded_Recall", "Recall_Change",
    ]
    write_csv(
        os.path.join(OUTPUT_ROOT, "paired_scan_comparison.csv"),
        paired_rows,
        paired_header,
    )

    # Macro averages across all paired scans; every scan has equal weight.
    baseline_values = np.asarray(
        [[r[2], r[3], r[4], r[5]] for r in per_subject_rows
         if r[1] == "baseline_5_subjects"], dtype=float
    )
    expanded_values = np.asarray(
        [[r[2], r[3], r[4], r[5]] for r in per_subject_rows
         if r[1] == "expanded_15_subjects"], dtype=float
    )
    # Use scan-level rows for the actual overall macro average.
    base_scan_values = np.asarray([
        [r[3], r[4], r[5], r[6]] for r in all_rows
        if r[2] == "baseline_5_subjects"
    ], dtype=float)
    exp_scan_values = np.asarray([
        [r[3], r[4], r[5], r[6]] for r in all_rows
        if r[2] == "expanded_15_subjects"
    ], dtype=float)

    if len(base_scan_values) != len(exp_scan_values):
        raise RuntimeError(
            "The two models were not evaluated on the same number of scans."
        )

    base_mean = np.mean(base_scan_values, axis=0)
    exp_mean = np.mean(exp_scan_values, axis=0)
    delta = exp_mean - base_mean

    summary_path = os.path.join(OUTPUT_ROOT, "comparison_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("PAIRED COMPARISON: 5-SUBJECT vs 15-SUBJECT GMM\\n")
        f.write("=" * 58 + "\\n")
        f.write("Baseline GMM training subjects: 1-5\\n")
        f.write("Expanded GMM training subjects: 1-15\\n")
        f.write(f"Common evaluation subjects: {SUBJECTS_TO_EVALUATE}\\n")
        f.write(f"Paired scans evaluated: {len(base_scan_values)}\\n")
        f.write(f"Scans skipped for both models: {len(skipped_rows)}\\n")
        f.write(f"Prior strength: {PRIOR_STRENGTH}\\n")
        f.write(f"Lambda smoothness: {LAMBDA_SMOOTH}\\n\\n")
        f.write("Overall scan-level macro averages\\n")
        f.write("Metric       Baseline(1-5)  Expanded(1-15)  Change\\n")
        for name, b, e, d in zip(
            ["Dice", "IoU", "Precision", "Recall"],
            base_mean, exp_mean, delta
        ):
            f.write(f"{name:<11} {b:>13.6f} {e:>15.6f} {d:>9.6f}\\n")
        f.write("\\nPositive change means the expanded model scored higher.\\n")
        f.write(
            "Both models were evaluated on the same scans with the same "
            "preprocessing, retinal mask, prior strength, smoothness, "
            "MRF formulation and Graph Cut implementation.\\n"
        )
        f.write(
            "Subjects 19-24 are a common comparison set; they were part "
            "of earlier exploratory evaluation, so they should not be "
            "described as a completely untouched test set.\\n"
        )

    print("\n" + "=" * 72)
    print("FINAL PAIRED COMPARISON")
    print("=" * 72)
    print(f"Paired scans evaluated: {len(base_scan_values)}")
    print("Metric       Baseline(1-5)  Expanded(1-15)  Change")
    for name, b, e, d in zip(
        ["Dice", "IoU", "Precision", "Recall"],
        base_mean, exp_mean, delta
    ):
        print(f"{name:<11} {b:>13.6f} {e:>15.6f} {d:>9.6f}")

    print("\nSaved:")
    print(os.path.join(OUTPUT_ROOT, "all_scan_metrics.csv"))
    print(os.path.join(OUTPUT_ROOT, "per_subject_summary.csv"))
    print(os.path.join(OUTPUT_ROOT, "paired_scan_comparison.csv"))
    print(summary_path)
    print(f"Elapsed: {time.time() - start:.1f} seconds")
    print("\nComparison complete.")


if __name__ == "__main__":
    main()
