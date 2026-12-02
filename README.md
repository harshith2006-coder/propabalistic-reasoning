# Probabilistic Segmentation of Retinal Fluid in OCT Images Using Markov Random Fields

## 1. Project Overview

This project implements an automated retinal fluid segmentation system for Optical Coherence Tomography (OCT) images using Gaussian Mixture Models (GMMs), Markov Random Fields (MRFs), and Graph Cut optimization.

The system classifies retinal pixels into two categories:
- Fluid
- Non-fluid

GMMs model the appearance distributions of the two classes, while MRFs incorporate spatial relationships between neighbouring pixels. Graph Cut optimization is used to obtain the final segmentation.

## 2. Methodology

The proposed pipeline consists of:

1. Dataset loading and inspection.
2. OCT image preprocessing and intensity normalization.
3. Automatic retinal tissue detection.
4. GMM training for fluid and non-fluid pixel distributions.
5. Calculation of class priors.
6. Construction of unary and pairwise MRF energy terms.
7. Graph Cut optimization for segmentation.
8. Evaluation against expert annotations.

The energy function is:

\[
E(X|I)=\sum_p D_p(X_p)+\lambda\sum_{(p,q)\in N}w_{pq}\mathbf{1}[X_p\ne X_q]
\]

where the unary term represents appearance-based costs and the pairwise term encourages spatial consistency.

## 3. Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib
- Scikit-learn
- Joblib
- PyMaxflow

## 4. Project Structure

```text
Retinal_Fluid_MRF/
│
├── dataset/
│   └── UMN_Dataset.mat
│
├── src/
│   ├── gaussian_model.py
│   ├── final_mrf_evaluation_masked.py
│   ├── final_independent_test.py
│   ├── batch_independent_test_subjects8_24.py
│   ├── compare_gmm_vs_mrf.py
│   └── other analysis and diagnostic scripts
│
├── models/
│   ├── fluid_gmm.pkl
│   ├── nonfluid_gmm.pkl
│   └── class_priors.npz
│
├── results/
│   ├── final_mrf_evaluation_masked/
│   ├── final_independent_test_subject7/
│   ├── final_independent_test_subjects8_24/
│   └── gmm_vs_mrf_comparison/
│
├── backups/
├── notebooks/
├── requirements.txt
└── README.md
```

## 5. Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## 6. Running the Project

Run commands from the project root directory.

### A. Train the GMM models

```bash
python .\src\gaussian_model.py
```

This trains the fluid and non-fluid GMMs and saves the models and class priors in the `models/` directory.

**Note:** The existing trained models are already provided. Running this command again will retrain them.

### B. Run validation

```bash
python .\src\final_mrf_evaluation_masked.py
```

This evaluates the GMM+MRF segmentation on the validation subject and saves metrics and visualizations.

### C. Run independent evaluation

```bash
python .\src\final_independent_test.py
```

This evaluates the frozen model against both expert annotations for Subject 7.

### D. Run extended evaluation

```bash
python .\src\batch_independent_test_subjects8_24.py
```

This evaluates the frozen model against the annotations available for Subjects 8–24.

## 7. Evaluation Metrics

The segmentation performance is measured using:

- Dice Similarity Coefficient (DSC)
- Intersection over Union (IoU)
- Precision
- Recall

Both expert annotations are evaluated separately.

## 8. Limitations

- Segmentation performance varies across subjects.
- Intensity-based appearance modelling can produce false-positive predictions.
- The spatial regularization term cannot fully compensate for poor appearance classification.
- Further improvements may be needed to improve generalization across different OCT scans.

## 9. Reproducibility

The trained GMM models, class priors, evaluation scripts, and experiment outputs are included in the project directory.

The model parameters used for the final evaluation are:

- Prior strength: 0.5
- Pairwise smoothness parameter: 2.0

The final evaluation uses the saved models rather than retraining them.
