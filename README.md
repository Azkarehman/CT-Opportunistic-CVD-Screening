<div align="center">

# Opportunistic Cardiovascular Risk Screening from Abdominal CT

### Opportunistic AI for enhanced cardiovascular disease risk stratification using abdominal CT scans

[![Paper](https://img.shields.io/badge/Paper-CMIG%202025-blue)](https://doi.org/10.1016/j.compmedimag.2025.102493)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.compmedimag.2025.102493-green)](https://doi.org/10.1016/j.compmedimag.2025.102493)
[![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-fastai%20%7C%20timm-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

**Azka Rehman, Jaewon Kim, Hyeokjong Lee, Jooyoung Chang, Sang Min Park**

*Computerized Medical Imaging and Graphics*, 120: 102493 (2025)

</div>

---

## Overview

Routine abdominal CT scans are ordered for many reasons, but rarely to assess cardiovascular risk. This project asks whether a deep learning model can estimate that risk from scans that were **already taken**, with no extra imaging, radiation or cost. This approach is called opportunistic screening.

The pipeline predicts clinical markers and body composition directly from CT, combines them into an **Abdominal-CVD (ACVD) score**, and validates that score against cardiovascular outcomes and the Framingham Risk Score.

## Pipeline

<p align="center">
  <img src="docs/figures/workflow.png" alt="Overall workflow: database, data preprocessing and body composition, data selection, deep learning model development and clinical validation" width="90%"><br>
  <sub><b>Overall workflow</b>, from CT and clinical data to the ACVD score and its clinical validation.</sub>
</p>

| Step | What it does |
|:--|:--|
| **1. Preprocessing and body composition** | Select one axial series per abdominal CT, convert DICOM to NIfTI, and measure muscle, subcutaneous fat and visceral fat (area and attenuation) with [Comp2Comp](https://github.com/StanfordMIMI/Comp2Comp). |
| **2. Clinical marker prediction** | CNNs (via `timm` and fastai) predict age, sex, BMI and blood-test values (glucose, HbA1c, triglycerides, cholesterol, LDL, HDL, hemoglobin, eGFR) from CT. |
| **3. Deep survival models** | DeepSurv (final model: `deepsurv_v5_final.py`) and DeepHit (single-event and competing-risk) models are trained on CT for cardiovascular outcomes. |
| **4. Composite risk score and validation** | Cox proportional-hazards models combine the predicted markers into a risk score, compared with the Framingham Risk Score using C-index, hazard ratios and Kaplan–Meier curves. |
| **5. Explainability** | Grad-CAM and SmoothGrad maps show which anatomy drives the predictions. |

## Results

<table>
  <tr>
    <td align="center" width="50%">
      <img src="04_risk_score_validation/figures/cumulative_incidence.png" alt="Cumulative incidence of CVD by ACVD score tertile" width="100%"><br>
      <sub><b>CVD cumulative incidence by ACVD score tertile.</b> Patients in the high tertile have a clearly higher event rate.</sub>
    </td>
    <td align="center" width="50%">
      <img src="04_risk_score_validation/figures/roc_sex.png" alt="ROC curve for sex prediction from CT" width="100%"><br>
      <sub><b>Sex prediction from abdominal CT</b> (AUC = 0.90).</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="04_risk_score_validation/figures/bland_altman.png" alt="Bland–Altman plots for CT-predicted clinical markers and body composition" width="90%"><br>
  <sub><b>Bland–Altman agreement</b> between CT-predicted and measured clinical markers and body-composition values.</sub>
</p>

*See the paper for the full results, including C-index and hazard-ratio comparisons with the Framingham Risk Score.*

## Repository Layout

Folders are numbered in pipeline order.

| Folder | Contents | Start with |
|:--|:--|:--|
| `01_preprocessing/` | DICOM series selection, Comp2Comp segmentation, NIfTI handling, cohort and clinical data construction | `ct_series_selection.ipynb`, `run_comp2comp.py`, `cohort_selection.ipynb` |
| `02_marker_prediction/` | Models that predict clinical markers from CT | `train_model.py`, `evaluate_regression.ipynb` |
| `03_survival_models/deepsurv/` | DeepSurv training and evaluation | `deepsurv_v5_final.py` (final model) |
| `03_survival_models/deephit/` | DeepHit single-event and competing-risk models | `single_event.py`, `competing_risk/train_v2.py` |
| `04_risk_score_validation/` | Composite risk score, Cox validation, Framingham comparison, figures | `composite_score_with_mixup.ipynb` |
| `05_explainability/` | Grad-CAM and SmoothGrad explanations | `gradcam_paper_figures.ipynb` |
| `docs/` | Original project notes and environment troubleshooting | |

> Files ending in `_v1`, `_v2`, … are earlier iterations kept for reference. The highest version, or the file marked `final`, is the one used in the paper.

## Getting Started

### Setup

Python 3.9 with a CUDA-enabled PyTorch build:

```bash
git clone https://github.com/Azkarehman/CT-Opportunistic-CVD-Screening.git
cd CT-Opportunistic-CVD-Screening
pip install -r requirements.txt
```

Comp2Comp needs its own environment, so follow its [installation guide](https://github.com/StanfordMIMI/Comp2Comp). See `docs/comp2comp_install_issues.txt` and `docs/cuda_pytorch_issues.txt` for problems we ran into.

### Paths

File paths use placeholders that you need to point to your own data:

| Placeholder | Meaning |
|:--|:--|
| `<PROJECT_ROOT>` | Working directory for scans, segmentations and intermediate files |
| `<RAW_DICOM_ROOT>` | Raw DICOM storage |
| `<EXTERNAL_DB_ROOT>`, `<EXTERNAL_FUNDOSCOPY_COHORT>` | Clinical cohort tables |

Credentials are read from environment variables, never stored in the code:

| Variable | Used by |
|:--|:--|
| `RECOMIA_EMAIL`, `RECOMIA_PASSWORD` | `01_preprocessing/download_recomia_segmentations.ipynb` |
| `WANDB_API_KEY` | Training scripts that log to Weights & Biases (or run `wandb login`) |
| `HF_TOKEN` | `03_survival_models/deephit/competing_risk/reshuffle_data.ipynb` |

## Data Availability

This repository contains **code only**. The CT scans and clinical data come from a hospital cohort and cannot be shared, so no patient-level data, trained weights or experiment logs are included. Notebook outputs have been cleared.

## Citation

If you find this work useful, please cite:

```bibtex
@article{rehman2025opportunistic,
  title   = {Opportunistic AI for enhanced cardiovascular disease risk stratification using abdominal CT scans},
  author  = {Rehman, Azka and Kim, Jaewon and Lee, Hyeokjong and Chang, Jooyoung and Park, Sang Min},
  journal = {Computerized Medical Imaging and Graphics},
  volume  = {120},
  pages   = {102493},
  year    = {2025},
  doi     = {10.1016/j.compmedimag.2025.102493}
}
```
