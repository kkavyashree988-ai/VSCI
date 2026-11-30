# xDFAI for Video Source Camera Identification (VSCI)

## 1. Project Overview

This directory contains the implementation for extracting and analysing SHAP explanations for Video Source Camera Identification (VSCI).

The purpose of this project is to understand how a trained deep learning model identifies the source camera model from video frames.

The explainability pipeline uses SHAP (SHapley Additive exPlanations) to investigate the features influencing camera identification predictions.

### Main functionalities

- SHAP explanation extraction.
- SHAP explanation verification.
- SHAP variance analysis.
- Content dependency analysis.
- Top-K SHAP feature analysis.
- Top-K SHAP consistency analysis.
- Explanation analysis for ResNet and MobileNet models.

## 2. Prerequisites

Before running the project, prepare the dataset, trained model and Python environment.

### 2.1 Dataset Download

Download the QUFVD dataset from the following source:

- [QUFVD Dataset](https://www.dropbox.com/scl/fo/e1n8g65ramymnla23mbkm/AFPTuMSkZooxv7tFAqsKmOA?rlkey=ygtdptoe0zutih2umnle6ands&e=1&dl=0)
- [IFrameForEvalution20Class Dataset](https://www.dropbox.com/scl/fo/e1n8g65ramymnla23mbkm/ACqbp0Z20nuQ8Y6vmWJoOng/IFrameForEvalution20Class?dl=0&rlkey=ygtdptoe0zutih2umnle6ands&subfolder_nav_tracking=1)

For this workflow, the I-frame dataset is used.

The expected dataset structure is:

```text
IFrameForEvalution20Class/
│
├── FrameDatabaseTraining/
│
├── FrameDatabaseValidation/
│
└── FrameDatabaseTesting/
```

The dataset must be downloaded separately. It is not included in this repository.

### 2.2 Trained Model

A trained VSCI classification model is required before extracting SHAP explanations.

The original camera identification implementation is available at:

[Source Camera Device Identification GitHub Repository](https://github.com/bgswaroop/scd-videos)

Research paper:

[Source Camera Device Identification from Videos](https://link.springer.com/article/10.1007/s42979-022-01202-0)

Train the model using the VSCI training implementation or use a compatible pretrained checkpoint.

You must know the checkpoint path before proceeding.

**Important:** The SHAP extraction stage does not train the classification model. It explains predictions made by an already-trained model.

## 3. Environment Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/kkavyashree988-ai/VSCI.git
cd VSCI/xDFAI_for_VSCI
```

Alternatively, if you already downloaded the project, navigate to the directory:

```bash
cd xDFAI_for_VSCI
```

### Step 2: Create a Python environment

```bash
python -m venv xdfai_env
source xdfai_env/bin/activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use compatible TensorFlow, Keras and SHAP versions. If you already have a working GPU environment, do not unnecessarily replace its existing TensorFlow installation.

## 4. Configure the Project

Before running SHAP extraction, configure the paths in the relevant Python scripts.

Open:

```bash
nano extract_original_shap.py
```

Locate and configure the following variables:

| Variable | Purpose |
|---|---|
| `classifier_path` | Path to the trained classification model |
| `save_dir` | Directory where SHAP extraction results are saved |

Set these variables to the actual paths on your computer.

Also verify that the model architecture, custom layers, input
