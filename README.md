# xDFAI for Video Source Camera Identification (VSCI)

## 1. Overview

This repository contains the explainability and analysis component for Video Source Camera Identification (VSCI).

The project uses SHAP (SHapley Additive exPlanations) to understand why a deep learning model predicts a particular camera model from video frames.

The implementation supports:

- SHAP explanation extraction.
- SHAP explanation verification.
- SHAP variance analysis.
- Content dependency analysis.
- Top-K SHAP analysis.
- SHAP consistency analysis.
- Analysis of explanations generated from camera identification models.

The goal is to make camera identification predictions more interpretable and investigate whether the model relies on meaningful camera-related features.

## 2. Project Workflow

The complete workflow consists of the following stages:

1. Prepare the QUFVD dataset.
2. Train the VSCI classification model.
3. Select a trained model checkpoint.
4. Configure the model and dataset paths.
5. Extract SHAP explanations.
6. Analyse the generated explanations.
7. Examine the resulting visualisations and analysis files.

**Important:** This folder contains the explainability and analysis implementation. Model training must be performed using the VSCI training project before running SHAP extraction.

## 3. Requirements

### Software requirements

- Python 3.10 or compatible version.
- TensorFlow.
- Keras.
- NumPy.
- Pandas.
- SciPy.
- Scikit-learn.
- Matplotlib.
- Seaborn.
- Pillow.
- OpenCV.
- SHAP.
- FFmpeg (if required by the video-processing workflow).

### Install dependencies

Open a terminal and navigate to the project directory:

```bash
cd xDFAI_for_VSCI
```

Create and activate a virtual environment if necessary:

```bash
python -m venv xdfai_env
source xdfai_env/bin/activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use a compatible TensorFlow/Keras environment. If you already have a working GPU environment, avoid replacing its TensorFlow installation unnecessarily.

## 4. Dataset Preparation

This project uses the QUFVD dataset.

The dataset is not included in this GitHub repository. Obtain it from its official source and follow the dataset's terms of use.

The expected dataset should contain the appropriate training, validation and testing frame directories.

For example:

```text
QUFVD/
│
├── FrameDatabaseTraining/
│
├── FrameDatabaseValidation/
│
└── FrameDatabaseTesting/
```

The dataset paths must match the paths configured in the relevant scripts.

## 5. Train the VSCI Model

Before generating explanations, train the camera identification model using the training component of the VSCI project.

The trained model should classify frames into the required camera-model classes.

After training, select the desired trained checkpoint.

For example:

```text
results/
└── models/
    └── mobile_10camera/
        └── fm-e00001.h5
```

The checkpoint shown above is an example. Use the actual checkpoint produced by your training workflow.

## 6. Configure the Explainability Pipeline

Navigate to:

```bash
cd xDFAI_for_VSCI
```

Check the configuration and model-loading scripts:

