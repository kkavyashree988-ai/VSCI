# This directory contains the code to run extraction and data analysis of the models for video source camera identification

## Prerequisites:
1. Dataset: Download [QUVFD](https://www.dropbox.com/scl/fo/e1n8g65ramymnla23mbkm/AFPTuMSkZooxv7tFAqsKmOA?rlkey=ygtdptoe0zutih2umnle6ands&e=1&dl=0) dataset which was designed in the [paper](https://ieeexplore.ieee.org/document/9713852). For simplifaction, download folder [IFrameForEvaliation20Class](https://www.dropbox.com/scl/fo/e1n8g65ramymnla23mbkm/ACqbp0Z20nuQ8Y6vmWJoOng/IFrameForEvalution20Class?dl=0&rlkey=ygtdptoe0zutih2umnle6ands&subfolder_nav_tracking=1).

2. Models. Before running SHAP analyzer, you need to train models using source code available at [GitHub](https://github.com/bgswaroop/scd-videos). [Paper reference](https://link.springer.com/article/10.1007/s42979-022-01202-0).

## Running the code:

1. Run ```pip install -r requirements.txt```

2. Run ```extract_original_shap.py``` to extract explanations.
    - Modify ```classifier_path``` variable as needed
    - Modify ```save_dir``` variable as needed

3. Run ```main_analyze_explanations.py``` for the analysis of explanations.
    - Modify ```shap_explanations``` variable as needed
    - Modify ```model_predictions``` variable as needed 
    - Modify ```save_path_home``` variable as needed
    - Modify any other path variables as needed.
    - Change ```model_type``` to perform analysis either for resNet (res) or mobileNet (mobile).
    - ### NOTE: Analysis is time consuming 


---
## NOTE (this package): how to run this project on YOUR model
The original text above describes the authors' 10-class study. In this package the workflow is
`select_videos.py` → `extract_original_shap.py` → `main_analyze_explanations.py`, driven by the scripts in
`../scripts/` and documented in `../README.md`. `videos_to_consider.xlsx` is the authors' selection for their own
models and is not used any more.
