import os, json, re
from matplotlib import pyplot as plt
from types import SimpleNamespace
import numpy as np
from collections import Counter, defaultdict
import pandas as pd

DEVICE_NAMES = [
    "iPhone-xsMax",
    "Iphone-8Plus",
    "Xioami-RedmiNote9Pro",
    "Xiaomi-redmiNote8",
    "Samsung-Note9",
    "Samsung-A50",
    "Nokia-7dot1",
    "Nokia-5dot4",
    "Huawei-Y9",
    "Huawei-Y7Prime2019"
]

def extract_videos_by_categories_devices_for_one_model(modelType):
    file_path = "videos_to_consider.xlsx"
    df = pd.read_excel(file_path)


    result = defaultdict()
    videos_to_consider = []

    for device in DEVICE_NAMES:
        device_selected_rows = df.loc[df["video_name"].str.contains(device)]
        correct_videos = []
        incorrect_videos = []
        

        for idx, row in device_selected_rows.iterrows():
            if modelType == "res":
                videos_to_consider.append(row["video_name"])
                if row["RT"] == row["RP"]:
                    correct_videos.append(row["video_name"])
                else:
                    incorrect_videos.append(row["video_name"])
            elif modelType == "mobile":
                videos_to_consider.append(row["video_name"])
                if row["MT"] == row["MP"]:
                    correct_videos.append(row["video_name"])
                else:
                    incorrect_videos.append(row["video_name"])
        
        collect_vids = {
            "correct_videos": correct_videos,
            "incorrect_videos": incorrect_videos
        }
        result[device] = collect_vids
    return result, videos_to_consider
        

def get_video_name(string):
    pattern = r'([A-Za-z0-9\-\.]+\(\d+\))'
    
    match = re.search(pattern, string)
    if match:
        return match.group(1)
    

def load_shap_results(save_dir, model_preds, videos_to_consider):
    shap_data = []
    all_videos = []


    for file in os.listdir(save_dir):
        if file.endswith("_shap_main_info.json"):
            parts = file.replace(".json", "").split("_")
            count, i = parts[1], parts[2]
            index = f"{count}_{i}"
            json_path_general = os.path.join(save_dir, file)
            npy_path_image = os.path.join(save_dir, f"image_{index}_input.npy")
            npy_path_shap_values = os.path.join(save_dir, f"image_{index}_shaps.npy")

            json_path_outputs = os.path.join(model_preds,f"image_{index}_pred_outputs.json")

            with open(json_path_general, "r") as f:
                metadata_general = json.load(f)

            video_name = get_video_name(metadata_general["file_name"])
            if video_name not in videos_to_consider:
                continue

            with open(json_path_outputs, "r") as k:
                metadata_outputs = json.load(k)

            explanation = SimpleNamespace(  # same attributes as shap.Explanation; avoids importing shap in the analysis
                values=np.load(npy_path_shap_values),
                data=np.load(npy_path_image),
                base_values=np.array(metadata_general["base_values"]),
                output_names=metadata_general.get("output_names"),
            )
            
            if get_video_name(metadata_general["file_name"]) not in all_videos:
                all_videos.append(get_video_name(metadata_general["file_name"]))
            
            shap_entry = {
                "index": int(index),
                "true_label": metadata_general["true_label"],
                "pred_label": metadata_general["pred_label"],
                "video_name": get_video_name(metadata_general["file_name"]),
                "model_outputs": metadata_outputs["model_outputs"],
                "explainer": explanation
            }

            shap_data.append(shap_entry)
    
    return shap_data, all_videos

def get_files_for_the_same_video(loaded_data, video):
    analyze_data = []
    for data in loaded_data:
        if data["video_name"] == video:
            analyze_data.append(data)
    return analyze_data

def prepare_data_for_video_analyzer(analyze_data):
    result_data = []
    for entry in analyze_data:
        explanation = entry["explainer"]
        true_label = entry['true_label']
        pred_label = entry['pred_label']
        model_outputs = entry['model_outputs']
        result_data.append((explanation, true_label, pred_label, model_outputs))
    return result_data


def prepare_explanations_SHAPVarianceAnalyzer(extracted_explanations, device, video_name=None):
    frame_shap_tensors = []
    global_shap_tensor_mean = []
    global_shap_tensor_median = []
    if video_name != None:
        for explanation in extracted_explanations['local'][device][video_name]:
            print(type(explanation))
            frame_shap_tensors.append(explanation[0])
        
        global_shap_tensor_mean = extracted_explanations['video_mean'][device][video_name][0]
        global_shap_tensor_median = extracted_explanations['video_median'][device][video_name][0]

    else:
        for vid_name in extracted_explanations['local'][device].keys():
            for explanation in extracted_explanations['local'][device][vid_name]:
                frame_shap_tensors.append(explanation[0])
        global_shap_tensor_mean = extracted_explanations['device_mean'][device][0]
        global_shap_tensor_median = extracted_explanations['device_median'][device][0]

    return frame_shap_tensors, global_shap_tensor_mean, global_shap_tensor_median


# ----------------------------------------------------------------------------------------------------------------------
# Generic (any number of classes / any model) replacements for the 10-class helpers above.
# The functions above are kept unchanged for reference to the original study.
# ----------------------------------------------------------------------------------------------------------------------
def load_selected_videos(selected_videos_csv):
    """selected_videos.csv (select_videos.py) -> ({class_name: {'correct_videos': [...], 'incorrect_videos': [...]}}, class order)."""
    df = pd.read_csv(selected_videos_csv)
    result, order = {}, []
    for class_name, g in df.groupby('class_name', sort=False):
        order.append(class_name)
        result[class_name] = {'correct_videos': g.loc[g.video_correct == 1, 'video_id'].tolist(),
                              'incorrect_videos': g.loc[g.video_correct == 0, 'video_id'].tolist()}
    return result, order


def load_shap_results_generic(shap_dir, model_outputs_dir):
    """Load every explanation written by extract_original_shap.py, grouped as {class_name: {video_id: [frames]}}."""
    entries = []
    for file in os.listdir(shap_dir):
        if not file.endswith("_shap_main_info.json"):
            continue
        parts = file.replace(".json", "").split("_")
        count, i = parts[1], parts[2]
        index = f"{count}_{i}"
        with open(os.path.join(shap_dir, file)) as f:
            meta = json.load(f)
        with open(os.path.join(model_outputs_dir, f"image_{index}_pred_outputs.json")) as f:
            outputs = json.load(f)["model_outputs"]
        explanation = SimpleNamespace(
            values=np.load(os.path.join(shap_dir, f"image_{index}_shaps.npy")),
            data=np.load(os.path.join(shap_dir, f"image_{index}_input.npy")),
            base_values=np.array(meta["base_values"]),
            output_names=meta.get("output_names"))
        entries.append((int(count), int(i), meta, explanation, outputs))
    entries.sort(key=lambda e: (e[0], e[1]))
    grouped = {}
    for _, _, meta, explanation, outputs in entries:
        grouped.setdefault(meta["class_name"], {}).setdefault(meta["video_id"], []).append(
            (explanation, meta["true_label"], meta["pred_label"], outputs))
    return grouped
