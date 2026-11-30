import numpy as np
from collections import defaultdict

class SHAPExplanationsExtraction:
    def __init__(self, explanations_dict):
        self.explanations_dict = explanations_dict

    def extract_local_shap(self, explanation, label):
        # extract_original_shap.py stores only the true-class slice by default (H, W, 3); older/full files are (H, W, 3, N)
        values = explanation.values
        return (values if values.ndim == 3 else values[..., label]), explanation.base_values
    
    def extract_local_shap_with_original_frame_data(self, explanation, label):
        values = explanation.values
        return (values if values.ndim == 3 else values[..., label]), explanation.base_values, explanation.data
    
    def aggregate_mean(self, shap_list):
        stacked = np.stack(shap_list)
        return np.mean(stacked, axis=0)

    def aggregate_median(self, shap_list):
        stacked = np.stack(shap_list)
        return np.median(stacked, axis=0)

    def aggregate_mean_base_values(self, base_values):
        stacked = np.stack(base_values)
        return np.mean(stacked, axis=0)

    def aggregate_median_base_values(self, base_values):
        stacked = np.stack(base_values)
        return np.median(stacked, axis=0)
    
    def aggregate_mean_model_outputs(self, model_outputs):
        stacked = np.stack(model_outputs)
        return np.mean(stacked, axis=0)

    def aggregate_median_model_outputs(self, model_outputs):
        stacked = np.stack(model_outputs)
        return np.median(stacked, axis=0)

    def process(self):
        local_explanations = defaultdict(lambda: defaultdict(list))

        video_level_mean = defaultdict(dict)
        video_level_median = defaultdict(dict)

        device_level_mean = defaultdict(dict)
        device_level_median = defaultdict(dict)

        for device_id, videos in self. explanations_dict.items():
            all_device_shaps = []
            all_device_model_outputs = []
            all_device_base_values = []
            true_label = None
            for video_id, frames in videos.items():
                video_shaps = []
                video_model_outputs = []
                video_base_values = []
                for explanation, true_label, pred_label, model_outcome in frames:
                    local_shap, base_value = self.extract_local_shap(explanation=explanation,label=true_label)
                    local_explanations[device_id][video_id].append((local_shap, true_label, pred_label, base_value, model_outcome))
                    video_shaps.append(local_shap)
                    video_model_outputs.append(model_outcome)
                    video_base_values.append(base_value)
                    all_device_shaps.append(local_shap)
                    all_device_model_outputs.append(model_outcome)
                    all_device_base_values.append(base_value)
                    true_label = true_label
                if len(video_shaps)!= 0:
                    video_level_mean[device_id][video_id] = (self.aggregate_mean(shap_list=video_shaps), true_label, self.aggregate_mean_base_values(video_base_values), self.aggregate_mean_model_outputs(video_model_outputs))
                    video_level_median[device_id][video_id] = (self.aggregate_median(shap_list=video_shaps), true_label, self.aggregate_median_base_values(video_base_values), self.aggregate_median_model_outputs(video_model_outputs))
            if len(all_device_shaps)!= 0:
                device_level_mean[device_id] = (self.aggregate_mean(shap_list=all_device_shaps), true_label, self.aggregate_mean_base_values(all_device_base_values), self.aggregate_mean_model_outputs(all_device_model_outputs))
                device_level_median[device_id] = (self.aggregate_median(shap_list=all_device_shaps), true_label, self.aggregate_median_base_values(all_device_base_values), self.aggregate_median_model_outputs(all_device_model_outputs))
        return {
            "local": local_explanations,
            "video_mean": video_level_mean,
            "video_median": video_level_median,
            "device_mean": device_level_mean,
            "device_median": device_level_median
        }
    
    def process_correct_SHAPs_only(self):
        # local_explanations = defaultdict(lambda: defaultdict(list))

        video_level_mean = defaultdict(dict)
        video_level_median = defaultdict(dict)

        device_level_mean = defaultdict(dict)
        device_level_median = defaultdict(dict)

        for device_id, videos in self. explanations_dict.items():
            all_device_shaps = []
            all_device_model_outputs = []
            all_device_base_values = []
            true_label = None
            for video_id, frames in videos.items():
                video_shaps = []
                video_model_outputs = []
                video_base_values = []

                for explanation, true_label, pred_label, model_outcome in frames:
                    if true_label != pred_label:
                        continue
                    local_shap, base_value = self.extract_local_shap(explanation=explanation,label=true_label)
                    # local_explanations[device_id][video_id].append((local_shap, true_label, pred_label, base_value, model_outcome))
                    video_shaps.append(local_shap)
                    video_model_outputs.append(model_outcome)
                    video_base_values.append(base_value)
                    all_device_shaps.append(local_shap)
                    all_device_model_outputs.append(model_outcome)
                    all_device_base_values.append(base_value)
                    true_label = true_label
                if len(video_shaps) != 0:
                    video_level_mean[device_id][video_id] = (self.aggregate_mean(shap_list=video_shaps), true_label, self.aggregate_mean_base_values(video_base_values), self.aggregate_mean_model_outputs(video_model_outputs))
                    video_level_median[device_id][video_id] = (self.aggregate_median(shap_list=video_shaps), true_label, self.aggregate_median_base_values(video_base_values), self.aggregate_median_model_outputs(video_model_outputs))
            if len(all_device_shaps) != 0:
                device_level_mean[device_id] = (self.aggregate_mean(shap_list=all_device_shaps), true_label, self.aggregate_mean_base_values(all_device_base_values), self.aggregate_mean_model_outputs(all_device_model_outputs))
                device_level_median[device_id] = (self.aggregate_median(shap_list=all_device_shaps), true_label, self.aggregate_median_base_values(all_device_base_values), self.aggregate_median_model_outputs(all_device_model_outputs))
        return {
            "video_mean": video_level_mean,
            "video_median": video_level_median,
            "device_mean": device_level_mean,
            "device_median": device_level_median
        }
    
    def process_extracting_original_frame_data(self):
        local_explanations = defaultdict(lambda: defaultdict(list))

        video_level_mean = defaultdict(dict)
        video_level_median = defaultdict(dict)

        device_level_mean = defaultdict(dict)
        device_level_median = defaultdict(dict)

        for device_id, videos in self. explanations_dict.items():
            all_device_shaps = []
            all_device_model_outputs = []
            all_device_base_values = []
            true_label = None
            for video_id, frames in videos.items():
                video_shaps = []
                video_model_outputs = []
                video_base_values = []
                for explanation, true_label, pred_label, model_outcome in frames:
                    local_shap, base_value, original_frame_data = self.extract_local_shap_with_original_frame_data(explanation=explanation,label=true_label)
                    local_explanations[device_id][video_id].append((local_shap, original_frame_data, true_label, pred_label, base_value, model_outcome, original_frame_data))
                    video_shaps.append(local_shap)
                    video_model_outputs.append(model_outcome)
                    video_base_values.append(base_value)
                    all_device_shaps.append(local_shap)
                    all_device_model_outputs.append(model_outcome)
                    all_device_base_values.append(base_value)
                    true_label = true_label
                if len(video_shaps)!= 0:
                    video_level_mean[device_id][video_id] = (self.aggregate_mean(shap_list=video_shaps), true_label, self.aggregate_mean_base_values(video_base_values), self.aggregate_mean_model_outputs(video_model_outputs))
                    video_level_median[device_id][video_id] = (self.aggregate_median(shap_list=video_shaps), true_label, self.aggregate_median_base_values(video_base_values), self.aggregate_median_model_outputs(video_model_outputs))
            if len(all_device_shaps)!= 0:
                device_level_mean[device_id] = (self.aggregate_mean(shap_list=all_device_shaps), true_label, self.aggregate_mean_base_values(all_device_base_values), self.aggregate_mean_model_outputs(all_device_model_outputs))
                device_level_median[device_id] = (self.aggregate_median(shap_list=all_device_shaps), true_label, self.aggregate_median_base_values(all_device_base_values), self.aggregate_median_model_outputs(all_device_model_outputs))
        return {
            "local": local_explanations,
            "video_mean": video_level_mean,
            "video_median": video_level_median,
            "device_mean": device_level_mean,
            "device_median": device_level_median
        }