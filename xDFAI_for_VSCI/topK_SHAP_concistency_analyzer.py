from collections import defaultdict
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


class SHAPTopKConsistencyAnalyzer:
    def __init__(self,k, batch_size):
        self.k = k
        self.batch_size = batch_size

    def _extract_topk_info(self, shap_tensor):
        flat = shap_tensor.reshape(-1)
        indices_sorted = np.argsort(flat)
        topk_neg_indices = indices_sorted[:self.k]
        topk_pos_indices = indices_sorted[-self.k:]

        topk_neg_values = flat[topk_neg_indices]
        topk_pos_values = flat[topk_pos_indices]
        
        neg_coords = np.stack(np.unravel_index(topk_neg_indices, shap_tensor.shape), axis=1)
        pos_coords = np.stack(np.unravel_index(topk_pos_indices, shap_tensor.shape), axis=1)

        return {
            "neg": {"values": topk_neg_values, "coords": neg_coords},
            "pos": {"values": topk_pos_values, "coords": pos_coords}
        }

    def _value_consistency(self, values_frame, values_ref):
        return np.mean(np.abs(values_frame - values_ref))
    
    def _spatial_iou(self, coords_frame, coords_ref):
        set_frame = set(map(tuple, coords_frame))
        set_ref = set(map(tuple, coords_ref))
        intersection = set_frame & set_ref
        union = set_frame | set_ref
        return len(intersection) / len(union) if union else 0.0

    def _spatial_distance(self, coords_frame, coords_ref):
        if len(coords_frame) == 0 or len(coords_ref) == 0:
            return float('inf')

        coords_frame = np.array(coords_frame)
        coords_ref = np.array(coords_ref)

        min_distances = []
        for start in range(0, len(coords_frame), self.batch_size):
            end = min(start + self.batch_size, len(coords_frame))
            batch = coords_frame[start:end]
            distances = cdist(batch, coords_ref, metric='euclidean')
            min_dists_batch = np.min(distances, axis=1)
            min_distances.extend(min_dists_batch)

        return np.mean(min_distances)

    def analyze_mean_aggregation(self, shap_dict):
        results = {}
        for device_id in shap_dict['local']:
            results[device_id] = {}
            print("STARTED LOCAL ANALYSIS")
            print(f'DEVICE: {device_id}')
            for video_id in shap_dict['local'][device_id]:
                print(f'VIDEO: {video_id}')
                frame_entries = shap_dict['local'][device_id][video_id]
                ref_mean_video = shap_dict['video_mean'][device_id][video_id][0]
                ref_mean_device = shap_dict['device_mean'][device_id][0]

                topk_ref_video = self._extract_topk_info(ref_mean_video)
                topk_ref_device = self._extract_topk_info(ref_mean_device)

                results[device_id][video_id] = []
                for frame_idx, (frame_shap, _, _, _, _) in enumerate(frame_entries):
                    topk_frame = self._extract_topk_info(frame_shap)

                    result = {"frame": frame_idx}

                    for sign in ["pos", "neg"]:
                        # Value consistency
                        result[f"value_consistency_video_{sign}"] = self._value_consistency(
                            topk_frame[sign]["values"], topk_ref_video[sign]["values"]
                        )
                        result[f"value_consistency_device_{sign}"] = self._value_consistency(
                            topk_frame[sign]["values"], topk_ref_device[sign]["values"]
                        )

                        # IoU
                        result[f"iou_video_{sign}"] = self._spatial_iou(
                            topk_frame[sign]["coords"], topk_ref_video[sign]["coords"]
                        )
                        result[f"iou_device_{sign}"] = self._spatial_iou(
                            topk_frame[sign]["coords"], topk_ref_device[sign]["coords"]
                        )

                        # Distance
                        result[f"distance_video_{sign}"] = self._spatial_distance(
                            topk_frame[sign]["coords"], topk_ref_video[sign]["coords"]
                        )
                        result[f"distance_device_{sign}"] = self._spatial_distance(
                            topk_frame[sign]["coords"], topk_ref_device[sign]["coords"]
                        )
                    print(result)
                    results[device_id][video_id].append(result)

        return results

    def analyze_median_aggregation(self, shap_dict):
        results = {}
        for device_id in shap_dict['local']:
            results[device_id] = {}
            for video_id in shap_dict['local'][device_id]:
                frame_entries = shap_dict['local'][device_id][video_id]
                ref_mean_video = shap_dict['video_median'][device_id][video_id][0]
                ref_mean_device = shap_dict['device_median'][device_id][0]

                topk_ref_video = self._extract_topk_info(ref_mean_video)
                topk_ref_device = self._extract_topk_info(ref_mean_device)

                results[device_id][video_id] = []
                for frame_idx, (frame_shap, _, _, _, _) in enumerate(frame_entries):
                    topk_frame = self._extract_topk_info(frame_shap)

                    result = {"frame": frame_idx}

                    for sign in ["pos", "neg"]:
                        # Value consistency
                        result[f"value_consistency_video_{sign}"] = self._value_consistency(
                            topk_frame[sign]["values"], topk_ref_video[sign]["values"]
                        )
                        result[f"value_consistency_device_{sign}"] = self._value_consistency(
                            topk_frame[sign]["values"], topk_ref_device[sign]["values"]
                        )

                        # IoU
                        result[f"iou_video_{sign}"] = self._spatial_iou(
                            topk_frame[sign]["coords"], topk_ref_video[sign]["coords"]
                        )
                        result[f"iou_device_{sign}"] = self._spatial_iou(
                            topk_frame[sign]["coords"], topk_ref_device[sign]["coords"]
                        )

                        # Distance
                        result[f"distance_video_{sign}"] = self._spatial_distance(
                            topk_frame[sign]["coords"], topk_ref_video[sign]["coords"]
                        )
                        result[f"distance_device_{sign}"] = self._spatial_distance(
                            topk_frame[sign]["coords"], topk_ref_device[sign]["coords"]
                        )

                    results[device_id][video_id].append(result)

        return results
    
    def save_analysis_to_excel(self, results_dict, output_path):
        with pd.ExcelWriter(output_path) as writer:
            for device_id, video_dict in results_dict.items():
                rows = []
                for video_id, frames in video_dict.items():
                    for entry in frames:
                        row = {
                            "video_name": video_id,
                            "frame_id": entry["frame"],
                            "value_consistency_video_pos": entry["value_consistency_video_pos"],
                            "value_consistency_device_pos": entry["value_consistency_device_pos"],
                            "iou_video_pos": entry["iou_video_pos"],
                            "iou_device_pos": entry["iou_device_pos"],
                            "distance_video_pos": entry["distance_video_pos"],
                            "distance_device_pos": entry["distance_device_pos"],
                            "value_consistency_video_neg": entry["value_consistency_video_neg"],
                            "value_consistency_device_neg": entry["value_consistency_device_neg"],
                            "iou_video_neg": entry["iou_video_neg"],
                            "iou_device_neg": entry["iou_device_neg"],
                            "distance_video_neg": entry["distance_video_neg"],
                            "distance_device_neg": entry["distance_device_neg"]
                        }
                        rows.append(row)
                df = pd.DataFrame(rows)
                df.to_excel(writer, sheet_name=device_id[:31], index=False) 


    def load_analysis_from_excel(self, file_path):
        xls = pd.ExcelFile(file_path)
        results = {}

        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            device_id = sheet_name  # assume sheet_name is the original device_id or a truncated version
            results[device_id] = defaultdict(list)

            for _, row in df.iterrows():
                video_id = row['video_name']
                frame_result = {
                    "frame": int(row['frame_id']),
                    "value_consistency_video_pos": row['value_consistency_video_pos'],
                    "value_consistency_device_pos": row['value_consistency_device_pos'],
                    "iou_video_pos": row['iou_video_pos'],
                    "iou_device_pos": row['iou_device_pos'],
                    "distance_video_pos": row['distance_video_pos'],
                    "distance_device_pos": row['distance_device_pos'],
                    "value_consistency_video_neg": row['value_consistency_video_neg'],
                    "value_consistency_device_neg": row['value_consistency_device_neg'],
                    "iou_video_neg": row['iou_video_neg'],
                    "iou_device_neg": row['iou_device_neg'],
                    "distance_video_neg": row['distance_video_neg'],
                    "distance_device_neg": row['distance_device_neg'],
                }
                results[device_id][video_id].append(frame_result)

        return results