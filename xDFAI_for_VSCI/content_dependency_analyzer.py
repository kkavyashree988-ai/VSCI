from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import entropy
from collections import defaultdict, Counter
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler


class ContentDependecyAnalyzer:
    def __init__(self, k):
        self.k = k

    def _get_topk_positions(self, shap_array):
        flat = shap_array.flatten()
        topk_pos_indices = np.argpartition(-flat, self.k)[:self.k]
        topk_neg_indices = np.argpartition(flat, self.k)[:self.k]

        pos_coords = [np.unravel_index(idx, shap_array.shape) for idx in topk_pos_indices]
        neg_coords = [np.unravel_index(idx, shap_array.shape) for idx in topk_neg_indices]
        return pos_coords, neg_coords
    
    def _compute_variance_at_positions(self, content_frames, positions):
        variances = []
        for pos in positions:
            values = [frame[pos] for frame in content_frames]
            variances.append(np.var(values))
        return np.mean(variances)
    
    def _compute_entropy_of_positions(self, positions, shape):
        counter = Counter(positions)
        total = sum(counter.values())
        probs = np.array([count / total for count in counter.values()])
        return entropy(probs)

    def _compute_content_similarity(self, content_frames, positions):
        similarities = []
        for pos in positions:
            values = [frame[pos] for frame in content_frames]
            similarities.append(np.std(values))
        return np.mean(similarities)
    
    def analyze(self, explanation_dict):
        video_results = defaultdict(lambda: defaultdict(dict))
        device_results = defaultdict(dict)

        for device_id, videos in explanation_dict['local'].items():
            device_pos_coords, device_neg_coords = [], []
            # device_shap_frames_pos, device_shap_frames_neg = [], []
            device_content_frames_pos, device_content_frames_neg = [], []

            for video_id, frame_list in videos.items():
                shap_frames = [frame[0] for frame in frame_list]  # (shap, frame, label, pred)
                content_frames = [frame[1] for frame in frame_list]

                all_pos_coords, all_neg_coords = [], []
                for shap in shap_frames:
                    pos, neg = self._get_topk_positions(shap)
                    all_pos_coords.extend(pos)
                    all_neg_coords.extend(neg)
                    device_pos_coords.extend(pos)
                    device_neg_coords.extend(neg)

                # device_shap_frames_pos.extend(shap_frames)
                # device_shap_frames_neg.extend(shap_frames)
                device_content_frames_pos.extend(content_frames)
                device_content_frames_neg.extend(content_frames)

                # Video-level metrics
                pos_variance = self._compute_variance_at_positions(content_frames, all_pos_coords)
                neg_variance = self._compute_variance_at_positions(content_frames, all_neg_coords)

                pos_entropy = self._compute_entropy_of_positions(all_pos_coords, content_frames[0].shape)
                neg_entropy = self._compute_entropy_of_positions(all_neg_coords, content_frames[0].shape)

                pos_similarity = self._compute_content_similarity(content_frames, all_pos_coords)
                neg_similarity = self._compute_content_similarity(content_frames, all_neg_coords)

                video_results[device_id][video_id] = {
                    'pos': {
                        'variance': pos_variance,
                        'entropy': pos_entropy,
                        'content_similarity': pos_similarity
                    },
                    'neg': {
                        'variance': neg_variance,
                        'entropy': neg_entropy,
                        'content_similarity': neg_similarity
                    }
                }

            # Device-level metrics
            device_pos_variance = self._compute_variance_at_positions(device_content_frames_pos, device_pos_coords)
            device_neg_variance = self._compute_variance_at_positions(device_content_frames_pos, device_neg_coords)

            device_pos_entropy = self._compute_entropy_of_positions(device_pos_coords, device_content_frames_pos[0].shape)
            device_neg_entropy = self._compute_entropy_of_positions(device_neg_coords, device_content_frames_pos[0].shape)

            device_pos_similarity = self._compute_content_similarity(device_content_frames_pos, device_pos_coords)
            device_neg_similarity = self._compute_content_similarity(device_content_frames_neg, device_neg_coords)

            device_results[device_id] = {
                'pos': {
                    'variance': device_pos_variance,
                    'entropy': device_pos_entropy,
                    'content_similarity': device_pos_similarity
                },
                'neg': {
                    'variance': device_neg_variance,
                    'entropy': device_neg_entropy,
                    'content_similarity': device_neg_similarity
                }
            }

        return {
            'video_level': video_results,
            'device_level': device_results
        }

    def save_content_dependence_results_to_excel(self, results_dict, output_path):
        video_level_data = []
        device_level_data = []

        # Process video_level results
        for device_id, videos in results_dict['video_level'].items():
            for video_id, metrics in videos.items():
                video_level_data.append({
                    'device_id': device_id,
                    'video_id': video_id,
                    'pos_variance': metrics['pos']['variance'],
                    'pos_entropy': metrics['pos']['entropy'],
                    'pos_content_similarity': metrics['pos']['content_similarity'],
                    'neg_variance': metrics['neg']['variance'],
                    'neg_entropy': metrics['neg']['entropy'],
                    'neg_content_similarity': metrics['neg']['content_similarity'],
                })

        # Process device_level results
        for device_id, metrics in results_dict['device_level'].items():
            device_level_data.append({
                'device_id': device_id,
                'pos_variance': metrics['pos']['variance'],
                'pos_entropy': metrics['pos']['entropy'],
                'pos_content_similarity': metrics['pos']['content_similarity'],
                'neg_variance': metrics['neg']['variance'],
                'neg_entropy': metrics['neg']['entropy'],
                'neg_content_similarity': metrics['neg']['content_similarity'],
            })

        # Create dataframes
        video_df = pd.DataFrame(video_level_data)
        device_df = pd.DataFrame(device_level_data)

        # Write to Excel
        with pd.ExcelWriter(output_path) as writer:
            video_df.to_excel(writer, sheet_name='video_level', index=False)
            device_df.to_excel(writer, sheet_name='device_level', index=False)

        print(f"Results saved to {output_path}")

    def load_content_dependence_results_from_excel(self, file_path):
    # Read the video_level and device_level sheets into dataframes
        video_df = pd.read_excel(file_path, sheet_name='video_level')
        device_df = pd.read_excel(file_path, sheet_name='device_level')

        # Initialize the result structure
        results = {
            'video_level': defaultdict(lambda: defaultdict(dict)),
            'device_level': defaultdict(dict)
        }

        # Process video_level data
        for _, row in video_df.iterrows():
            device_id = row['device_id']
            video_id = row['video_id']
            results['video_level'][device_id][video_id] = {
                'pos': {
                    'variance': row['pos_variance'],
                    'entropy': row['pos_entropy'],
                    'content_similarity': row['pos_content_similarity']
                },
                'neg': {
                    'variance': row['neg_variance'],
                    'entropy': row['neg_entropy'],
                    'content_similarity': row['neg_content_similarity']
                }
            }

        # Process device_level data
        for _, row in device_df.iterrows():
            device_id = row['device_id']
            results['device_level'][device_id] = {
                'pos': {
                    'variance': row['pos_variance'],
                    'entropy': row['pos_entropy'],
                    'content_similarity': row['pos_content_similarity']
                },
                'neg': {
                    'variance': row['neg_variance'],
                    'entropy': row['neg_entropy'],
                    'content_similarity': row['neg_content_similarity']
                }
            }

        return results
    

    def plot_entropy_vs_similarity_new(self, results, polarity='pos'):
        video_data = results['video_level']
        device_data = results['device_level']

        # Use device keys in original order
        unique_device_ids = list(device_data.keys())
        device_id_to_label = {device_id: f"D{i+1}" for i, device_id in enumerate(unique_device_ids)}

        # Prepare video-level data
        video_entropy = []
        video_similarity = []
        x_ticks = []
        label_positions = []
        current_idx = 0

        for device_id in unique_device_ids:
            videos = video_data[device_id]
            video_ids = sorted(videos.keys())  # preserve video ID order per device
            start_idx = current_idx

            for video_id in video_ids:
                entry = videos[video_id][polarity]
                video_entropy.append(entry['entropy'])
                video_similarity.append(entry['content_similarity'])
                x_ticks.append(current_idx)
                current_idx += 1

            middle = start_idx + (len(video_ids) - 1) / 2
            label_positions.append(middle)

        # Normalize video-level entropy
        video_entropy = MinMaxScaler().fit_transform([[v] for v in video_entropy])
        video_entropy = [v[0] for v in video_entropy]

        # Prepare device-level data
        device_labels = [device_id_to_label[d] for d in unique_device_ids]
        device_entropy = [device_data[d][polarity]['entropy'] for d in unique_device_ids]
        device_similarity = [device_data[d][polarity]['content_similarity'] for d in unique_device_ids]

        # Normalize device-level entropy
        device_entropy = MinMaxScaler().fit_transform([[v] for v in device_entropy])
        device_entropy = [v[0] for v in device_entropy]

        # Plotting
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4, 4), sharey=True)

        # Video-level plot
        ax1.plot(x_ticks, video_entropy, label='Entropy (Normalized)', color='orange', marker='o')
        ax1.plot(x_ticks, video_similarity, label='Content Similarity', color='blue', marker='x')
        ax1.set_title('M2\nVideo-Level Entropy vs Content Similarity', fontsize=8)
        ax1.set_ylabel('Value', fontsize=6.5)
        ax1.set_xticks(label_positions)
        ax1.set_xticklabels([device_id_to_label[d] for d in unique_device_ids], rotation=0, fontsize=6)
        ax1.grid(True)
        ax1.tick_params(axis='y', labelsize=6)
        ax1.legend(fontsize=6)

        


        # Device-level plot
        ax2.plot(device_labels, device_entropy, label='Entropy (Normalized)', color='orange', marker='o')
        ax2.plot(device_labels, device_similarity, label='Content Similarity', color='blue', marker='x')
        ax2.set_title('Device-Level Entropy vs Content Similarity', fontsize=8)
        ax2.set_ylabel('Value', fontsize=6.5)
        ax2.set_xticks(range(len(device_labels)))
        ax2.set_xticklabels(device_labels, rotation=0, fontsize=6)
        ax2.tick_params(axis='y', labelsize=6)
        ax2.grid(True)
        # ax2.legend(fontsize=6)

        plt.tight_layout()
        plt.show()