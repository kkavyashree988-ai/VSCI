from collections import defaultdict
from matplotlib import pyplot as plt
import numpy as np
import os

class TopKSHAPAnalyzer:
    def __init__(self, k):
        self.k = k

    def extract_topk_mask(self, shap_values):
        flat_shap = shap_values.flatten()
        num_pixels = flat_shap.shape

        topk_pos_indices = np.argpartition(-flat_shap, self.k)[:self.k]
        topk_neg_indices = np.argpartition(flat_shap, self.k)[:self.k]

        mask_flat = np.zeros_like(flat_shap)

        mask_flat[topk_pos_indices] = 1.0
        mask_flat[topk_neg_indices] = 0.5

        mask = mask_flat.reshape(shap_values.shape)
        return mask
    
    def process_explanation_dict(self, explanation_dict):
        local_masks = defaultdict(lambda: defaultdict(list))
        video_level_mean_masks = defaultdict(dict)
        video_level_median_masks = defaultdict(dict)

        device_level_mean_masks = {}
        device_level_median_masks = {}

        for device_id, videos  in explanation_dict['local'].items():
            for video_id, frames in videos.items():
                for frame_tuple in frames:
                    shap = frame_tuple[0]
                    mask = self.extract_topk_mask(shap)
                    local_masks[device_id][video_id].append(mask)
        
        for device_id, video_dict in explanation_dict['video_mean'].items():
            for video_id, (shap, *_) in video_dict.items():
                mask = self.extract_topk_mask(shap)
                video_level_mean_masks[device_id][video_id] = mask
        
        for device_id, video_dict in explanation_dict['video_median'].items():
            for video_id, (shap, *_) in video_dict.items():
                mask = self.extract_topk_mask(shap)
                video_level_median_masks[device_id][video_id] = mask
        
        for device_id, (shap, *_) in explanation_dict['device_mean'].items():
            mask = self.extract_topk_mask(shap)
            device_level_mean_masks[device_id] = mask

        for device_id, (shap, *_) in explanation_dict['device_median'].items():
            mask = self.extract_topk_mask(shap)
            device_level_median_masks[device_id] = mask


        return {
            'local': local_masks,
            'video_mean': video_level_mean_masks,
            'video_median': video_level_median_masks,
            'device_mean': device_level_mean_masks,
            'device_median': device_level_median_masks
        }
    
    def process_correct_only_explanations_dict(self, explanation_dict):
        video_level_mean_masks = defaultdict(dict)
        video_level_median_masks = defaultdict(dict)

        device_level_mean_masks = {}
        device_level_median_masks = {}

        for device_id, video_dict in explanation_dict['video_mean'].items():
            for video_id, (shap, *_) in video_dict.items():
                mask = self.extract_topk_mask(shap)
                video_level_mean_masks[device_id][video_id] = mask
        
        for device_id, video_dict in explanation_dict['video_median'].items():
            for video_id, (shap, *_) in video_dict.items():
                mask = self.extract_topk_mask(shap)
                video_level_median_masks[device_id][video_id] = mask
        
        for device_id, (shap, *_) in explanation_dict['device_mean'].items():
            mask = self.extract_topk_mask(shap)
            device_level_mean_masks[device_id] = mask

        for device_id, (shap, *_) in explanation_dict['device_median'].items():
            mask = self.extract_topk_mask(shap)
            device_level_median_masks[device_id] = mask

        return {
            'video_mean': video_level_mean_masks,
            'video_median': video_level_median_masks,
            'device_mean': device_level_mean_masks,
            'device_median': device_level_median_masks
        }
    
    def plot_device_reference_masks(self, reference_masks, device, text=""):
        # levels = ['device_mean', 'device_median']

        mean_device_mask = reference_masks["device_mean"][device]
        median_device_mask = reference_masks["device_median"][device]

        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), sharey=False)

        im0 = axes[0].imshow(mean_device_mask, cmap='viridis')
        axes[0].set_title("Device Mean Mask", fontsize=8)
        axes[0].axis('off')
        # fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        # Plot median mask
        im1 = axes[1].imshow(median_device_mask, cmap='viridis')
        axes[1].set_title("Device Median Mask", fontsize=8)
        axes[1].axis('off')
        # fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # Overall figure title
        # fig.suptitle(f"Reference Masks for {device}", fontsize=11)
        fig.suptitle(f"Reference Masks - {text}", fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for suptitle
        plt.show()

    def plot_correct_video_masks(self, masks_for_correct_videos, device):
        correct_videos_mask_mean = masks_for_correct_videos["video_mean"][device]
        correct_videos_mask_median = masks_for_correct_videos["video_median"][device]

        total_masks = len(correct_videos_mask_mean) + len(correct_videos_mask_median)

        num_videos = total_masks
        fig, axes = plt.subplots(1, num_videos, figsize=(4 * num_videos, 4))

        if total_masks == 1:
            axes = [axes]

        idx = 0
        for i, (video_id, mask) in enumerate(correct_videos_mask_mean.items()):
            im = axes[idx].imshow(mask, cmap='viridis')
            axes[idx].set_title(f'Mean Mask {i+1}', fontsize=8)
            axes[idx].axis('off')
            # fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
            idx +=1
        for i, (video_id, mask) in enumerate(correct_videos_mask_median.items()):
            im = axes[idx].imshow(mask, cmap='viridis')
            axes[idx].set_title(f"Median Mask {i+1}", fontsize=8)
            axes[idx].axis('off')
            # fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
            idx += 1

        # fig.suptitle(f"Correct Video-Level Masks for {device}", fontsize=11)
        fig.suptitle(f"Correct Video-Level Masks for {device}", fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

    def plot_incorrect_video_masks(self, masks_for_incorrect_videos, device):
        incorrect_videos_mask_mean = masks_for_incorrect_videos["video_mean"][device]
        incorrect_videos_mask_median = masks_for_incorrect_videos["video_median"][device]

        total_masks = len(incorrect_videos_mask_mean) + len(incorrect_videos_mask_median)

        num_videos = total_masks
        fig, axes = plt.subplots(1, num_videos, figsize=(4 * num_videos, 4))

        if total_masks == 1:
            axes = [axes]

        idx = 0
        for i, (video_id, mask) in enumerate(incorrect_videos_mask_mean.items()):
            im = axes[idx].imshow(mask, cmap='viridis')
            axes[idx].set_title(f'Mean Mask {i+1}', fontsize=8)
            axes[idx].axis('off')
            # fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
            idx +=1
        for i, (video_id, mask) in enumerate(incorrect_videos_mask_median.items()):
            im = axes[idx].imshow(mask, cmap='viridis')
            axes[idx].set_title(f"Median Mask {i+1}", fontsize=8)
            axes[idx].axis('off')
            # fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
            idx += 1

        fig.suptitle(f"Incorrect Video-Level Masks for {device}", fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
        
    def save_all_masks(self, masks_dict, base_dir):
        os.makedirs(base_dir, exist_ok=True)

        for device, videos in masks_dict['local'].items():
            for video_id, masks in videos.items():
                folder = os.path.join(base_dir, 'local', device, video_id)
                os.makedirs(folder, exist_ok=True) 
                for idx, mask in enumerate(masks):
                    np.save(os.path.join(folder, f"frame_{idx}.npy"), mask)

        for device, videos in masks_dict['video_mean'].items():
            for video_id, mask in videos.items():
                folder = os.path.join(base_dir, 'video_mean', device)
                os.makedirs(folder, exist_ok=True)
                np.save(os.path.join(folder, f"{video_id}.npy"), mask)

        # Save video-level median masks
        for device, videos in masks_dict['video_median'].items():
            for video_id, mask in videos.items():
                folder = os.path.join(base_dir, 'video_median', device)
                os.makedirs(folder, exist_ok=True)
                np.save(os.path.join(folder, f"{video_id}.npy"), mask)       

        for device, mask in masks_dict['device_mean'].items():
            folder = os.path.join(base_dir, 'device_mean')
            os.makedirs(folder, exist_ok=True)
            np.save(os.path.join(folder, f"{device}.npy"), mask)

        # Save device-level median masks
        for device, mask in masks_dict['device_median'].items():
            folder = os.path.join(base_dir, 'device_median')
            os.makedirs(folder, exist_ok=True)
            np.save(os.path.join(folder, f"{device}.npy"), mask)

    def save_correct_only_masks(self, masks_dict, base_dir):
        os.makedirs(base_dir, exist_ok=True)

        for device, videos in masks_dict['video_mean'].items():
            for video_id, mask in videos.items():
                folder = os.path.join(base_dir, 'video_mean', device)
                os.makedirs(folder, exist_ok=True)
                np.save(os.path.join(folder, f"{video_id}.npy"), mask)

        # Save video-level median masks
        for device, videos in masks_dict['video_median'].items():
            for video_id, mask in videos.items():
                folder = os.path.join(base_dir, 'video_median', device)
                os.makedirs(folder, exist_ok=True)
                np.save(os.path.join(folder, f"{video_id}.npy"), mask)

        for device, mask in masks_dict['device_mean'].items():
            folder = os.path.join(base_dir, 'device_mean')
            os.makedirs(folder, exist_ok=True)
            np.save(os.path.join(folder, f"{device}.npy"), mask)

        # Save device-level median masks
        for device, mask in masks_dict['device_median'].items():
            folder = os.path.join(base_dir, 'device_median')
            os.makedirs(folder, exist_ok=True)
            np.save(os.path.join(folder, f"{device}.npy"), mask)

    def load_all_masks(self, base_dir):
        masks_dict = {
            'local': defaultdict(lambda: defaultdict(list)),
            'video_mean': defaultdict(dict),
            'video_median': defaultdict(dict),
            'device_mean': {},
            'device_median': {}
        }

        local_dir = os.path.join(base_dir, 'local')
        if os.path.exists(local_dir):
            for device in os.listdir(local_dir):
                device_path = os.path.join(local_dir, device)
                for video_id in os.listdir(device_path):
                    video_path = os.path.join(device_path, video_id)
                    for file in sorted(os.listdir(video_path)):  # frame_0.npy, frame_1.npy, etc.
                        if file.endswith(".npy"):
                            mask = np.load(os.path.join(video_path, file))
                            masks_dict['local'][device][video_id].append(mask)

        def load_nested_masks(subdir, target_dict, nested=True):
            full_path = os.path.join(base_dir, subdir)
            if os.path.exists(full_path):
                for device in os.listdir(full_path):
                    device_path = os.path.join(full_path, device)
                    if os.path.isfile(device_path):  # for device_mean/median
                        mask = np.load(device_path)
                        target_dict[os.path.splitext(device)[0]] = mask
                    elif nested:
                        for file in os.listdir(device_path):
                            if file.endswith(".npy"):
                                mask = np.load(os.path.join(device_path, file))
                                video_id = os.path.splitext(file)[0]
                                target_dict[device][video_id] = mask
        load_nested_masks('video_mean', masks_dict['video_mean'], nested=True)
        load_nested_masks('video_median', masks_dict['video_median'], nested=True)

        # Load device mean/median
        load_nested_masks('device_mean', masks_dict['device_mean'], nested=False)
        load_nested_masks('device_median', masks_dict['device_median'], nested=False)

        return masks_dict
    
    def load_correct_only_masks(self, base_dir):
    
        masks_dict = {
            'video_mean': defaultdict(dict),
            'video_median': defaultdict(dict),
            'device_mean': {},
            'device_median': {}
        }

        # Load video_mean
        video_mean_path = os.path.join(base_dir, 'video_mean')
        if os.path.exists(video_mean_path):
            for device in os.listdir(video_mean_path):
                device_path = os.path.join(video_mean_path, device)
                for file in os.listdir(device_path):
                    if file.endswith(".npy"):
                        video_id = os.path.splitext(file)[0]
                        mask = np.load(os.path.join(device_path, file))
                        masks_dict['video_mean'][device][video_id] = mask

        # Load video_median
        video_median_path = os.path.join(base_dir, 'video_median')
        if os.path.exists(video_median_path):
            for device in os.listdir(video_median_path):
                device_path = os.path.join(video_median_path, device)
                for file in os.listdir(device_path):
                    if file.endswith(".npy"):
                        video_id = os.path.splitext(file)[0]
                        mask = np.load(os.path.join(device_path, file))
                        masks_dict['video_median'][device][video_id] = mask

        # Load device_mean
        device_mean_path = os.path.join(base_dir, 'device_mean')
        if os.path.exists(device_mean_path):
            for file in os.listdir(device_mean_path):
                if file.endswith(".npy"):
                    device_id = os.path.splitext(file)[0]
                    mask = np.load(os.path.join(device_mean_path, file))
                    masks_dict['device_mean'][device_id] = mask

        # Load device_median
        device_median_path = os.path.join(base_dir, 'device_median')
        if os.path.exists(device_median_path):
            for file in os.listdir(device_median_path):
                if file.endswith(".npy"):
                    device_id = os.path.splitext(file)[0]
                    mask = np.load(os.path.join(device_median_path, file))
                    masks_dict['device_median'][device_id] = mask

        return masks_dict
