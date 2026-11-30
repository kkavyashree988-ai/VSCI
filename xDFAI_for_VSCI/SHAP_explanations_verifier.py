from matplotlib import pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import matplotlib.lines as mlines

class SHAPExplanationVerifier:
    def __init__(self, alpha):
        self.alpha = alpha
        self.results = {}

    def _additive_error(self, model_output, base_value, shap_values, class_idx):
        model_output_class = model_output[class_idx]
        base_value_class = base_value[class_idx]
        shap_sum = np.sum(shap_values)
        reconstructed_output = base_value_class + shap_sum
        additive_error = abs(model_output_class - reconstructed_output)
        normalized_error = additive_error/ (abs(model_output_class) + self.alpha)
        
        return additive_error, normalized_error
    
    def verify_frame_level_additivity(self, explanations):
        frame_results = []
        for t, (shap, true_label, _, base_value, model_output) in enumerate(explanations):
            ae, nae = self._additive_error(model_output, base_value, shap, true_label)
            frame_results.append((ae,nae))
        return frame_results
    

    def verify_aggregated(self, explanation):
        aggregated_shap, true_label, aggregated_base_value, aggregated_model_output = explanation
        
        ae, nae = self._additive_error(aggregated_model_output, aggregated_base_value, aggregated_shap, true_label)
        return ae, nae
    
    def summarize(self, explanations, device):
        
        print(f"== SHAP Additivity Verification for Class: {device} ==")
        self.results[device] = {
            "frame_level": {},
            "video_mean": {},
            "video_median": {},
            "device_mean": None,
            "device_median": None,
        }
        print("--- Frame-level Verification ---")
        for video_name in explanations['local'][device].keys():
            frame_errors = self.verify_frame_level_additivity(explanations['local'][device][video_name])
            self.results[device]["frame_level"][video_name] = frame_errors
            for t, (ae, nae) in enumerate(frame_errors):
                print(f"Frame {t:02d} | AE: {ae:.6f} | NAE: {nae:.6f}")


        print("--- Aggregated Verification ---")
        print("--- Video-level Verification (MEAN) ---")
        for video_name in explanations['video_mean'][device].keys():
            ae, nae = self.verify_aggregated(explanations['video_mean'][device][video_name])
            self.results[device]["video_mean"][video_name] = (ae, nae)
            print(f" Aggregation | AE: {ae:.6f} | NAE: {nae:.6f}")
        
        print("--- Video-level Verification (MEDIAN) ---")
        for video_name in explanations['video_median'][device].keys():
            ae, nae = self.verify_aggregated(explanations['video_median'][device][video_name])
            self.results[device]["video_median"][video_name] = (ae, nae)
            print(f" Aggregation | AE: {ae:.6f} | NAE: {nae:.6f}")

        print("--- Device-level Verification (MEAN) ---")
        ae, nae = self.verify_aggregated(explanations['device_mean'][device])
        self.results[device]["device_mean"] = (ae, nae)
        print(f" Aggregation | AE: {ae:.6f} | NAE: {nae:.6f}")

        print("--- Device-level Verification (MEDIAN) ---")
        ae, nae = self.verify_aggregated(explanations['device_median'][device])
        self.results[device]["device_median"] = (ae, nae)
        print(f" Aggregation | AE: {ae:.6f} | NAE: {nae:.6f}")

    def plot_ae_histograms_row_new(self):
        
        plot_specs = [
            ("Local\nFrame-Level\nAdditive Errors", 
            lambda: [(device, ae) for device, d in self.results.items()
                    for _, frames in d['frame_level'].items() for ae, _ in frames],
            'mean'),

            ("Global Mean\nVideo-Level\nAdditive Errors",
            lambda: [(device, ae_nae[0]) for device, d in self.results.items()
                    for ae_nae in d['video_mean'].values()],
            'mean'),

            ("Global Mean\nDevice-Level\nAdditive Errors",
            lambda: [(device, d['device_mean'][0]) for device, d in self.results.items()],
            'none'),

            ("Global Median\nVideo-Level\nAdditive Errors",
            lambda: [(device, ae_nae[0]) for device, d in self.results.items()
                    for ae_nae in d['video_median'].values()],
            'mean'),

            ("Global Median\nDevice-Level\nAdditive Errors",
            lambda: [(device, d['device_median'][0]) for device, d in self.results.items()],
            'none')
        ]

        fig, axes = plt.subplots(nrows=1, ncols=5, figsize=(12, 3), sharey=False)

        pos3 = axes[2].get_position()
        pos4 = axes[3].get_position()

        x = 0.75 * pos3.x1 + 0.25 * pos4.x0

        y0 = min(pos3.y0, pos4.y0)
        y1 = max(pos3.y1, pos4.y1)

        line = mlines.Line2D([x, x], [y0, y1], color='gray', linewidth=1.5, linestyle='--', transform=fig.transFigure)
        fig.add_artist(line)

        device_names = list(self.results.keys())
        device_labels = list(range(1, len(device_names) + 1))
        device_mapping = dict(zip(device_names, device_labels))

        ae_vals_1_to_3 = []
        ae_vals_4_to_5 = []

        for idx, (_, data_fn, agg) in enumerate(plot_specs):
            data = data_fn()
            if not data:
                continue

            df = pd.DataFrame(data, columns=["Device", "AE"])
            df["DeviceID"] = df["Device"].map(device_mapping)
            df = df.drop('Device', axis=1)
            if agg == 'mean':
                df = df.groupby("DeviceID", as_index=False).mean()
            if idx < 3:
                ae_vals_1_to_3.extend(df["AE"].tolist())
            else:
                ae_vals_4_to_5.extend(df["AE"].tolist())

        y1_min, y1_max = min(ae_vals_1_to_3), max(ae_vals_1_to_3)
        y2_min, y2_max = min(ae_vals_4_to_5), max(ae_vals_4_to_5)

        for i, (ax, (title, data_fn, agg)) in enumerate(zip(axes, plot_specs)):
            data = data_fn()
            if not data:
                ax.set_visible(False)
                continue

            df = pd.DataFrame(data, columns=["Device", "AE"])
            df["DeviceID"] = df["Device"].map(device_mapping)
            df = df.drop('Device', axis=1)
            if agg == 'mean':
                df = df.groupby("DeviceID", as_index=False).mean()

            sns.barplot(data=df, x="DeviceID", y="AE", ax=ax, palette="crest")

            # ax.set_title(title, fontsize=8.5)
            ax.set_xlabel("Device ID", fontsize=7)
            if i == 0:
                ax.set_ylabel("Additive Error (AE) | M2", fontsize=7)
            else:
                ax.set_ylabel("")
            ax.set_xticks(range(len(device_names)))
            ax.set_xticklabels(df["DeviceID"].unique(), rotation=0, size=6)
            ax.tick_params(axis='y', labelsize=6)
            ax.yaxis.get_offset_text().set_fontsize(6)

            # Apply common y-axis scale
            if i < 3:
                ax.set_ylim(y1_min, y1_max)
            else:
                ax.set_ylim(y2_min, y2_max)

        plt.tight_layout(rect=[0, 0, 0.97, 0.92])
        plt.show()


    def plot_ae_box_bar_combination(self):
        
        plot_specs = [
            ("Local\nAdditive Errors", 
            lambda: [(device, ae) for device, d in self.results.items()
                    for _, frames in d['frame_level'].items() for ae, _ in frames],
            'box'),

            ("Video Mean\nAdditive Errors",
            lambda: [(device, ae_nae[0]) for device, d in self.results.items()
                    for ae_nae in d['video_mean'].values()],
            'box'),

            ("Video Median\nAdditive Errors",
            lambda: [(device, ae_nae[0]) for device, d in self.results.items()
                    for ae_nae in d['video_median'].values()],
            'box'),

            ("Device Mean\nAdditive Errors",
            lambda: [(device, d['device_mean'][0]) for device, d in self.results.items()],
            'bar'),

            ("Device Median\nAdditive Errors",
            lambda: [(device, d['device_median'][0]) for device, d in self.results.items()],
            'bar')
        ]

        fig, axes = plt.subplots(nrows=1, ncols=5, figsize=(12,3), sharey=False)

        device_names = list(self.results.keys())
        device_labels = list(range(1, len(device_names) + 1))
        device_mapping = dict(zip(device_names, device_labels))

        for i, (ax, (title, data_fn, plot_type)) in enumerate(zip(axes, plot_specs)):
            data = data_fn()
            if not data:
                ax.set_visible(False)
                continue

            df = pd.DataFrame(data, columns=["Device", "AE"])
            df["DeviceID"] = df["Device"].map(device_mapping)
            df = df.drop('Device', axis=1)

            if plot_type == 'box':
                sns.boxplot(data=df, x="DeviceID", y="AE", ax=ax, palette="pastel")
            elif plot_type == 'bar':
                df = df.groupby("DeviceID", as_index=False).mean()
                sns.barplot(data=df, x="DeviceID", y="AE", ax=ax, palette="crest")

            # ax.set_title(title, fontsize=8.5)
            ax.set_xlabel("Device ID",fontsize=7)
            if i == 0:
                ax.set_ylabel("Additive Error (AE) | M2",fontsize=7)
            else:
                ax.set_ylabel("")
            ax.set_xticks(range(len(device_labels)))
            ax.set_xticklabels(df["DeviceID"].unique(), rotation=0, size=6)
            ax.tick_params(axis='y', labelsize=6)
            ax.yaxis.get_offset_text().set_fontsize(6)

        plt.tight_layout(rect=[0, 0, 0.97, 0.92])
        plt.show()

    def save_ae_nae_to_excel(self, results_dict, output_path):
        # 1. Local
        local_data = []
        for device, d_result in results_dict.items():
            for video_name, frame_errors in d_result['frame_level'].items():
                for frame_id, (ae, nae) in enumerate(frame_errors):
                    local_data.append([device, video_name, frame_id, ae, nae])
        df_local = pd.DataFrame(local_data, columns=['device', 'video_name', 'frame_id', 'ae', 'nae'])

        # 2. Video Mean
        video_mean_data = []
        for device, d_result in results_dict.items():
            for video_name, (ae, nae) in d_result['video_mean'].items():
                video_mean_data.append([device, video_name, ae, nae])
        df_video_mean = pd.DataFrame(video_mean_data, columns=['device', 'video_name', 'ae', 'nae'])

        # 3. Video Median
        video_median_data = []
        for device, d_result in results_dict.items():
            for video_name, (ae, nae) in d_result['video_median'].items():
                video_median_data.append([device, video_name, ae, nae])
        df_video_median = pd.DataFrame(video_median_data, columns=['device', 'video_name', 'ae', 'nae'])

        # 4. Device Mean
        device_mean_data = []
        for device, d_result in results_dict.items():
            ae, nae = d_result['device_mean']
            device_mean_data.append([device, ae, nae])
        df_device_mean = pd.DataFrame(device_mean_data, columns=['device', 'ae', 'nae'])

        # 5. Device Median
        device_median_data = []
        for device, d_result in results_dict.items():
            ae, nae = d_result['device_median']
            device_median_data.append([device, ae, nae])
        df_device_median = pd.DataFrame(device_median_data, columns=['device', 'ae', 'nae'])

        # Save to Excel
        with pd.ExcelWriter(output_path) as writer:
            df_local.to_excel(writer, sheet_name='local', index=False)
            df_video_mean.to_excel(writer, sheet_name='video_mean', index=False)
            df_video_median.to_excel(writer, sheet_name='video_median', index=False)
            df_device_mean.to_excel(writer, sheet_name='device_mean', index=False)
            df_device_median.to_excel(writer, sheet_name='device_median', index=False)

        print(f"Excel file saved to {output_path}")