import numpy as np

class SHAPVarianceAnalyzer:
    def __init__(self, frame_shap_tensors, global_shap_tensor):
        self.frame_shap_tensors = frame_shap_tensors
        self.global_shap_tensor = global_shap_tensor

    def compute_variance(self):
        T = len(self.frame_shap_tensors)
        num_pixels = np.prod(self.global_shap_tensor.shape)
        total_variance = 0.0

        for S_t in self.frame_shap_tensors:
            pixelwise_squared_diff = (S_t - self.global_shap_tensor) **2
            spatial_mean = np.sum(pixelwise_squared_diff) / num_pixels
            total_variance += spatial_mean

        variance = total_variance/T
        return variance