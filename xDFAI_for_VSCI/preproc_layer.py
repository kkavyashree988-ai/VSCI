import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='scd')
class InputRescale(tf.keras.layers.Layer):
    """y = x * scale + offset. Used by the IMPROVED experiment to map [0,1] images to the [-1,1] range that the
    ImageNet-pretrained ResNet50V2 expects (tf.keras.applications.resnet_v2.preprocess_input), *inside* the model, so
    the checkpoint carries its own preprocessing (evaluation + SHAP feed plain [0,1] frames either way)."""

    def __init__(self, scale=2.0, offset=-1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)
        self.offset = float(offset)

    def call(self, x):
        return x * self.scale + self.offset

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'scale': self.scale, 'offset': self.offset})
        return cfg
