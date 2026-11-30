"""Load a checkpoint produced by scd-videos (Keras 3 `.keras`, or legacy Keras-2 `.h5`) inside the SHAP environment."""
import os

import keras

from constrained_layer import Constrained3DKernelMinimal
from preproc_layer import InputRescale

CUSTOM_OBJECTS = {'Constrained3DKernelMinimal': Constrained3DKernelMinimal, 'InputRescale': InputRescale}


def load_checkpoint(path):
    path = str(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    try:
        model = keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS, compile=False)
    except Exception as e:
        raise RuntimeError(
            f'Could not load {path} with Keras {keras.__version__}: {type(e).__name__}: {e}\n'
            'If the checkpoint is a legacy .h5 written by TensorFlow 2.7 / Keras 2, the safest fix is to train in an '
            'environment with TensorFlow 2.17 (Keras 3) so that it is saved as .keras - see README section "Which '
            'environment trains / explains").') from e
    return model


def input_hw(model):
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    return int(shape[1]), int(shape[2])
