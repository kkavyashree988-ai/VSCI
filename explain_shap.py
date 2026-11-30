
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image

from models import MobileNet
from predict_my_video import preprocess_image, CLASS_NAMES


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

def load_model(model_path):

    model_path = Path(model_path)

    net = MobileNet(
        global_results_dir=model_path.parent.parent.parent,
        model_name="mobile_10camera",
        const_type=None,
        lr=0.001
    )

    model = net.create_model(
        num_classes=10,
        height=480,
        width=800,
        use_pretrained=False
    )

    model.load_weights(str(model_path))

    return model


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

def predict_image(model, image_array):

    prediction = model.predict(
        np.expand_dims(image_array, axis=0),
        verbose=0
    )[0]

    predicted_index = int(np.argmax(prediction))

    return prediction, predicted_index


# ---------------------------------------------------------
# FIND LAST CONVOLUTIONAL LAYER
# ---------------------------------------------------------

def find_last_conv_layer(model):
    """
    Find the last spatial Conv2D layer.
    Exclude 1x1 classification/logit outputs.
    """

    conv_layers = []

    def inspect(layers):
        for layer in layers:
            if isinstance(layer, tf.keras.layers.Conv2D):
                output_shape = layer.output.shape

                if (
                    len(output_shape) == 4
                    and output_shape[1] is not None
                    and output_shape[2] is not None
                    and output_shape[1] > 1
                    and output_shape[2] > 1
                ):
                    conv_layers.append(layer)

            if hasattr(layer, "layers") and layer.layers:
                inspect(layer.layers)

    inspect(model.layers)

    if not conv_layers:
        raise RuntimeError(
            "No spatial Conv2D layer found for Grad-CAM."
        )

    selected_layer = conv_layers[-1]

    print(
        "Selected Grad-CAM layer:",
        selected_layer.name,
        selected_layer.output.shape
    )

    return selected_layer
# ---------------------------------------------------------
# FAST GRAD-CAM
# ---------------------------------------------------------

def generate_gradcam(model, image_array, output_path):

    conv_layer = find_last_conv_layer(model)

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            conv_layer.output,
            model.output
        ]
    )

    input_tensor = tf.convert_to_tensor(
        np.expand_dims(image_array, axis=0),
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            input_tensor,
            training=False
        )

        predicted_index = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise RuntimeError(
            "Gradients could not be calculated for the selected "
            "convolutional layer."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap.numpy()

    # Normalize heatmap
    maximum = np.max(heatmap)

    if maximum <= 1e-8:
        raise RuntimeError(
            "Grad-CAM heatmap is empty."
        )

    heatmap = heatmap / maximum

    # Resize to original image dimensions
    heatmap = cv2.resize(
        heatmap,
        (image_array.shape[1], image_array.shape[0]),
        interpolation=cv2.INTER_LINEAR
    )

    # -----------------------------------------------------
    # SELECT ONLY THE STRONGEST 10% OF POSITIVE ACTIVATIONS
    # -----------------------------------------------------

    positive_indices = np.flatnonzero(
        heatmap.flatten() > 0
    )

    if positive_indices.size == 0:
        raise RuntimeError(
            "No positive Grad-CAM activations were found."
        )

    # Select the strongest 10% of positive activation pixels
    selected_count = max(
        1,
        int(np.ceil(positive_indices.size * 0.30))
    )

    positive_values = heatmap.flatten()[positive_indices]

    strongest_positions = np.argpartition(
        positive_values,
        -selected_count
    )[-selected_count:]

    selected_indices = positive_indices[strongest_positions]

    activation_mask = np.zeros(
        heatmap.size,
        dtype=bool
    )

    activation_mask[selected_indices] = True

    activation_mask = activation_mask.reshape(
        heatmap.shape
    )

    # Keep only selected activations
    selected_heatmap = np.zeros_like(
        heatmap,
        dtype=np.float32
    )

    selected_heatmap[activation_mask] = heatmap[
        activation_mask
    ]

    # Normalize selected heatmap
    selected_maximum = np.max(selected_heatmap)

    if selected_maximum > 1e-8:
        selected_heatmap = (
            selected_heatmap / selected_maximum
        )

    # -----------------------------------------------------
    # CREATE COLOURED HEATMAP
    # -----------------------------------------------------

    original = np.clip(
        image_array,
        0,
        1
    )

    heatmap_uint8 = np.uint8(
        255 * selected_heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    colored_heatmap = colored_heatmap.astype(
        np.float32
    ) / 255.0

    # -----------------------------------------------------
    # OVERLAY ONLY THE SELECTED ACTIVATION REGIONS
    # -----------------------------------------------------

    overlay = original.copy()

    alpha = 0.55

    overlay[activation_mask] = (
        (1 - alpha) * original[activation_mask]
        + alpha * colored_heatmap[activation_mask]
    )

    overlay = np.clip(
        overlay,
        0,
        1
    )

    # -----------------------------------------------------
    # SAVE RESULT
    # -----------------------------------------------------

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Frame")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title("Grad-CAM - Strongest 30% Activations")
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_path,
        bbox_inches="tight",
        dpi=150
    )

    plt.close()

    print(
        "Grad-CAM selected activation percentage:",
        round(
            100 * np.mean(activation_mask),
            2
        ),
        "%"
    )


# ---------------------------------------------------------
# DETAILED SHAP EXPLANATION
# ---------------------------------------------------------

def generate_shap(model, image_array, args, output_path):

    def predict_fn(images):

        images = np.asarray(
            images,
            dtype=np.float32
        )

        return model.predict(
            images,
            batch_size=args.batch_size,
            verbose=0
        )

    masker = shap.maskers.Image(
        "blur(32,32)",
        image_array.shape
    )

    explainer = shap.Explainer(
        predict_fn,
        masker,
        output_names=CLASS_NAMES
    )

    shap_values = explainer(
        np.expand_dims(image_array, axis=0),
        max_evals=args.max_evals,
        batch_size=args.batch_size,
        outputs=shap.Explanation.argsort.flip[:1]
    )

    plt.figure()

    shap.image_plot(
        shap_values,
        show=False
    )

    plt.savefig(
        output_path,
        bbox_inches="tight",
        dpi=150
    )

    plt.close("all")

    return shap_values


# ---------------------------------------------------------
# SHAP IMPORTANCE MAP
# ---------------------------------------------------------

def get_shap_importance_map(shap_values):

    values = np.asarray(
        shap_values.values
    )

    values = np.squeeze(values)

    if values.ndim == 3:

        importance = np.mean(
            np.abs(values),
            axis=-1
        )

    elif values.ndim == 2:

        importance = np.abs(values)

    else:

        raise ValueError(
            f"Unexpected SHAP array shape: {values.shape}"
        )

    return importance


# ---------------------------------------------------------
# CREATE REGION MASK
# ---------------------------------------------------------

def create_region_mask(
    importance_map,
    image_height,
    image_width,
    fraction=0.25,
    random_seed=None
):

    rows = 16
    cols = 16

    resized = cv2.resize(
        importance_map.astype(np.float32),
        (cols, rows)
    )

    if random_seed is None:

        flat_indices = np.argsort(
            resized.flatten()
        )[::-1]

    else:

        rng = np.random.default_rng(
            random_seed
        )

        flat_indices = rng.permutation(
            rows * cols
        )

    selected_count = max(
        1,
        int(rows * cols * fraction)
    )

    selected_indices = flat_indices[
        :selected_count
    ]

    grid_mask = np.zeros(
        (rows, cols),
        dtype=np.float32
    )

    grid_mask.flat[selected_indices] = 1.0

    full_mask = cv2.resize(
        grid_mask,
        (image_width, image_height),
        interpolation=cv2.INTER_NEAREST
    )

    return full_mask.astype(np.float32)


# ---------------------------------------------------------
# SHAP FAITHFULNESS TEST
# ---------------------------------------------------------

def test_shap_faithfulness(
    model,
    image_array,
    shap_values,
    predicted_index,
    random_trials=10
):

    print(
        "\n========== SHAP FAITHFULNESS TEST =========="
    )

    height, width = image_array.shape[:2]

    importance_map = get_shap_importance_map(
        shap_values
    )

    # Blur reference image
    blurred_image = cv2.GaussianBlur(
        image_array,
        (31, 31),
        0
    )

    # -----------------------------------------------------
    # CREATE SHAP-MASKED IMAGE
    # -----------------------------------------------------

    shap_mask = create_region_mask(
        importance_map,
        height,
        width,
        fraction=0.25
    )

    shap_mask_3d = np.expand_dims(
        shap_mask,
        axis=-1
    )

    shap_masked_image = (
        image_array * (1 - shap_mask_3d)
        + blurred_image * shap_mask_3d
    )

    # -----------------------------------------------------
    # CREATE RANDOM-MASKED IMAGES
    # -----------------------------------------------------

    masked_images = [
        image_array,
        shap_masked_image
    ]

    for trial in range(random_trials):

        random_mask = create_region_mask(
            np.ones_like(importance_map),
            height,
            width,
            fraction=0.25,
            random_seed=trial + 100
        )

        random_mask_3d = np.expand_dims(
            random_mask,
            axis=-1
        )

        random_masked_image = (
            image_array * (1 - random_mask_3d)
            + blurred_image * random_mask_3d
        )

        masked_images.append(random_masked_image)

    # -----------------------------------------------------
    # BATCH PREDICTIONS
    # -----------------------------------------------------

    prediction_batch = np.stack(
        masked_images
    ).astype(np.float32, copy=False)

    batch_predictions = model.predict(
        prediction_batch,
        batch_size=2,
        verbose=0
    )

    original_score = float(
        batch_predictions[0][predicted_index]
    )

    shap_score = float(
        batch_predictions[1][predicted_index]
    )

    shap_score_drop = (
        original_score - shap_score
    )

    random_scores = batch_predictions[2:, predicted_index]

    random_drops = (
        original_score - random_scores
    ).tolist()

    random_mean = float(
        np.mean(random_drops)
    )

    random_std = float(
        np.std(random_drops)
    )

    difference = (
        shap_score_drop - random_mean
    )

    # -----------------------------------------------------
    # REPORT RESULTS
    # -----------------------------------------------------

    print(
        f"Original target-class score: {original_score:.4f}"
    )

    print(
        f"After SHAP-region masking: {shap_score:.4f}"
    )

    print(
        f"SHAP score drop: {shap_score_drop:.4f}"
    )

    print(
        f"Random masking average drop: {random_mean:.4f}"
    )

    print(
        f"Random masking standard deviation: {random_std:.4f}"
    )

    print(
        f"SHAP advantage over random: {difference:.4f}"
    )

    if difference > 0:

        conclusion = (
            "SHAP performed better than random masking "
            "for this frame."
        )

    elif difference < 0:

        conclusion = (
            "Random masking produced a larger score drop. "
            "SHAP did not outperform the random baseline."
        )

    else:

        conclusion = (
            "SHAP and random masking produced equal "
            "average score drops."
        )

    print(
        "\nConclusion:",
        conclusion
    )

    report = {
        "original_target_score": original_score,
        "shap_masked_score": shap_score,
        "shap_score_drop": float(shap_score_drop),
        "random_mean_score_drop": random_mean,
        "random_std_score_drop": random_std,
        "shap_advantage_over_random": float(difference),
        "random_trials": random_trials,
        "masked_area_fraction": 0.25,
        "conclusion": conclusion
    }

    return report



def main():

    parser = argparse.ArgumentParser(
        description=(
            "VSCI image explanation using Grad-CAM or SHAP"
        )
    )

    parser.add_argument(
        "--image",
        default=None
    )

    parser.add_argument(
        "--images",
        nargs="+",
        default=None
    )

    parser.add_argument(
        "--outputs",
        nargs="+",
        default=None
    )

    parser.add_argument(
        "--model",
        default=str(
            Path.home()
            / "scd-videos-main/results/models/mobile_10camera/fm-e00001.h5"
        )
    )

    parser.add_argument(
        "--mode",
        choices=["fast", "detailed"],
        default="fast"
    )

    parser.add_argument(
        "--max_evals",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--random_trials",
        type=int,
        default=10
    )

    parser.add_argument(
        "--output",
        default="explanation.png"
    )

    args = parser.parse_args()

    if args.image and args.images:
        parser.error("Use either --image or --images, not both.")

    if args.images:
        image_paths = [Path(item) for item in args.images]
    elif args.image:
        image_paths = [Path(args.image)]
    else:
        parser.error("Provide --image or --images.")

    if args.outputs:
        output_paths = [
            Path(item).resolve() for item in args.outputs
        ]
    elif len(image_paths) == 1:
        output_paths = [Path(args.output).resolve()]
    else:
        parser.error("Provide one --outputs path for each input image.")

    if len(image_paths) != len(output_paths):
        parser.error(
            "The number of input images and output paths must match."
        )

    for image_path, output_path in zip(image_paths, output_paths):

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Load the checkpoint ONCE for all representative frames.
    print("Loading model once for all representative frames...")

    model = load_model(args.model)

    for frame_position, (image_path, output_path) in enumerate(
        zip(image_paths, output_paths),
        start=1
    ):

        print(
            f"\\n========== FRAME {frame_position}/"
            f"{len(image_paths)} =========="
        )

        with Image.open(image_path) as image:
            frame = preprocess_image(image)

        image_array = frame.numpy().astype(np.float32)

        prediction, predicted_index = predict_image(
            model,
            image_array
        )

        print("\\n========== PREDICTION ==========")

        print(
            "Predicted camera:",
            CLASS_NAMES[predicted_index]
        )

        print(
            "Model output:",
            float(prediction[predicted_index])
        )

        print("Explanation mode:", args.mode.upper())

        # -------------------------------------------------
        # FAST MODE: GRAD-CAM
        # -------------------------------------------------

        if args.mode == "fast":

            print("\\nGenerating fast Grad-CAM explanation...")

            generate_gradcam(
                model,
                image_array,
                output_path
            )

            print(
                "\\nGrad-CAM explanation saved to:",
                output_path
            )

            print(
                "Fast mode does not calculate SHAP faithfulness. "
                "Use detailed mode to run the SHAP masking test."
            )

        # -------------------------------------------------
        # DETAILED MODE: SHAP + FAITHFULNESS
        # -------------------------------------------------

        else:

            print("\\nGenerating detailed SHAP explanation...")

            shap_values = generate_shap(
                model,
                image_array,
                args,
                output_path
            )

            # Save the numerical SHAP importance map for later
            # aggregation across representative video frames.
            importance_map = get_shap_importance_map(shap_values)

            importance_path = output_path.with_name(
                output_path.stem + "_importance.npy"
            )

            np.save(importance_path, importance_map)

            print(
                "Numerical SHAP importance map saved to:",
                importance_path
            )

            print(
                "\\nSHAP explanation saved to:",
                output_path
            )

            faithfulness_report = test_shap_faithfulness(
                model,
                image_array,
                shap_values,
                predicted_index,
                random_trials=args.random_trials
            )

            report_path = output_path.with_name(
                output_path.stem + "_faithfulness.json"
            )

            with open(
                report_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    faithfulness_report,
                    file,
                    indent=4
                )

            print(
                "\\nFaithfulness report saved to:",
                report_path
            )


if __name__ == "__main__":
    main()
