
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from models import MobileNet

MODEL_PATH = "/home/induk123/scd-videos-main/results/models/mobile_10camera/fm-e00001.h5"

CLASS_NAMES = [
    "HuaweiY7",
    "HuaweiY9",
    "Nokia5dot4",
    "Nokia7dot1",
    "SamsungA50",
    "SamsungNote9",
    "XioamiRedmiNote8",
    "XioamiRedmiNote9Pro",
    "iPhone8Plus",
    "iPhoneXsMax"
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Video file or folder containing frames")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--model", default=MODEL_PATH, help="Model checkpoint path")
    return parser.parse_args()


def preprocess_image(img):
    img = tf.convert_to_tensor(np.array(img.convert("RGB")))
    img = tf.image.convert_image_dtype(img, tf.float32)

    img_shape = tf.shape(img)
    img_height = img_shape[0]
    img_width = img_shape[1]

    def rotate():
        return tf.image.rot90(img)

    def no_rotate():
        return img

    img = tf.cond(img_height > img_width, rotate, no_rotate)

    img_shape = tf.shape(img)
    img_height = img_shape[0]
    img_width = img_shape[1]

    crop_height = tf.constant(480, dtype=tf.int32)
    crop_width = tf.constant(800, dtype=tf.int32)

    scale = tf.maximum(
        tf.cast(crop_height, tf.float32) / tf.cast(img_height, tf.float32),
        tf.cast(crop_width, tf.float32) / tf.cast(img_width, tf.float32)
    )

    # Safe resize: guarantee dimensions are at least 480 x 800.
    new_height = tf.maximum(
        tf.cast(
            tf.math.ceil(tf.cast(img_height, tf.float32) * scale),
            tf.int32
        ),
        crop_height
    )

    new_width = tf.maximum(
        tf.cast(
            tf.math.ceil(tf.cast(img_width, tf.float32) * scale),
            tf.int32
        ),
        crop_width
    )

    img = tf.image.resize(img, [new_height, new_width])

    img_height = tf.shape(img)[0]
    img_width = tf.shape(img)[1]

    offset_height = (img_height - crop_height) // 2
    offset_width = (img_width - crop_width) // 2

    return tf.image.crop_to_bounding_box(
        img,
        offset_height,
        offset_width,
        crop_height,
        crop_width
    )


def load_folder(folder, limit):
    extensions = {".jpg", ".jpeg", ".png"}

    paths = sorted(
        p for p in Path(folder).rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    if not paths:
        raise ValueError("No JPG, JPEG, or PNG frames found.")

    if limit > 0 and len(paths) > limit:
        indices = np.linspace(0, len(paths) - 1, limit, dtype=int)
        paths = [paths[i] for i in indices]

    images = []
    frame_identifiers = []

    for path in paths:
        try:
            with Image.open(path) as img:
                images.append(preprocess_image(img))
                frame_identifiers.append(str(path.relative_to(folder)))
        except Exception as exc:
            print(f"Skipping {path}: {exc}")

    return images, frame_identifiers


def load_video(video_path, limit):
    try:
        import cv2
    except ImportError:
        raise RuntimeError(
            "OpenCV is needed for video input. Install it with: "
            "pip install opencv-python"
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise ValueError("Could not read the video's frame count.")

    count = total if limit <= 0 else min(total, limit)
    indices = np.linspace(0, total - 1, count, dtype=int)

    images = []
    frame_identifiers = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()

        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            images.append(
                preprocess_image(Image.fromarray(rgb))
            )

            frame_identifiers.append(int(index))

    cap.release()

    return images, frame_identifiers


def main():
    args = parse_args()
    input_path = Path(args.input)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1")

    if input_path.is_dir():
        images, frame_identifiers = load_folder(
            input_path, args.frames
        )
        input_type = "Frame folder"

    else:
        images, frame_identifiers = load_video(
            input_path, args.frames
        )
        input_type = "Video"

    if not images:
        raise ValueError("No valid frames could be loaded.")

    print(f"Input type: {input_type}")
    print(f"Frames used: {len(images)}")

    model = MobileNet(
        global_results_dir=Path(args.model).parent.parent.parent,
        model_name="mobile_10camera",
        const_type=None,
        lr=0.001
    ).create_model(
        num_classes=10,
        height=480,
        width=800,
        use_pretrained=False
    )

    model.load_weights(args.model)

    dataset = tf.data.Dataset.from_generator(
        lambda: (img.numpy() for img in images),
        output_signature=tf.TensorSpec(
            shape=(480, 800, 3),
            dtype=tf.float32
        )
    ).batch(args.batch_size)

    predictions = model.predict(dataset, verbose=1)

    predicted_classes = np.argmax(predictions, axis=1)

    top1_scores = predictions[
        np.arange(len(predicted_classes)),
        predicted_classes
    ]

    votes = np.bincount(
        predicted_classes,
        minlength=len(CLASS_NAMES)
    )

    majority_order = np.argsort(votes)[::-1]

    mean_probabilities = predictions.mean(axis=0)
    softmax_order = np.argsort(mean_probabilities)[::-1]

    print("\n========== VIDEO PREDICTION ==========")
    print(f"Frames used: {len(predicted_classes)}")

    print("\nMajority-vote top 3:")

    for rank, index in enumerate(majority_order[:3], 1):
        vote_percentage = votes[index] / len(predicted_classes)

        print(
            f"Top {rank}: {CLASS_NAMES[index]} | "
            f"votes: {votes[index]} | "
            f"vote percentage: {vote_percentage:.2%}"
        )

    majority_index = majority_order[0]

    print(
        f"Majority-vote camera: "
        f"{CLASS_NAMES[majority_index]}"
    )

    print(
        f"Majority-vote percentage: "
        f"{votes[majority_index] / len(predicted_classes):.2%}"
    )

    print("\nAverage-softmax top 3:")

    for rank, index in enumerate(softmax_order[:3], 1):
        print(
            f"Top {rank}: {CLASS_NAMES[index]} | "
            f"mean model score: {mean_probabilities[index]:.2%}"
        )

    softmax_index = softmax_order[0]

    print(
        f"Average-softmax camera: "
        f"{CLASS_NAMES[softmax_index]}"
    )

    print(
        "Average-softmax mean model score: "
        f"{mean_probabilities[softmax_index]:.2%}"
    )

    print("=======================================")

    agreeing_frames = predicted_classes == majority_index

    agreeing_count = int(np.count_nonzero(agreeing_frames))
    disagreeing_count = len(predicted_classes) - agreeing_count

    print("\n========== FRAME-LEVEL PREDICTIONS ==========")

    for identifier, predicted_class, score, agrees in zip(
        frame_identifiers,
        predicted_classes,
        top1_scores,
        agreeing_frames
    ):
        disagreement = (
            ""
            if agrees
            else " | DISAGREES with majority-vote camera"
        )

        print(
            f"Frame {identifier} | "
            f"predicted camera: {CLASS_NAMES[predicted_class]} | "
            f"top-1 softmax score: {score:.2%}"
            f"{disagreement}"
        )

    print(f"Total frames processed: {len(predicted_classes)}")

    print(
        f"Frames agreeing with majority-vote camera: "
        f"{agreeing_count}"
    )

    print(
        f"Frames disagreeing with majority-vote camera: "
        f"{disagreeing_count}"
    )

    print(
        f"Frame agreement percentage: "
        f"{agreeing_count / len(predicted_classes):.2%}"
    )

    print("==============================================")


if __name__ == "__main__":
    main()
