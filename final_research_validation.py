import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import csv
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from predict_my_video import CLASS_NAMES, preprocess_image
from explain_shap import (
    load_model,
    generate_shap,
    get_shap_importance_map,
    test_shap_faithfulness
)
from types import SimpleNamespace


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = Path.home() / "datasets/IFrameForEvalution20Class_full/FrameDatabaseTesting"
MODEL_PATH = Path("results/models/mobile_10camera/fm-e00001.h5")

BATCH_SIZE = 2
SHAP_CANDIDATES_PER_CLASS = 4
SHAP_MAX_EVALS = 100
SHAP_BATCH_SIZE = 1
RANDOM_TRIALS = 10
ADAPTIVE_UNCERTAINTY_THRESHOLD = 0.35

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT = Path("results/final_research_validation") / timestamp

OUTPUT.mkdir(parents=True, exist_ok=False)
(OUTPUT / "shap_explanations").mkdir()
(OUTPUT / "faithfulness").mkdir()

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, number_of_classes):
    matrix = np.zeros(
        (number_of_classes, number_of_classes),
        dtype=np.int64
    )

    for actual, predicted in zip(y_true, y_pred):
        matrix[int(actual), int(predicted)] += 1

    precision = []
    recall = []
    f1 = []

    for index in range(number_of_classes):
        tp = matrix[index, index]
        fp = matrix[:, index].sum() - tp
        fn = matrix[index, :].sum() - tp

        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        score = 2 * p * r / (p + r) if p + r else 0.0

        precision.append(float(p))
        recall.append(float(r))
        f1.append(float(score))

    accuracy = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": int(matrix[i].sum()),
                "correct": int(matrix[i, i])
            }
            for i in range(number_of_classes)
        },
        "confusion_matrix": matrix.tolist()
    }


def normalized_entropy(probabilities):
    p = np.clip(probabilities, 1e-8, 1.0)
    entropy = -np.sum(p * np.log(p), axis=1)
    return entropy / np.log(len(CLASS_NAMES))


def normalize_map(values):
    values = np.nan_to_num(
        np.asarray(values, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )
    maximum = np.max(np.abs(values))
    if maximum > 0:
        values = values / maximum
    return values


def map_consistency(maps):
    vectors = [normalize_map(x).ravel() for x in maps]
    similarities = []

    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            a, b = vectors[i], vectors[j]
            denominator = np.linalg.norm(a) * np.linalg.norm(b)

            if denominator > 0:
                similarities.append(float(np.dot(a, b) / denominator))

    return float(np.mean(similarities)) if similarities else None


# ============================================================
# DATASET DISCOVERY
# ============================================================

print("\n========== FINAL RESEARCH VALIDATION ==========")
print("Dataset:", DATASET)
print("Checkpoint:", MODEL_PATH)
print("Output:", OUTPUT)

if not DATASET.exists():
    raise FileNotFoundError(f"Test dataset not found: {DATASET}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

paths = []
labels = []

for class_index, class_name in enumerate(CLASS_NAMES):
    class_dir = DATASET / class_name

    if not class_dir.exists():
        raise FileNotFoundError(f"Missing camera folder: {class_dir}")

    class_files = sorted(
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"{class_name:25s}: {len(class_files)} images")

    for path in class_files:
        paths.append(path)
        labels.append(class_index)

if not paths:
    raise RuntimeError("No test images were found.")

labels = np.asarray(labels, dtype=np.int64)

print("\nTotal test images:", len(paths))
print("Number of camera classes:", len(CLASS_NAMES))

# ============================================================
# LOAD EXISTING MODEL
# ============================================================

print("\nLoading existing checkpoint...")
model = load_model(MODEL_PATH)

# ============================================================
# FULL TEST DATASET PREDICTION
# ============================================================

print("\n========== TEST DATASET EVALUATION ==========")

all_probabilities = []
prediction_records = []

prediction_start = time.perf_counter()

for start in range(0, len(paths), BATCH_SIZE):
    batch_paths = paths[start:start + BATCH_SIZE]
    batch_images = []

    for path in batch_paths:
        with Image.open(path) as image:
            processed = preprocess_image(image).numpy()
        batch_images.append(processed.astype(np.float32))

    batch = np.stack(batch_images, axis=0)

    probabilities = model.predict(batch, verbose=0)
    all_probabilities.append(probabilities)

    if (start // BATCH_SIZE + 1) % 100 == 0:
        print(
            f"Processed {min(start + BATCH_SIZE, len(paths))}"
            f" / {len(paths)} test images"
        )

prediction_seconds = time.perf_counter() - prediction_start

probabilities = np.concatenate(all_probabilities, axis=0)
predictions = np.argmax(probabilities, axis=1)
uncertainties = normalized_entropy(probabilities)

metrics = calculate_metrics(
    labels,
    predictions,
    len(CLASS_NAMES)
)

metrics["number_of_test_images"] = len(paths)
metrics["prediction_seconds"] = prediction_seconds
metrics["mean_normalized_prediction_entropy"] = float(
    np.mean(uncertainties)
)

print("\n========== CLASSIFICATION RESULTS ==========")
print("Test images:", len(paths))
print(f"Accuracy:       {metrics['accuracy']:.4%}")
print(f"Macro precision:{metrics['macro_precision']:.4f}")
print(f"Macro recall:   {metrics['macro_recall']:.4f}")
print(f"Macro F1:       {metrics['macro_f1']:.4f}")
print(f"Prediction time: {prediction_seconds:.2f} seconds")

print("\nPer-camera results:")

for name, values in metrics["per_class"].items():
    print(
        f"{name:25s} "
        f"F1={values['f1']:.4f} "
        f"correct={values['correct']}/{values['support']}"
    )

# Save predictions.
prediction_csv = OUTPUT / "test_predictions.csv"

with open(prediction_csv, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "image_path",
        "ground_truth",
        "predicted_camera",
        "correct",
        "top1_probability",
        "normalized_entropy"
    ])

    for i, path in enumerate(paths):
        writer.writerow([
            str(path),
            CLASS_NAMES[labels[i]],
            CLASS_NAMES[predictions[i]],
            bool(labels[i] == predictions[i]),
            float(np.max(probabilities[i])),
            float(uncertainties[i])
        ])

# Save confusion matrix.
matrix = np.asarray(metrics["confusion_matrix"])

fig, ax = plt.subplots(figsize=(12, 10))
image = ax.imshow(matrix, interpolation="nearest")
ax.set_title("10-Camera Test Confusion Matrix")
ax.set_xlabel("Predicted camera")
ax.set_ylabel("Ground-truth camera")
ax.set_xticks(range(len(CLASS_NAMES)))
ax.set_yticks(range(len(CLASS_NAMES)))
ax.set_xticklabels(CLASS_NAMES, rotation=70, ha="right")
ax.set_yticklabels(CLASS_NAMES)
fig.colorbar(image, ax=ax)
fig.tight_layout()
fig.savefig(OUTPUT / "confusion_matrix.png", dpi=160)
plt.close(fig)

# ============================================================
# UNCERTAINTY-BASED ADAPTIVE EXPLANATION SELECTION
# ============================================================

print("\n========== ADAPTIVE SHAP CANDIDATE SELECTION ==========")

selected_indices = []
adaptive_records = []

for class_index, class_name in enumerate(CLASS_NAMES):
    class_indices = [
        i for i, label in enumerate(labels)
        if label == class_index
    ]

    # Choose a reproducible, evenly distributed candidate subset.
    candidate_count = min(
        SHAP_CANDIDATES_PER_CLASS,
        len(class_indices)
    )

    positions = np.linspace(
        0,
        len(class_indices) - 1,
        candidate_count,
        dtype=int
    )

    candidates = [class_indices[p] for p in positions]

    candidate_uncertainties = [
        float(uncertainties[i]) for i in candidates
    ]

    mean_uncertainty = float(np.mean(candidate_uncertainties))

    # Explain two uncertain candidates for uncertain classes;
    # otherwise explain one candidate.
    explanation_count = (
        2 if mean_uncertainty >= ADAPTIVE_UNCERTAINTY_THRESHOLD
        else 1
    )

    ranked = sorted(
        candidates,
        key=lambda i: uncertainties[i],
        reverse=True
    )

    chosen = ranked[:min(explanation_count, len(ranked))]
    selected_indices.extend(chosen)

    adaptive_records.append({
        "camera": class_name,
        "candidate_count": len(candidates),
        "mean_normalized_entropy": mean_uncertainty,
        "adaptive_explanation_count": len(chosen),
        "selected_images": [str(paths[i]) for i in chosen]
    })

    print(
        f"{class_name:25s} "
        f"uncertainty={mean_uncertainty:.4f} "
        f"selected={len(chosen)}"
    )

print("Total adaptively selected SHAP images:", len(selected_indices))

# ============================================================
# SHAP AND FAITHFULNESS VALIDATION
# ============================================================

print("\n========== MULTI-IMAGE SHAP VALIDATION ==========")

shap_args = SimpleNamespace(
    max_evals=SHAP_MAX_EVALS,
    batch_size=SHAP_BATCH_SIZE,
    random_trials=RANDOM_TRIALS
)

shap_maps = []
shap_records = []
shap_total_seconds = 0.0
faithfulness_advantages = []

for count, index in enumerate(selected_indices, start=1):
    path = paths[index]
    true_name = CLASS_NAMES[labels[index]]
    predicted_name = CLASS_NAMES[predictions[index]]

    print(
        f"\nSHAP {count}/{len(selected_indices)}: "
        f"{path.name}"
    )

    with Image.open(path) as image:
        processed = preprocess_image(image).numpy()

    processed = processed.astype(np.float32)

    explanation_path = (
        OUTPUT / "shap_explanations" / f"explanation_{count:03d}.png"
    )

    started = time.perf_counter()

    shap_values = generate_shap(
        model,
        processed,
        shap_args,
        explanation_path
    )

    explanation_seconds = time.perf_counter() - started
    shap_total_seconds += explanation_seconds

    importance = get_shap_importance_map(shap_values)
    shap_maps.append(importance)

    faithfulness = test_shap_faithfulness(
        model,
        processed,
        shap_values,
        int(predictions[index]),
        random_trials=RANDOM_TRIALS
    )

    report_path = (
        OUTPUT / "faithfulness" / f"faithfulness_{count:03d}.json"
    )

    report_path.write_text(
        json.dumps(faithfulness, indent=4),
        encoding="utf-8"
    )

    advantage = faithfulness.get("shap_advantage_over_random")

    if advantage is not None:
        faithfulness_advantages.append(float(advantage))

    shap_records.append({
        "image": str(path),
        "ground_truth": true_name,
        "prediction": predicted_name,
        "classification_correct": bool(labels[index] == predictions[index]),
        "confidence": float(np.max(probabilities[index])),
        "normalized_entropy": float(uncertainties[index]),
        "explanation_seconds": explanation_seconds,
        "faithfulness_advantage_over_random": advantage
    })

    print("Explanation time:", round(explanation_seconds, 2), "seconds")
    print("Ground truth:", true_name)
    print("Prediction:", predicted_name)
    print("Faithfulness advantage:", advantage)

    del shap_values

consistency = map_consistency(shap_maps)

mean_faithfulness = (
    float(np.mean(faithfulness_advantages))
    if faithfulness_advantages else None
)

# ============================================================
# SAVE FINAL REPORT
# ============================================================

report = {
    "timestamp": timestamp,
    "checkpoint": str(MODEL_PATH),
    "dataset": str(DATASET),
    "classification": metrics,
    "shap_validation": {
        "selected_image_count": len(selected_indices),
        "total_explanation_seconds": shap_total_seconds,
        "mean_pairwise_shap_map_cosine_similarity": consistency,
        "mean_faithfulness_advantage_over_random": mean_faithfulness,
        "individual_records": shap_records
    },
    "adaptive_selection": {
        "method": (
            "Select one or two high-uncertainty candidate images "
            "per camera class using normalized predictive entropy."
        ),
        "uncertainty_threshold": ADAPTIVE_UNCERTAINTY_THRESHOLD,
        "records": adaptive_records
    },
    "limitations": [
        "Classification metrics are image-level test-set metrics.",
        "Images from the same source video may be correlated; "
        "they must not be treated as independent video samples.",
        "Adaptive selection here is an uncertainty-based test-set "
        "candidate-selection experiment, not yet an integrated "
        "adaptive video-frame selector in the Streamlit application.",
        "SHAP cosine similarity measures map similarity, not proof "
        "of genuine camera fingerprint reliance.",
        "Faithfulness masking is a perturbation test, not proof "
        "of forensic reliability.",
        "No model training or checkpoint modification was performed."
    ]
}

report_path = OUTPUT / "final_research_report.json"

report_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

(OUTPUT / "adaptive_selection.json").write_text(
    json.dumps(adaptive_records, indent=4),
    encoding="utf-8"
)

print("\n========== FINAL VALIDATION SUMMARY ==========")
print(f"Test accuracy: {metrics['accuracy']:.4%}")
print(f"Macro F1: {metrics['macro_f1']:.4f}")
print("SHAP images explained:", len(selected_indices))
print("Total SHAP time:", round(shap_total_seconds, 2), "seconds")
print("SHAP consistency:", consistency)
print("Mean faithfulness advantage:", mean_faithfulness)
print("\nResults saved in:", OUTPUT)
print("Report:", report_path)

del model
