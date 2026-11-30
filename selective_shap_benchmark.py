import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from explain_shap import (
    load_model,
    predict_image,
    generate_shap,
    get_shap_importance_map,
    test_shap_faithfulness
)
from predict_my_video import preprocess_image, CLASS_NAMES


def extract_candidates(video_path, output_dir, max_frames):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Could not determine video frame count.")

    count = min(max_frames, total_frames)
    indices = np.linspace(0, total_frames - 1, count, dtype=int)

    candidates = []

    for position, frame_index in enumerate(indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame_bgr = cap.read()

        if not ok:
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_path = output_dir / f"candidate_{position}.jpg"

        Image.fromarray(frame_rgb).save(image_path)

        with Image.fromarray(frame_rgb) as pil_image:
            processed = preprocess_image(pil_image).numpy()

        candidates.append({
            "position": position,
            "video_frame": int(frame_index),
            "path": image_path,
            "image": processed.astype(np.float32)
        })

    cap.release()

    if not candidates:
        raise RuntimeError("No video frames could be extracted.")

    return candidates, total_frames


def select_representatives(candidates, predictions, representative_count):
    classes = np.argmax(predictions, axis=1)
    confidences = np.max(predictions, axis=1)

    representative_count = min(
        representative_count,
        len(candidates)
    )

    selected = []

    for segment in range(representative_count):
        start = int(segment * len(candidates) / representative_count)
        end = int((segment + 1) * len(candidates) / representative_count)

        positions = list(range(start, max(start + 1, end)))
        positions = [p for p in positions if p < len(candidates)]

        if not positions:
            continue

        ranked = []

        for p in positions:
            stability = float(np.mean(classes[positions] == classes[p]))
            confidence = float(confidences[p])
            score = 0.70 * confidence + 0.30 * stability

            ranked.append((score, p, confidence, stability))

        ranked.sort(reverse=True)
        _, best_position, confidence, stability = ranked[0]

        selected.append({
            "candidate_index": best_position,
            "confidence": confidence,
            "stability": stability,
            "camera": CLASS_NAMES[int(classes[best_position])]
        })

    return selected


def normalize_map(importance):
    importance = np.nan_to_num(
        np.asarray(importance, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    maximum = float(np.max(importance))

    if maximum > 0:
        importance = importance / maximum

    return importance


def consistency_score(maps):
    normalized = [normalize_map(item).ravel() for item in maps]

    similarities = []

    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            a = normalized[i]
            b = normalized[j]
            denominator = np.linalg.norm(a) * np.linalg.norm(b)

            if denominator > 0:
                similarities.append(float(np.dot(a, b) / denominator))

    return float(np.mean(similarities)) if similarities else None


def main():
    parser = argparse.ArgumentParser(
        description="Compare sampled-frame SHAP with selective SHAP."
    )

    parser.add_argument("--video", required=True)
    parser.add_argument(
        "--model",
        default="results/models/mobile_10camera/fm-e00001.h5"
    )
    parser.add_argument("--max_frames", type=int, default=6)
    parser.add_argument("--representative_frames", type=int, default=3)
    parser.add_argument("--max_evals", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--random_trials", type=int, default=10)

    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if args.max_frames < 2:
        raise ValueError("--max_frames must be at least 2.")

    if args.representative_frames < 1:
        raise ValueError("--representative_frames must be positive.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = (
        Path("results/selective_shap_benchmarks")
        / f"{timestamp}_{video_path.stem}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    frame_dir = output_dir / "frames"
    explanation_dir = output_dir / "explanations"
    report_dir = output_dir / "faithfulness"

    frame_dir.mkdir()
    explanation_dir.mkdir()
    report_dir.mkdir()

    print("\n========== SELECTIVE SHAP BENCHMARK ==========")
    print("Video:", video_path)
    print("Output:", output_dir)
    print("Maximum sampled frames:", args.max_frames)
    print("Representative frames:", args.representative_frames)
    print("SHAP max evaluations:", args.max_evals)
    print("\nThis test explains sampled candidate frames,")
    print("not necessarily every frame in the original video.")

    candidates, original_frame_count = extract_candidates(
        video_path,
        frame_dir,
        args.max_frames
    )

    print("\nOriginal video frames:", original_frame_count)
    print("Successfully sampled:", len(candidates))

    print("\nLoading existing trained checkpoint...")
    model = load_model(model_path)

    # Predict all sampled candidates.
    prediction_start = time.perf_counter()

    predictions = []

    for item in candidates:
        prediction, _ = predict_image(model, item["image"])
        predictions.append(prediction)

    predictions = np.asarray(predictions)

    prediction_seconds = time.perf_counter() - prediction_start

    selected = select_representatives(
        candidates,
        predictions,
        args.representative_frames
    )

    selected_indices = {
        item["candidate_index"] for item in selected
    }

    print("\nSelected representative frames:")

    for item in selected:
        candidate = candidates[item["candidate_index"]]
        print(
            f"Frame {candidate['video_frame']}: "
            f"{item['camera']}, "
            f"confidence={item['confidence']:.4f}, "
            f"stability={item['stability']:.4f}"
        )

    shap_args = SimpleNamespace(
        max_evals=args.max_evals,
        batch_size=args.batch_size,
        random_trials=args.random_trials
    )

    records = []
    importance_maps = []

    print("\n========== EXPLAINING ALL SAMPLED FRAMES ==========")

    for index, candidate in enumerate(candidates):
        print(
            f"\nSHAP {index + 1}/{len(candidates)} "
            f"(video frame {candidate['video_frame']})"
        )

        explanation_path = (
            explanation_dir / f"shap_frame_{index + 1}.png"
        )

        started = time.perf_counter()

        shap_values = generate_shap(
            model,
            candidate["image"],
            shap_args,
            explanation_path
        )

        shap_seconds = time.perf_counter() - started

        importance = get_shap_importance_map(shap_values)
        importance_maps.append(importance)

        print("SHAP time:", round(shap_seconds, 3), "seconds")

        # Faithfulness is measured for each sampled frame.
        faithfulness = test_shap_faithfulness(
            model,
            candidate["image"],
            shap_values,
            int(np.argmax(predictions[index])),
            random_trials=args.random_trials
        )

        report_path = report_dir / f"faithfulness_{index + 1}.json"

        report_path.write_text(
            json.dumps(faithfulness, indent=4),
            encoding="utf-8"
        )

        records.append({
            "candidate_index": index,
            "video_frame": candidate["video_frame"],
            "prediction": CLASS_NAMES[int(np.argmax(predictions[index]))],
            "confidence": float(np.max(predictions[index])),
            "selected": index in selected_indices,
            "shap_seconds": shap_seconds,
            "faithfulness": faithfulness
        })

        del shap_values

    # Full sampled candidate set versus selected subset.
    all_times = [item["shap_seconds"] for item in records]

    selected_records = [
        item for item in records if item["selected"]
    ]

    baseline_seconds = float(sum(all_times))
    selective_seconds = float(
        sum(item["shap_seconds"] for item in selected_records)
    )

    time_saved = baseline_seconds - selective_seconds

    reduction_percent = (
        100.0 * time_saved / baseline_seconds
        if baseline_seconds > 0 else None
    )

    speedup = (
        baseline_seconds / selective_seconds
        if selective_seconds > 0 else None
    )

    all_consistency = consistency_score(importance_maps)

    selected_maps = [
        importance_maps[item["candidate_index"]]
        for item in selected
    ]

    selected_consistency = consistency_score(selected_maps)

    def mean_faithfulness(items):
        values = []

        for item in items:
            report = item.get("faithfulness", {})
            advantage = report.get("shap_advantage_over_random")

            if advantage is not None:
                values.append(float(advantage))

        return float(np.mean(values)) if values else None

    selected_faithfulness = mean_faithfulness(selected_records)
    all_faithfulness = mean_faithfulness(records)

    summary = {
        "video": video_path.name,
        "original_video_frames": original_frame_count,
        "sampled_candidate_frames": len(candidates),
        "representative_frames": len(selected),
        "sampling_note": (
            "The baseline is SHAP on every sampled candidate frame. "
            "It is not full-video SHAP unless every original video frame "
            "was successfully sampled."
        ),
        "prediction_seconds": prediction_seconds,
        "all_sampled_shap_seconds": baseline_seconds,
        "selective_shap_seconds": selective_seconds,
        "estimated_time_saved_seconds": time_saved,
        "estimated_time_reduction_percent": reduction_percent,
        "estimated_speedup": speedup,
        "all_sampled_explanation_consistency": all_consistency,
        "selected_explanation_consistency": selected_consistency,
        "all_sampled_mean_faithfulness_advantage": all_faithfulness,
        "selected_mean_faithfulness_advantage": selected_faithfulness,
        "selected_video_frame_numbers": [
            candidates[item["candidate_index"]]["video_frame"]
            for item in selected
        ],
        "frame_records": records,
        "notes": [
            "Timing comparison reuses per-frame SHAP timings from the same run.",
            "Selective time is the sum of SHAP times for selected frames.",
            "This is a sampled-candidate comparison, not automatically a full-video comparison.",
            "Faithfulness advantage is a perturbation metric, not forensic reliability.",
            "Confidence is not classification accuracy.",
            "Ground-truth labels are needed to measure camera identification accuracy."
        ]
    }

    summary_path = output_dir / "comparison_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    csv_path = output_dir / "frame_benchmark.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video_frame",
                "prediction",
                "confidence",
                "selected",
                "shap_seconds"
            ]
        )
        writer.writeheader()

        for item in records:
            writer.writerow({
                key: item[key]
                for key in [
                    "video_frame",
                    "prediction",
                    "confidence",
                    "selected",
                    "shap_seconds"
                ]
            })

    # Comparison graph.
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        ["All sampled frames", "Selected frames"],
        [baseline_seconds, selective_seconds]
    )

    ax.set_ylabel("SHAP explanation time (seconds)")
    ax.set_title("Sampled-frame SHAP versus selective SHAP")
    fig.tight_layout()

    graph_path = output_dir / "shap_runtime_comparison.png"
    fig.savefig(graph_path, dpi=160)
    plt.close(fig)

    print("\n========== BENCHMARK RESULTS ==========")
    print("Original frames:", original_frame_count)
    print("Sampled frames:", len(candidates))
    print("Selected frames:", len(selected))
    print("All sampled SHAP time:", round(baseline_seconds, 2), "seconds")
    print("Selected SHAP time:", round(selective_seconds, 2), "seconds")
    print("Estimated time reduction:", round(reduction_percent, 2), "%")
    print("Estimated speedup:", round(speedup, 2), "x")
    print("All sampled consistency:", all_consistency)
    print("Selected consistency:", selected_consistency)
    print("All sampled faithfulness advantage:", all_faithfulness)
    print("Selected faithfulness advantage:", selected_faithfulness)
    print("\nSaved results:", output_dir)

    del model


if __name__ == "__main__":
    main()
