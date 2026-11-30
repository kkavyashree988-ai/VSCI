import csv
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def safe_name(value):
    value = Path(str(value)).stem
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value)
    return value[:80] or "video"


def save_research_run(
    project_dir,
    video_name,
    mode,
    representative_frames,
    explanation_results,
    temporary_directory,
    timings,
    prediction_results
):
    project_dir = Path(project_dir)
    temp_dir = Path(temporary_directory)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{timestamp}_{safe_name(video_name)}_{mode}"

    output_dir = (
        project_dir / "results" / "research_runs" / run_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_dir = output_dir / "frames"
    explanation_dir = output_dir / "explanations"
    report_dir = output_dir / "reports"

    frame_dir.mkdir(exist_ok=True)
    explanation_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)

    stability_values = []
    confidence_values = []
    selected_predictions = []
    importance_maps = []

    frame_records = []

    for item in explanation_results:
        position = item["position"]

        frame_file = frame_dir / f"frame_{position}.jpg"
        explanation_file = (
            explanation_dir / f"explanation_{position}.png"
        )

        frame_file.write_bytes(item["frame_image"])
        explanation_file.write_bytes(item["explanation_image"])

        stability = float(item["stability"])
        confidence = float(item["confidence"])

        stability_values.append(stability)
        confidence_values.append(confidence)
        selected_predictions.append(item["prediction"])

        report = item.get("faithfulness")

        if report is not None:
            report_file = (
                report_dir / f"faithfulness_{position}.json"
            )
            report_file.write_text(
                json.dumps(report, indent=4),
                encoding="utf-8"
            )

        importance_file = (
            temp_dir / f"explanation_frame_{position}_importance.npy"
        )

        if mode == "detailed" and importance_file.exists():
            importance_map = np.load(importance_file)
            importance_maps.append(importance_map.astype(np.float32))

        frame_records.append({
            "position": position,
            "video_frame": int(item["frame_number"]),
            "camera": item["camera"],
            "explained_prediction": item["prediction"],
            "confidence": confidence,
            "temporal_stability": stability,
            "faithfulness": report
        })

    # ------------------------------------------------------
    # PREDICTION STABILITY
    # ------------------------------------------------------

    if stability_values:
        mean_temporal_stability = float(np.mean(stability_values))
    else:
        mean_temporal_stability = None

    if selected_predictions:
        most_common_prediction = max(
            set(selected_predictions),
            key=selected_predictions.count
        )

        selected_frame_agreement = float(
            np.mean([
                prediction == most_common_prediction
                for prediction in selected_predictions
            ])
        )
    else:
        most_common_prediction = None
        selected_frame_agreement = None

    # ------------------------------------------------------
    # AGGREGATE NUMERICAL SHAP IMPORTANCE MAPS
    # ------------------------------------------------------

    aggregation_result = None

    if importance_maps:
        target_shape = importance_maps[0].shape

        normalized_maps = []

        for importance in importance_maps:
            if importance.shape != target_shape:
                importance = cv2.resize(
                    importance,
                    (target_shape[1], target_shape[0]),
                    interpolation=cv2.INTER_LINEAR
                )

            importance = np.nan_to_num(
                importance,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            maximum = float(np.max(importance))

            if maximum > 0:
                importance = importance / maximum

            normalized_maps.append(importance)

        aggregate_map = np.mean(
            np.stack(normalized_maps),
            axis=0
        )

        np.save(
            output_dir / "aggregate_shap_importance.npy",
            aggregate_map
        )

        aggregate_normalized = aggregate_map.copy()

        maximum = float(np.max(aggregate_normalized))

        if maximum > 0:
            aggregate_normalized /= maximum

        heatmap = np.uint8(
            np.clip(aggregate_normalized * 255, 0, 255)
        )

        colored_heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        cv2.imwrite(
            str(output_dir / "aggregate_shap_heatmap.png"),
            colored_heatmap
        )

        # Pairwise cosine similarity between normalized maps.
        similarities = []

        flattened = [
            item.flatten().astype(np.float64)
            for item in normalized_maps
        ]

        for first in range(len(flattened)):
            for second in range(first + 1, len(flattened)):
                a = flattened[first]
                b = flattened[second]

                denominator = (
                    np.linalg.norm(a) * np.linalg.norm(b)
                )

                if denominator > 0:
                    similarities.append(
                        float(np.dot(a, b) / denominator)
                    )

        explanation_consistency = (
            float(np.mean(similarities))
            if similarities else None
        )

        aggregation_result = {
            "number_of_shap_maps": len(normalized_maps),
            "aggregation_method": (
                "Mean of individually max-normalized SHAP "
                "importance maps"
            ),
            "pairwise_cosine_similarity_mean": explanation_consistency,
            "aggregate_map_file": "aggregate_shap_heatmap.png",
            "aggregate_array_file": "aggregate_shap_importance.npy"
        }

    # ------------------------------------------------------
    # BENCHMARK DATA
    # ------------------------------------------------------

    prediction_time = float(timings.get("prediction", 0))
    selection_time = float(timings.get("selection", 0))
    explanation_time = float(timings.get("explanation", 0))

    total_time = (
        prediction_time + selection_time + explanation_time
    )

    benchmark = {
        "timestamp": timestamp,
        "video": Path(video_name).name,
        "mode": mode,
        "representative_frames": len(explanation_results),
        "prediction_seconds": prediction_time,
        "selection_seconds": selection_time,
        "explanation_seconds": explanation_time,
        "measured_stage_total_seconds": total_time,
        "mean_selected_frame_confidence": (
            float(np.mean(confidence_values))
            if confidence_values else None
        ),
        "mean_temporal_stability": mean_temporal_stability,
        "selected_frame_prediction_agreement": selected_frame_agreement,
        "majority_camera": prediction_results.get("majority_camera"),
        "average_camera": prediction_results.get("average_camera")
    }

    with open(
        output_dir / "benchmark.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(benchmark, file, indent=4)

    benchmark_file = (
        project_dir / "results" / "research_benchmarks.csv"
    )
    benchmark_file.parent.mkdir(parents=True, exist_ok=True)

    write_header = not benchmark_file.exists()

    with open(
        benchmark_file,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(benchmark.keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerow(benchmark)

    summary = {
        "video": Path(video_name).name,
        "mode": mode,
        "benchmark": benchmark,
        "mean_temporal_stability": mean_temporal_stability,
        "selected_frame_prediction_agreement": selected_frame_agreement,
        "most_common_selected_prediction": most_common_prediction,
        "explanation_consistency": aggregation_result,
        "frames": frame_records,
        "notes": [
            "Confidence and temporal stability are not accuracy.",
            "Ground-truth video labels are required to calculate accuracy.",
            "Explanation consistency is pairwise cosine similarity "
            "between normalized SHAP importance maps.",
            "Faithfulness results are perturbation-based and do not "
            "prove forensic reliability."
        ]
    }

    with open(
        output_dir / "research_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    return output_dir, summary
