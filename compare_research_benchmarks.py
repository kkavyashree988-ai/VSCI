import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parent
csv_path = root / "results" / "research_benchmarks.csv"
output_dir = root / "results" / "research_comparison"

output_dir.mkdir(parents=True, exist_ok=True)

if not csv_path.exists():
    raise SystemExit(
        "No benchmark file found. Run the application first."
    )

with open(csv_path, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise SystemExit("Benchmark CSV contains no runs.")

for row in rows:
    for field in [
        "explanation_seconds",
        "prediction_seconds",
        "selection_seconds",
        "measured_stage_total_seconds"
    ]:
        row[field] = float(row[field])

by_mode = defaultdict(list)

for row in rows:
    by_mode[row["mode"]].append(row)

summary = {}

for mode, mode_rows in by_mode.items():
    summary[mode] = {
        "runs": len(mode_rows),
        "mean_explanation_seconds": float(
            np.mean([r["explanation_seconds"] for r in mode_rows])
        ),
        "mean_total_seconds": float(
            np.mean([r["measured_stage_total_seconds"] for r in mode_rows])
        )
    }

# Pair runs by video name. These are only paired if both modes
# were actually run for the same video.
paired = defaultdict(dict)

for row in rows:
    paired[row["video"]][row["mode"]] = row

paired_results = []

for video, modes in paired.items():
    if "fast" in modes and "detailed" in modes:
        paired_results.append({
            "video": video,
            "fast_explanation_seconds": modes["fast"]["explanation_seconds"],
            "detailed_explanation_seconds": modes["detailed"]["explanation_seconds"],
            "explanation_speedup": (
                modes["detailed"]["explanation_seconds"]
                / max(modes["fast"]["explanation_seconds"], 1e-9)
            )
        })

report = {
    "runs": len(rows),
    "mode_summary": summary,
    "paired_video_comparisons": paired_results,
    "note": (
        "Compare fast and detailed modes on the same video and hardware. "
        "This script reports recorded measurements; it does not infer "
        "unmeasured accuracy or explanation quality."
    )
}

(output_dir / "comparison_summary.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

if summary:
    modes = list(summary.keys())
    values = [
        summary[m]["mean_explanation_seconds"]
        for m in modes
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(modes, values)
    plt.ylabel("Mean explanation time (seconds)")
    plt.xlabel("Explanation mode")
    plt.title("Grad-CAM and SHAP explanation runtime")
    plt.tight_layout()
    plt.savefig(output_dir / "runtime_comparison.png", dpi=160)
    plt.close()

print(json.dumps(report, indent=4))
print("\nComparison files saved to:", output_dir)
