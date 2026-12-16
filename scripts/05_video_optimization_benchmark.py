# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 2026

@author: Kyle D Dattoo
"""

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import cv2
import torch
import csv
import time
import statistics
import matplotlib.pyplot as plt
import numpy as np

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

MODEL_PATH = PROJECT_DIR / "yolo26n.pt"

VIDEO_PATHS = [
    PROJECT_DIR / "videos" / "people.mp4",
    PROJECT_DIR / "videos" / "people2.mp4"
]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "optimization"
    / RUN_ID
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE = 0.25
IMAGE_SIZE = 640

WARMUP_FRAMES = 20
BENCHMARK_FRAMES = 300

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

WINDOW_NAME = "YOLO26 - Optimization Benchmark"

# ==================================================
# 2. BENCHMARK CONFIGURATIONS
# ==================================================

CONFIGURATIONS = [
    {
        "name": "Baseline",
        "precision": 32,
        "preview": True,
        "encoding": True
    },
    {
        "name": "FP16",
        "precision": 16,
        "preview": True,
        "encoding": True
    },
    {
        "name": "No preview",
        "precision": 32,
        "preview": False,
        "encoding": True
    },
    {
        "name": "No encoding",
        "precision": 32,
        "preview": True,
        "encoding": False
    },
    {
        "name": "Analysis only",
        "precision": 32,
        "preview": False,
        "encoding": False
    },
    {
        "name": "Optimized analysis",
        "precision": 16,
        "preview": False,
        "encoding": False
    }
]

# ==================================================
# 3. VERIFY INPUTS
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

for video_path in VIDEO_PATHS:

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

print("=" * 65)
print("YOLO26 VIDEO OPTIMIZATION BENCHMARK")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("Experiments:", len(VIDEO_PATHS) * len(CONFIGURATIONS))
print("Output directory:", OUTPUT_DIR)

# ==================================================
# 4. BENCHMARK FUNCTION
# ==================================================

def benchmark_video(video_path, config):

    name = config["name"]
    precision = config["precision"]
    preview = config["preview"]
    encoding = config["encoding"]

    annotate = preview or encoding

    safe_name = name.lower().replace(" ", "_")

    experiment_dir = OUTPUT_DIR / video_path.stem
    experiment_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"VIDEO: {video_path.name}")
    print(f"CONFIGURATION: {name}")
    print("=" * 65)

    print(f"Precision: FP{precision}")
    print(f"Preview: {preview}")
    print(f"Encoding: {encoding}")
    print(f"Annotation: {annotate}")

    # Load a fresh model for every experiment.
    # This avoids reusing a predictor configured
    # for a different precision.

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(video_path))
    writer = None

    records = []
    elapsed = 0.0

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot open video.")

        source_fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if source_fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError("Invalid video metadata.")

        print(f"Resolution: {width} x {height}")
        print(f"Source FPS: {source_fps:.2f}")

        # Create output video if required.

        if encoding:

            output_video = (
                experiment_dir / f"{safe_name}.mp4"
            )

            writer = cv2.VideoWriter(
                str(output_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Cannot create output video.")

        # Calculate preview dimensions once.

        scale = min(
            DISPLAY_MAX_WIDTH / width,
            DISPLAY_MAX_HEIGHT / height,
            1.0
        )

        display_size = (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        )

        # ==========================================
        # 5. PROCESS VIDEO FRAMES
        # ==========================================

        for i in range(WARMUP_FRAMES + BENCHMARK_FRAMES):

            if i == WARMUP_FRAMES:

                torch.cuda.synchronize()

                torch.cuda.reset_peak_memory_stats(0)

                print("Warm-up complete.")

                benchmark_start = time.perf_counter()

            frame_start = time.perf_counter()

            success, frame = cap.read()

            if not success:
                break

            timestamp = i / source_fps

            # --------------------------------------
            # A. Person detection
            # --------------------------------------

            result = model.predict(
                source=frame,
                device=0,
                classes=[0],
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                quantize=precision,
                verbose=False
            )[0]

            person_count = len(result.boxes)

            inference_ms = result.speed["inference"]

            # --------------------------------------
            # B. Optional annotation
            # --------------------------------------

            if annotate:

                annotated_frame = result.plot()

                cv2.rectangle(
                    annotated_frame,
                    (10, 10),
                    (350, 110),
                    (0, 0, 0),
                    -1
                )

                cv2.putText(
                    annotated_frame,
                    f"People: {person_count}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Time: {timestamp:.2f} s",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            # --------------------------------------
            # C. Optional video encoding
            # --------------------------------------

            if encoding:

                writer.write(annotated_frame)

            # --------------------------------------
            # D. Optional live preview
            # --------------------------------------

            key = -1

            if preview:

                display_frame = cv2.resize(
                    annotated_frame,
                    display_size,
                    interpolation=cv2.INTER_AREA
                )

                cv2.imshow(
                    WINDOW_NAME,
                    display_frame
                )

                key = cv2.waitKey(1) & 0xFF

            # --------------------------------------
            # E. Synchronize and record timings
            # --------------------------------------

            torch.cuda.synchronize()

            total_ms = (
                time.perf_counter() - frame_start
            ) * 1000

            if i >= WARMUP_FRAMES:

                records.append({
                    "frame": i + 1,
                    "timestamp_seconds": timestamp,
                    "people_count": person_count,
                    "inference_ms": inference_ms,
                    "total_ms": total_ms
                })

            if key == ord("q"):

                raise KeyboardInterrupt(
                    "Benchmark cancelled by user."
                )

        if len(records) != BENCHMARK_FRAMES:

            raise RuntimeError(
                f"Expected {BENCHMARK_FRAMES} measured "
                f"frames, received {len(records)}."
            )

        elapsed = (
            time.perf_counter() - benchmark_start
        )

        peak_memory = (
            torch.cuda.max_memory_allocated(0)
            / 1024**2
        )

    finally:

        cap.release()

        if writer is not None:
            writer.release()

        if preview:
            cv2.destroyAllWindows()

    # ==============================================
    # 6. CALCULATE STATISTICS
    # ==============================================

    mean_frame_ms = statistics.mean(
        row["total_ms"] for row in records
    )

    mean_inference_ms = statistics.mean(
        row["inference_ms"] for row in records
    )

    actual_fps = len(records) / elapsed

    p95_frame_ms = float(
        np.percentile(
            [row["total_ms"] for row in records],
            95
        )
    )

    average_count = statistics.mean(
        row["people_count"] for row in records
    )

    summary = {
        "video": video_path.name,
        "configuration": name,
        "precision": precision,
        "preview": preview,
        "encoding": encoding,
        "annotation": annotate,
        "source_fps": source_fps,
        "frames": len(records),
        "elapsed_seconds": elapsed,
        "processing_fps": actual_fps,
        "mean_frame_ms": mean_frame_ms,
        "p95_frame_ms": p95_frame_ms,
        "mean_inference_ms": mean_inference_ms,
        "peak_gpu_memory_mib": peak_memory,
        "average_people_count": average_count,
        "relative_realtime_percent": (
            actual_fps / source_fps * 100
        )
    }

    print("\nBENCHMARK RESULTS")
    print("-" * 65)

    print(f"Measured frames: {len(records)}")
    print(f"Elapsed time: {elapsed:.2f} s")
    print(f"Processing FPS: {actual_fps:.2f}")
    print(f"Mean frame time: {mean_frame_ms:.2f} ms")
    print(f"P95 frame time: {p95_frame_ms:.2f} ms")
    print(f"Mean inference: {mean_inference_ms:.2f} ms")
    print(f"Peak allocated VRAM: {peak_memory:.2f} MiB")
    print(f"Average people count: {average_count:.3f}")

    print(
        f"Relative to real time: "
        f"{summary['relative_realtime_percent']:.2f}%"
    )

    # Save individual frame measurements.

    csv_path = experiment_dir / f"{safe_name}.csv"

    with open(csv_path, "w", newline="") as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        csv_writer.writeheader()
        csv_writer.writerows(records)

    return summary, records


# ==================================================
# 7. RUN ALL BENCHMARKS
# ==================================================

all_summaries = []
all_records = {}

experiment_number = 0
total_experiments = len(VIDEO_PATHS) * len(CONFIGURATIONS)

overall_start = time.perf_counter()

for video_path in VIDEO_PATHS:

    for config in CONFIGURATIONS:

        experiment_number += 1

        print(
            f"\nExperiment {experiment_number}"
            f"/{total_experiments}"
        )

        summary, records = benchmark_video(
            video_path,
            config
        )

        all_summaries.append(summary)

        all_records[
            (video_path.name, config["name"])
        ] = records

        # Release unused cached GPU allocations
        # between experiments.

        torch.cuda.empty_cache()

        # Save cumulative results after each experiment.

        summary_path = OUTPUT_DIR / "benchmark_summary.csv"

        with open(summary_path, "w", newline="") as file:

            csv_writer = csv.DictWriter(
                file,
                fieldnames=all_summaries[0].keys()
            )

            csv_writer.writeheader()
            csv_writer.writerows(all_summaries)


# ==================================================
# 8. COMPARE FP32 AND FP16 DETECTION COUNTS
# ==================================================

comparisons = []

for video_path in VIDEO_PATHS:

    for fp32_name, fp16_name in [
        ("Baseline", "FP16"),
        ("Analysis only", "Optimized analysis")
    ]:

        fp32_records = all_records[
            (video_path.name, fp32_name)
        ]

        fp16_records = all_records[
            (video_path.name, fp16_name)
        ]

        fp32_counts = np.array([
            row["people_count"]
            for row in fp32_records
        ])

        fp16_counts = np.array([
            row["people_count"]
            for row in fp16_records
        ])

        differences = fp16_counts - fp32_counts

        matching_frames = int(
            np.sum(differences == 0)
        )

        agreement = (
            matching_frames / len(differences) * 100
        )

        mean_absolute_difference = float(
            np.mean(np.abs(differences))
        )

        max_difference = int(
            np.max(np.abs(differences))
        )

        comparison = {
            "video": video_path.name,
            "fp32_configuration": fp32_name,
            "fp16_configuration": fp16_name,
            "compared_frames": len(differences),
            "matching_frames": matching_frames,
            "count_agreement_percent": agreement,
            "mean_absolute_count_difference":
                mean_absolute_difference,
            "maximum_absolute_count_difference":
                max_difference
        }

        comparisons.append(comparison)

        print("\n" + "=" * 65)
        print("FP32 VS FP16 COUNT COMPARISON")
        print("=" * 65)

        print(f"Video: {video_path.name}")
        print(f"Configurations: {fp32_name} vs {fp16_name}")
        print(f"Matching frames: {matching_frames}/{len(differences)}")
        print(f"Count agreement: {agreement:.2f}%")

        print(
            f"Mean absolute count difference: "
            f"{mean_absolute_difference:.4f}"
        )

        print(f"Maximum count difference: {max_difference}")

comparison_path = OUTPUT_DIR / "precision_comparison.csv"

with open(comparison_path, "w", newline="") as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=comparisons[0].keys()
    )

    csv_writer.writeheader()
    csv_writer.writerows(comparisons)


# ==================================================
# 9. PRINT OVERALL COMPARISON
# ==================================================

for video_path in VIDEO_PATHS:

    print("\n" + "=" * 75)
    print("FINAL COMPARISON:", video_path.name)
    print("=" * 75)

    video_results = [
        row for row in all_summaries
        if row["video"] == video_path.name
    ]

    baseline_fps = video_results[0]["processing_fps"]

    print(
        f"{'Configuration':22s}"
        f"{'FPS':>10s}"
        f"{'Frame ms':>12s}"
        f"{'Speedup':>12s}"
        f"{'Real time':>12s}"
    )

    for row in video_results:

        speedup = row["processing_fps"] / baseline_fps

        print(
            f"{row['configuration']:22s}"
            f"{row['processing_fps']:10.2f}"
            f"{row['mean_frame_ms']:12.2f}"
            f"{speedup:11.2f}x"
            f"{row['relative_realtime_percent']:11.1f}%"
        )


# ==================================================
# 10. VISUALIZE BENCHMARK RESULTS
# ==================================================

fig, axes = plt.subplots(
    2,
    len(VIDEO_PATHS),
    figsize=(16, 10),
    squeeze=False
)

for column, video_path in enumerate(VIDEO_PATHS):

    video_results = [
        row for row in all_summaries
        if row["video"] == video_path.name
    ]

    names = [
        row["configuration"]
        for row in video_results
    ]

    fps_values = [
        row["processing_fps"]
        for row in video_results
    ]

    inference_values = [
        row["mean_inference_ms"]
        for row in video_results
    ]

    source_fps = video_results[0]["source_fps"]

    # Processing FPS chart

    ax = axes[0, column]

    bars = ax.barh(names, fps_values)

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    ax.axvline(
        source_fps,
        linestyle="--",
        color="red",
        label=f"Real time: {source_fps:.2f} FPS"
    )

    ax.set_title(video_path.name)
    ax.set_xlabel("Processing FPS")
    ax.invert_yaxis()
    ax.legend()
    ax.margins(x=0.25)
    ax.grid(axis="x", alpha=0.3)

    # Inference time chart

    ax = axes[1, column]

    bars = ax.barh(names, inference_values)

    ax.bar_label(
        bars,
        fmt="%.2f ms",
        padding=3
    )

    ax.set_title("Neural network inference")
    ax.set_xlabel("Mean inference time (ms)")
    ax.invert_yaxis()
    ax.margins(x=0.25)
    ax.grid(axis="x", alpha=0.3)

fig.suptitle(
    "YOLO26 - Video Optimization Benchmark",
    fontsize=16
)

plt.tight_layout()

plot_path = OUTPUT_DIR / "optimization_benchmark.png"

fig.savefig(plot_path, dpi=150)

overall_elapsed = time.perf_counter() - overall_start

print("\n" + "=" * 65)
print("OPTIMIZATION BENCHMARK COMPLETE")
print("=" * 65)

print(f"Total experiments: {len(all_summaries)}")
print(f"Total elapsed time: {overall_elapsed:.2f} s")
print(f"Summary CSV: {summary_path}")
print(f"Precision comparison: {comparison_path}")
print(f"Benchmark plot: {plot_path}")
print(f"All results saved to: {OUTPUT_DIR}")

plt.show()
