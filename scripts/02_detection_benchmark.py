# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 2026

@author: Kyle D Dattoo
"""

from pathlib import Path
from ultralytics import YOLO
import torch
import csv
import statistics
import matplotlib.pyplot as plt

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

MODEL_PATH = PROJECT_DIR / "yolo26n.pt"
IMAGE_PATH = PROJECT_DIR / "images" / "bus.jpg"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WARMUP_RUNS = 3
BENCHMARK_RUNS = 10

CONFIDENCE_THRESHOLDS = [
    0.10, 0.25, 0.50, 0.67, 0.75, 0.85, 0.90
]

IMAGE_SIZES = [320, 640, 960, 1280]

# ==================================================
# 2. VERIFY GPU AND LOAD MODEL
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

print("GPU:", torch.cuda.get_device_name(0))

model = YOLO(str(MODEL_PATH))

# ==================================================
# 3. BENCHMARK FUNCTION
# ==================================================

def benchmark(confidence, image_size):

    parameters = {
        "source": str(IMAGE_PATH),
        "device": 0,
        "classes": [0],
        "conf": confidence,
        "imgsz": image_size,
        "quantize": 32,
        "verbose": False
    }

    # Warm up the model
    for _ in range(WARMUP_RUNS):
        model.predict(**parameters)

    torch.cuda.synchronize()

    # Reset peak GPU memory statistics
    torch.cuda.reset_peak_memory_stats(0)

    preprocess_times = []
    inference_times = []
    postprocess_times = []
    person_counts = []
    confidence_scores = []

    # Perform measured runs
    for _ in range(BENCHMARK_RUNS):

        result = model.predict(**parameters)[0]

        torch.cuda.synchronize()

        preprocess_times.append(
            result.speed["preprocess"]
        )

        inference_times.append(
            result.speed["inference"]
        )

        postprocess_times.append(
            result.speed["postprocess"]
        )

        person_counts.append(len(result.boxes))

        confidence_scores.extend(
            result.boxes.conf.cpu().tolist()
        )

    # Calculate average measurements
    preprocess_ms = statistics.mean(preprocess_times)
    inference_ms = statistics.mean(inference_times)
    postprocess_ms = statistics.mean(postprocess_times)

    total_ms = (
        preprocess_ms
        + inference_ms
        + postprocess_ms
    )

    average_confidence = (
        statistics.mean(confidence_scores)
        if confidence_scores else 0.0
    )

    peak_memory_mib = (
        torch.cuda.max_memory_allocated(0) / 1024**2
    )

    return {
        "confidence_threshold": confidence,
        "image_size": image_size,
        "people_detected": statistics.mean(person_counts),
        "average_confidence": average_confidence,
        "preprocess_ms": preprocess_ms,
        "inference_ms": inference_ms,
        "postprocess_ms": postprocess_ms,
        "total_ms": total_ms,
        "estimated_fps": 1000 / total_ms,
        "peak_memory_mib": peak_memory_mib
    }


# ==================================================
# 4. PRINT BENCHMARK RESULTS
# ==================================================

def print_result(result):

    print(
        f"Conf: {result['confidence_threshold']:.2f} | "
        f"Size: {result['image_size']:4d} | "
        f"People: {result['people_detected']:4.1f} | "
        f"Inference: {result['inference_ms']:6.2f} ms | "
        f"Total: {result['total_ms']:6.2f} ms | "
        f"FPS: {result['estimated_fps']:6.1f} | "
        f"VRAM: {result['peak_memory_mib']:7.1f} MiB"
    )


# ==================================================
# 5. EXPERIMENT A: CONFIDENCE THRESHOLD
# ==================================================

print("\n" + "=" * 70)
print("EXPERIMENT A: CONFIDENCE THRESHOLD")
print("=" * 70)

confidence_results = []

for confidence in CONFIDENCE_THRESHOLDS:

    result = benchmark(confidence, 640)

    confidence_results.append(result)
    print_result(result)


# ==================================================
# 6. EXPERIMENT B: INFERENCE RESOLUTION
# ==================================================

print("\n" + "=" * 70)
print("EXPERIMENT B: INFERENCE RESOLUTION")
print("=" * 70)

resolution_results = []

for image_size in IMAGE_SIZES:

    result = benchmark(0.25, image_size)

    resolution_results.append(result)
    print_result(result)


# ==================================================
# 7. SAVE RESULTS AS CSV
# ==================================================

csv_path = OUTPUT_DIR / "benchmark_results.csv"

all_results = [
    {"experiment": "confidence", **r}
    for r in confidence_results
] + [
    {"experiment": "resolution", **r}
    for r in resolution_results
]

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(all_results)

print(f"\nResults saved to: {csv_path}")


# ==================================================
# 8. VISUALIZE RESULTS
# ==================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Confidence vs detection count
axes[0, 0].plot(
    [r["confidence_threshold"] for r in confidence_results],
    [r["people_detected"] for r in confidence_results],
    marker="o"
)

axes[0, 0].set_title("Confidence vs People Detected")
axes[0, 0].set_xlabel("Confidence Threshold")
axes[0, 0].set_ylabel("People Detected")

# Resolution vs detection count
axes[0, 1].plot(
    [r["image_size"] for r in resolution_results],
    [r["people_detected"] for r in resolution_results],
    marker="o"
)

axes[0, 1].set_title("Resolution vs People Detected")
axes[0, 1].set_xlabel("Inference Resolution")
axes[0, 1].set_ylabel("People Detected")

# Resolution vs processing speed
axes[1, 0].plot(
    [r["image_size"] for r in resolution_results],
    [r["estimated_fps"] for r in resolution_results],
    marker="o"
)

axes[1, 0].set_title("Resolution vs Estimated FPS")
axes[1, 0].set_xlabel("Inference Resolution")
axes[1, 0].set_ylabel("Estimated FPS")

# Resolution vs GPU memory
axes[1, 1].plot(
    [r["image_size"] for r in resolution_results],
    [r["peak_memory_mib"] for r in resolution_results],
    marker="o"
)

axes[1, 1].set_title("Resolution vs Peak GPU Memory")
axes[1, 1].set_xlabel("Inference Resolution")
axes[1, 1].set_ylabel("Allocated Memory (MiB)")

for ax in axes.flat:
    ax.grid(True, alpha=0.3)

fig.suptitle("YOLO26 Detection Benchmark", fontsize=16)

plt.tight_layout()

plot_path = OUTPUT_DIR / "benchmark_plots.png"

fig.savefig(plot_path, dpi=150)

print(f"Plots saved to: {plot_path}")

plt.show()

print("\nBENCHMARK COMPLETE")
