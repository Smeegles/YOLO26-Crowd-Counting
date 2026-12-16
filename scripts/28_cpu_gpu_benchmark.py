# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 2026

@author: Kyle D Dattoo
"""

# ================================================================
# SCRIPT 28 - CONTROLLED CPU/GPU PERFORMANCE BENCHMARK
# ================================================================

import argparse
import hashlib
import json
import subprocess
import threading
import time

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil
import torch
import ultralytics

from ultralytics import YOLO


# ================================================================
# 1. EXPERIMENT SETTINGS
# ================================================================

PROJECT_ROOT = Path(r"C:\Dev\Projects\YOLO26")
DATA_ROOT = Path(r"D:\YOLO26")

EVALUATION_ROOT = DATA_ROOT / "runs" / "evaluation"

MODEL_VERIFICATION_FILE = (
    EVALUATION_ROOT
    / "model_verification"
    / "model_verification_summary.json"
)

SEQUENCE_DIRECTORY = (
    DATA_ROOT
    / "datasets"
    / "raw"
    / "MOT20"
    / "MOT20"
    / "train"
    / "MOT20-03"
    / "img1"
)

GROUND_TRUTH_FILE = (
    EVALUATION_ROOT
    / "mot20"
    / "ground_truth_verification"
    / "frame_occupancy.csv"
)

OUTPUT_ROOT = EVALUATION_ROOT / "hardware_benchmark"

MODEL_NAMES = [
    "pretrained_nano",
    "custom_nano",
    "pretrained_small",
    "custom_small",
    "pretrained_medium",
    "custom_medium",
]

IMAGE_SIZE = 640
CONFIDENCE = 0.25
MAX_DETECTIONS = 500

CPU_THREADS = 16
WARMUP_FRAMES = 20
MEASURED_FRAMES = 300
REPETITIONS = 3

SOURCE_FPS = 25
COOLDOWN_SECONDS = 15
RESOURCE_INTERVAL = 0.5

GPU_WARNING_TEMPERATURE = 85


# ================================================================
# 2. GENERAL UTILITIES
# ================================================================

def save_json(file_path, data):
    """Save structured experiment information."""

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)


def calculate_sha256(file_path):
    """Calculate a file's SHA256 fingerprint."""

    file_hash = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            file_hash.update(block)

    return file_hash.hexdigest()


def synchronize_device(device):
    """Wait for GPU operations to finish before timing."""

    if device != "cpu":
        torch.cuda.synchronize()


def find_model_records(data):
    """Locate model records in the verification summary."""

    records = []

    if isinstance(data, dict):

        if "model_path" in data:
            records.append(data)

        for value in data.values():
            if isinstance(value, (dict, list)):
                records.extend(find_model_records(value))

    elif isinstance(data, list):

        for item in data:
            records.extend(find_model_records(item))

    return records


# ================================================================
# 3. LOAD VERIFIED MODEL PATHS
# ================================================================

def load_model_paths():
    """Reuse the model paths from Script 23."""

    with MODEL_VERIFICATION_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        verification_data = json.load(file)

    model_records = find_model_records(verification_data)

    model_paths = {}

    for record in model_records:

        model_name = record.get("model")

        if model_name not in MODEL_NAMES:
            model_name = record.get("model_name")

        if model_name in MODEL_NAMES:

            model_path = Path(record["model_path"])

            if not model_path.is_file():
                raise FileNotFoundError(model_path)

            model_paths[model_name] = model_path

    missing_models = [
        name
        for name in MODEL_NAMES
        if name not in model_paths
    ]

    if missing_models:
        raise RuntimeError(
            f"Missing verified model paths: {missing_models}"
        )

    return model_paths


# ================================================================
# 4. PRELOAD BENCHMARK IMAGES
# ================================================================

def load_benchmark_images(frame_count):
    """Load identical annotated images into system RAM."""

    ground_truth = pd.read_csv(GROUND_TRUTH_FILE)

    sequence_ground_truth = ground_truth[
        ground_truth["sequence"] == "MOT20-03"
    ].copy()

    sequence_ground_truth = sequence_ground_truth.set_index(
        "frame",
        verify_integrity=True,
    )

    images = []
    manifest = []

    for frame_number in range(1, frame_count + 1):

        image_path = (
            SEQUENCE_DIRECTORY
            / f"{frame_number:06d}.jpg"
        )

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
            | cv2.IMREAD_IGNORE_ORIENTATION,
        )

        if image is None:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        if image.shape != (880, 1173, 3):
            raise RuntimeError(
                f"Unexpected image shape: {image.shape}"
            )

        ground_truth_count = int(
            sequence_ground_truth.loc[
                frame_number,
                "ground_truth_count",
            ]
        )

        images.append(image)

        manifest.append({
            "frame": frame_number,
            "image_path": str(image_path),
            "image_sha256": calculate_sha256(image_path),
            "ground_truth_count": ground_truth_count,
            "width": image.shape[1],
            "height": image.shape[0],
        })

    manifest_table = pd.DataFrame(manifest)

    image_memory_gib = sum(
        image.nbytes for image in images
    ) / 2**30

    print(f"Preloaded images: {len(images)}")
    print(f"Image memory: {image_memory_gib:.3f} GiB")

    return images, manifest_table


# ================================================================
# 5. DEFINE BENCHMARK CONFIGURATIONS
# ================================================================

def create_configurations():
    """Create the ten planned benchmark configurations."""

    configurations = []

    for model_name in MODEL_NAMES:

        configurations.append({
            "name": f"{model_name}_gpu_fp32",
            "model": model_name,
            "device": "0",
            "precision": 32,
        })

    for model_name in [
        "pretrained_nano",
        "custom_nano",
    ]:

        configurations.append({
            "name": f"{model_name}_cpu_fp32",
            "model": model_name,
            "device": "cpu",
            "precision": 32,
        })

        configurations.append({
            "name": f"{model_name}_gpu_fp16",
            "model": model_name,
            "device": "0",
            "precision": 16,
        })

    return configurations


# ================================================================
# 6. RESOURCE MONITORING
# ================================================================

def read_gpu_resources():
    """Read GPU utilization, memory, temperature and power."""

    command = [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=utilization.gpu,memory.used,"
        "temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        values = [
            float(value.strip())
            for value in result.stdout.strip().split(",")
        ]

        if len(values) != 4:
            raise ValueError("Unexpected GPU response")

        return values

    except (
        subprocess.SubprocessError,
        ValueError,
        OSError,
    ):

        return [np.nan] * 4


def monitor_resources(stop_event, samples, start_time):
    """Collect resource measurements during inference."""

    process = psutil.Process()

    psutil.cpu_percent(interval=None)
    process.cpu_percent(interval=None)

    warning_printed = False

    while not stop_event.is_set():

        sample_time = time.perf_counter()

        memory = psutil.virtual_memory()

        cpu_utilization = psutil.cpu_percent(interval=None)

        process_cpu = (
            process.cpu_percent(interval=None)
            / psutil.cpu_count(logical=True)
        )

        gpu_values = read_gpu_resources()

        gpu_utilization = gpu_values[0]
        gpu_memory = gpu_values[1]
        gpu_temperature = gpu_values[2]
        gpu_power = gpu_values[3]

        samples.append({
            "elapsed_seconds": sample_time - start_time,
            "gpu_query_seconds": (
                time.perf_counter() - sample_time
            ),
            "cpu_utilization_percent": cpu_utilization,
            "process_cpu_percent": process_cpu,
            "ram_used_gib": memory.used / 2**30,
            "ram_utilization_percent": memory.percent,
            "process_ram_gib": (
                process.memory_info().rss / 2**30
            ),
            "gpu_utilization_percent": gpu_utilization,
            "gpu_memory_used_mib": gpu_memory,
            "gpu_temperature_c": gpu_temperature,
            "gpu_power_w": gpu_power,
        })

        if (
            gpu_temperature >= GPU_WARNING_TEMPERATURE
            and not warning_printed
        ):

            print(
                f"\nWARNING: GPU temperature "
                f"{gpu_temperature:.1f} C"
            )

            warning_printed = True

        stop_event.wait(RESOURCE_INTERVAL)


# ================================================================
# 7. RESOURCE SUMMARY AND ENERGY ESTIMATION
# ================================================================

def summarize_resources(resource_table, elapsed_seconds):
    """Summarize recorded resource measurements."""

    summary = {}

    resource_columns = [
        "cpu_utilization_percent",
        "process_cpu_percent",
        "ram_used_gib",
        "ram_utilization_percent",
        "process_ram_gib",
        "gpu_utilization_percent",
        "gpu_memory_used_mib",
        "gpu_temperature_c",
        "gpu_power_w",
    ]

    # The first CPU sample may represent a very short interval.

    for column in resource_columns:

        values = resource_table[column].dropna()

        if column in [
            "cpu_utilization_percent",
            "process_cpu_percent",
        ]:
            values = resource_table[column].iloc[1:].dropna()

        if len(values) == 0:

            summary[f"mean_{column}"] = None
            summary[f"peak_{column}"] = None

        else:

            summary[f"mean_{column}"] = float(values.mean())
            summary[f"peak_{column}"] = float(values.max())

    # Integrate GPU power only between consecutive valid samples.

    energy_joules = 0.0
    covered_seconds = 0.0

    for index in range(1, len(resource_table)):

        previous = resource_table.iloc[index - 1]
        current = resource_table.iloc[index]

        previous_power = previous["gpu_power_w"]
        current_power = current["gpu_power_w"]

        if not (
            np.isfinite(previous_power)
            and np.isfinite(current_power)
        ):
            continue

        duration = (
            current["elapsed_seconds"]
            - previous["elapsed_seconds"]
        )

        if duration <= 0:
            continue

        average_power = (
            previous_power + current_power
        ) / 2

        energy_joules += average_power * duration
        covered_seconds += duration

    summary["resource_samples"] = len(resource_table)

    summary["valid_gpu_power_samples"] = int(
        resource_table["gpu_power_w"].notna().sum()
    )

    summary["energy_coverage_seconds"] = covered_seconds

    summary["energy_coverage_percent"] = (
        covered_seconds / elapsed_seconds * 100
    )

    if covered_seconds > 0:

        summary["sampled_gpu_energy_wh"] = (
            energy_joules / 3600
        )

        # Estimate energy across the complete measured interval.

        average_sampled_power = (
            energy_joules / covered_seconds
        )

        estimated_energy = (
            average_sampled_power * elapsed_seconds
        )

        summary["estimated_gpu_energy_wh"] = (
            estimated_energy / 3600
        )

        summary["estimated_gpu_energy_joules"] = (
            estimated_energy
        )

    else:

        summary["sampled_gpu_energy_wh"] = None
        summary["estimated_gpu_energy_wh"] = None
        summary["estimated_gpu_energy_joules"] = None

    return summary


# ================================================================
# 8. MODEL PREDICTION
# ================================================================

def predict_people(model, image, configuration):
    """Run one prediction using fixed counting settings."""

    results = model.predict(
        source=image,
        device=configuration["device"],
        imgsz=IMAGE_SIZE,
        quantize=configuration["precision"],
        classes=[0],
        conf=CONFIDENCE,
        max_det=MAX_DETECTIONS,
        batch=1,
        rect=False,
        augment=False,
        verbose=False,
        save=False,
        mode="predict",
    )

    return results[0]


def verify_backend(model, result, configuration):
    """Verify the actual inference device and precision."""

    backend = model.predictor.model

    actual_device = torch.device(backend.device)

    expected_device = (
        "cpu"
        if configuration["device"] == "cpu"
        else "cuda"
    )

    expected_fp16 = configuration["precision"] == 16

    if actual_device.type != expected_device:
        raise RuntimeError("Incorrect inference device")

    if bool(backend.fp16) != expected_fp16:
        raise RuntimeError("Incorrect inference precision")

    if result.boxes.data.device.type != expected_device:
        raise RuntimeError("Incorrect prediction tensor device")

    return {
        "actual_device": str(actual_device),
        "backend_fp16": bool(backend.fp16),
        "prediction_dtype": str(result.boxes.data.dtype),
        "cpu_intraop_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
    }


# ================================================================
# 9. EXECUTE ONE BENCHMARK RUN
# ================================================================

def run_benchmark(
    configuration,
    repetition,
    model_path,
    images,
    manifest,
    output_directory,
):

    run_directory = (
        output_directory
        / configuration["name"]
        / f"repetition_{repetition:02d}"
    )

    run_directory.mkdir(parents=True, exist_ok=False)

    device = configuration["device"]

    print("\n" + "=" * 65)
    print(f"CONFIGURATION: {configuration['name']}")
    print(f"REPETITION: {repetition}")
    print("=" * 65)

    model = YOLO(str(model_path))

    # Warm up the model before collecting measurements.

    print(f"Warming up: {WARMUP_FRAMES} predictions")

    for warmup_index in range(WARMUP_FRAMES):

        image_index = warmup_index % len(images)

        warmup_result = predict_people(
            model,
            images[image_index],
            configuration,
        )

    synchronize_device(device)

    backend_information = verify_backend(
        model,
        warmup_result,
        configuration,
    )

    print(f"Backend: {backend_information}")

    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()

    frame_records = []
    resource_samples = []

    stop_event = threading.Event()

    start_time = time.perf_counter()

    monitor_thread = threading.Thread(
        target=monitor_resources,
        args=(
            stop_event,
            resource_samples,
            start_time,
        ),
        daemon=True,
    )

    monitor_thread.start()

    try:

        for image_index, image in enumerate(images):

            synchronize_device(device)

            frame_start = time.perf_counter()

            result = predict_people(
                model,
                image,
                configuration,
            )

            predicted_count = len(result.boxes)

            synchronize_device(device)

            frame_end = time.perf_counter()

            ground_truth_count = int(
                manifest.iloc[image_index][
                    "ground_truth_count"
                ]
            )

            counting_error = (
                predicted_count - ground_truth_count
            )

            frame_records.append({
                "frame": image_index + 1,
                "ground_truth_count": ground_truth_count,
                "predicted_count": predicted_count,
                "counting_error": counting_error,
                "absolute_error": abs(counting_error),
                "latency_ms": (
                    frame_end - frame_start
                ) * 1000,
                "inference_ms": float(
                    result.speed["inference"]
                ),
            })

            if (
                (image_index + 1) % 100 == 0
                or image_index + 1 == len(images)
            ):

                print(
                    f"Processed {image_index + 1}"
                    f"/{len(images)} frames"
                )

    finally:

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

        stop_event.set()
        monitor_thread.join()

    frame_table = pd.DataFrame(frame_records)

    resource_table = pd.DataFrame(resource_samples)

    if resource_table.empty:
        raise RuntimeError("No resource samples recorded")

    resource_table = resource_table[
        resource_table["elapsed_seconds"] <= elapsed_seconds
    ].copy()

    if resource_table.empty:
        raise RuntimeError("No in-window resource samples")

    frame_table.to_csv(
        run_directory / "frame_results.csv",
        index=False,
    )

    resource_table.to_csv(
        run_directory / "resources.csv",
        index=False,
    )

    # Calculate counting and latency statistics.

    errors = frame_table["counting_error"].to_numpy()

    latencies = frame_table["latency_ms"].to_numpy()

    frame_count = len(frame_table)

    processing_fps = frame_count / elapsed_seconds

    summary = {
        "configuration": configuration["name"],
        "model": configuration["model"],
        "device": device,
        "precision": configuration["precision"],
        "repetition": repetition,
        "frames": frame_count,
        "elapsed_seconds": elapsed_seconds,
        "processing_fps": processing_fps,
        "realtime_percent": (
            processing_fps / SOURCE_FPS * 100
        ),
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "mean_inference_ms": float(
            frame_table["inference_ms"].mean()
        ),
        "counting_mae": float(np.mean(np.abs(errors))),
        "counting_rmse": float(
            np.sqrt(np.mean(errors**2))
        ),
        "counting_bias": float(np.mean(errors)),
        "exact_count_accuracy_percent": float(
            np.mean(errors == 0) * 100
        ),
        "frames_at_detection_limit": int(
            (
                frame_table["predicted_count"]
                == MAX_DETECTIONS
            ).sum()
        ),
    }

    summary.update(backend_information)

    summary.update(
        summarize_resources(
            resource_table,
            elapsed_seconds,
        )
    )

    if device != "cpu":

        summary["peak_allocated_vram_mib"] = (
            torch.cuda.max_memory_allocated() / 2**20
        )

    else:

        summary["peak_allocated_vram_mib"] = None

    estimated_energy = summary[
        "estimated_gpu_energy_joules"
    ]

    if estimated_energy is not None:

        summary["estimated_gpu_joules_per_frame"] = (
            estimated_energy / frame_count
        )

    else:

        summary["estimated_gpu_joules_per_frame"] = None

    # Verify completed measurements.

    checks = {
        "all_frames_processed": (
            frame_count == len(images)
        ),
        "correct_frame_order": np.array_equal(
            frame_table["frame"].to_numpy(),
            np.arange(1, len(images) + 1),
        ),
        "ground_truth_matches_manifest": np.array_equal(
            frame_table["ground_truth_count"].to_numpy(),
            manifest["ground_truth_count"].to_numpy(),
        ),
        "valid_prediction_counts": bool(
            frame_table["predicted_count"].between(
                0,
                MAX_DETECTIONS,
            ).all()
        ),
        "finite_positive_latencies": bool(
            np.isfinite(latencies).all()
            and (latencies > 0).all()
        ),
        "resource_samples_present": (
            len(resource_table) > 0
        ),
        "backend_verified": True,
        "counting_metrics_consistent": (
            summary["counting_rmse"]
            >= summary["counting_mae"] - 1e-9
        ),
    }

    checks = {
        name: bool(value)
        for name, value in checks.items()
    }

    summary["checks"] = checks

    summary["checks_passed"] = sum(checks.values())

    summary["checks_total"] = len(checks)

    summary["successful"] = all(checks.values())

    save_json(
        run_directory / "run_summary.json",
        summary,
    )

    print(f"Processing FPS: {processing_fps:.3f}")

    print(
        f"P95 latency: "
        f"{summary['p95_latency_ms']:.3f} ms"
    )

    print(
        f"Counting MAE: "
        f"{summary['counting_mae']:.3f}"
    )

    print(
        f"Checks: {summary['checks_passed']}"
        f"/{summary['checks_total']}"
    )

    if not summary["successful"]:
        raise RuntimeError("Benchmark verification failed")

    del result
    del warmup_result
    del model

    if device != "cpu":
        torch.cuda.empty_cache()

    return summary


# ================================================================
# 10. CONSOLIDATE REPEATED BENCHMARKS
# ================================================================

def save_comparison(summaries, output_directory):
    """Save individual runs and aggregate statistics."""

    run_table = pd.DataFrame(summaries)

    run_table.drop(
        columns=["checks"],
        errors="ignore",
    ).to_csv(
        output_directory / "benchmark_runs.csv",
        index=False,
    )

    comparison_records = []

    metrics = [
        "processing_fps",
        "realtime_percent",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "mean_inference_ms",
        "counting_mae",
        "counting_rmse",
        "counting_bias",
        "mean_cpu_utilization_percent",
        "mean_process_cpu_percent",
        "mean_ram_used_gib",
        "peak_process_ram_gib",
        "mean_gpu_utilization_percent",
        "peak_gpu_memory_used_mib",
        "peak_allocated_vram_mib",
        "peak_gpu_temperature_c",
        "mean_gpu_power_w",
        "estimated_gpu_energy_wh",
        "estimated_gpu_joules_per_frame",
        "energy_coverage_percent",
    ]

    for configuration_name, group in run_table.groupby(
        "configuration",
        sort=False,
    ):

        record = {
            "configuration": configuration_name,
            "model": group.iloc[0]["model"],
            "device": group.iloc[0]["device"],
            "precision": group.iloc[0]["precision"],
            "repetitions": len(group),
            "total_measured_frames": int(
                group["frames"].sum()
            ),
        }

        for metric in metrics:

            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            ).dropna()

            record[f"{metric}_mean"] = (
                float(values.mean())
                if len(values) > 0
                else None
            )

            record[f"{metric}_std"] = (
                float(values.std(ddof=1))
                if len(values) > 1
                else None
            )

        comparison_records.append(record)

    comparison_table = pd.DataFrame(comparison_records)

    comparison_table.to_csv(
        output_directory / "benchmark_comparison.csv",
        index=False,
    )

    return comparison_table


# ================================================================
# 11. COMPARE FP32 AND FP16 COUNTING OUTPUTS
# ================================================================

def compare_precision(output_directory, repetitions):
    """Compare FP16 counts against matching FP32 runs."""

    records = []

    for model_name in [
        "pretrained_nano",
        "custom_nano",
    ]:

        for repetition in range(1, repetitions + 1):

            repetition_name = (
                f"repetition_{repetition:02d}"
            )

            baseline_file = (
                output_directory
                / f"{model_name}_gpu_fp32"
                / repetition_name
                / "frame_results.csv"
            )

            optimized_file = (
                output_directory
                / f"{model_name}_gpu_fp16"
                / repetition_name
                / "frame_results.csv"
            )

            if not (
                baseline_file.is_file()
                and optimized_file.is_file()
            ):
                continue

            baseline = pd.read_csv(baseline_file)

            optimized = pd.read_csv(optimized_file)

            if not baseline["frame"].equals(
                optimized["frame"]
            ):
                raise RuntimeError(
                    "Precision comparison frame mismatch"
                )

            differences = (
                optimized["predicted_count"]
                - baseline["predicted_count"]
            ).to_numpy()

            records.append({
                "model": model_name,
                "repetition": repetition,
                "frames": len(differences),
                "identical_count_frames": int(
                    np.sum(differences == 0)
                ),
                "count_agreement_percent": float(
                    np.mean(differences == 0) * 100
                ),
                "mean_absolute_count_difference": float(
                    np.mean(np.abs(differences))
                ),
                "maximum_absolute_count_difference": int(
                    np.max(np.abs(differences))
                ),
                "mean_signed_count_difference": float(
                    np.mean(differences)
                ),
            })

    agreement_table = pd.DataFrame(records)

    agreement_table.to_csv(
        output_directory / "precision_agreement.csv",
        index=False,
    )

    return agreement_table


# ================================================================
# 12. MAIN EXPERIMENT
# ================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot",
    )

    arguments = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(CPU_THREADS)

    cv2.setNumThreads(1)

    model_paths = load_model_paths()

    configurations = create_configurations()

    if arguments.mode == "pilot":

        frame_count = 30
        repetitions = 1

        configurations = [
            configuration
            for configuration in configurations
            if configuration["model"] == "custom_nano"
        ]

    else:

        frame_count = MEASURED_FRAMES
        repetitions = REPETITIONS

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_directory = (
        OUTPUT_ROOT
        / f"{timestamp}_{arguments.mode}"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    experiment_start = time.perf_counter()

    print("=" * 65)
    print("CONTROLLED CPU/GPU BENCHMARK")
    print("=" * 65)

    print(f"Mode: {arguments.mode}")
    print(f"Configurations: {len(configurations)}")
    print(f"Repetitions: {repetitions}")
    print(f"Frames per run: {frame_count}")

    images, manifest = load_benchmark_images(frame_count)

    manifest.to_csv(
        output_directory / "benchmark_manifest.csv",
        index=False,
    )

    experiment_configuration = {
        "mode": arguments.mode,
        "torch_version": str(torch.__version__),
        "ultralytics_version": ultralytics.__version__,
        "opencv_version": cv2.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "physical_cpu_cores": psutil.cpu_count(
            logical=False
        ),
        "logical_cpu_cores": psutil.cpu_count(
            logical=True
        ),
        "cpu_intraop_threads": torch.get_num_threads(),
        "cpu_interop_threads": (
            torch.get_num_interop_threads()
        ),
        "opencv_threads": cv2.getNumThreads(),
        "image_size": IMAGE_SIZE,
        "confidence": CONFIDENCE,
        "max_detections": MAX_DETECTIONS,
        "batch_size": 1,
        "warmup_frames": WARMUP_FRAMES,
        "measured_frames": frame_count,
        "repetitions": repetitions,
        "sequence": "MOT20-03",
        "source_fps": SOURCE_FPS,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "resource_interval_seconds": RESOURCE_INTERVAL,
        "configurations": configurations,
        "model_paths": {
            name: str(path)
            for name, path in model_paths.items()
        },
        "model_sha256": {
            name: calculate_sha256(path)
            for name, path in model_paths.items()
        },
        "script_sha256": calculate_sha256(
            Path(__file__).resolve()
        ),
        "ground_truth_sha256": calculate_sha256(
            GROUND_TRUTH_FILE
        ),
    }

    save_json(
        output_directory / "experiment_configuration.json",
        experiment_configuration,
    )

    summaries = []

    total_runs = len(configurations) * repetitions

    # Rotate the configuration order between repetitions.

    for repetition in range(1, repetitions + 1):

        rotation = (
            (repetition - 1) * 3
        ) % len(configurations)

        ordered_configurations = (
            configurations[rotation:]
            + configurations[:rotation]
        )

        for configuration in ordered_configurations:

            summary = run_benchmark(
                configuration=configuration,
                repetition=repetition,
                model_path=model_paths[
                    configuration["model"]
                ],
                images=images,
                manifest=manifest,
                output_directory=output_directory,
            )

            summaries.append(summary)

            save_comparison(
                summaries,
                output_directory,
            )

            print(
                f"Completed runs: "
                f"{len(summaries)}/{total_runs}"
            )

            if len(summaries) < total_runs:

                print(
                    f"Cooling down for "
                    f"{COOLDOWN_SECONDS} seconds"
                )

                time.sleep(COOLDOWN_SECONDS)

    comparison = save_comparison(
        summaries,
        output_directory,
    )

    precision_agreement = compare_precision(
        output_directory,
        repetitions,
    )

    final_summary = {
        "mode": arguments.mode,
        "requested_runs": total_runs,
        "completed_runs": len(summaries),
        "total_measured_frames": sum(
            summary["frames"]
            for summary in summaries
        ),
        "checks_passed": sum(
            summary["checks_passed"]
            for summary in summaries
        ),
        "checks_total": sum(
            summary["checks_total"]
            for summary in summaries
        ),
        "elapsed_seconds": (
            time.perf_counter() - experiment_start
        ),
        "successful": (
            len(summaries) == total_runs
            and all(
                summary["successful"]
                for summary in summaries
            )
        ),
    }

    save_json(
        output_directory / "final_summary.json",
        final_summary,
    )

    print("\n" + "=" * 65)
    print("COMBINED BENCHMARK RESULTS")
    print("=" * 65)

    display_columns = [
        "configuration",
        "processing_fps_mean",
        "processing_fps_std",
        "p95_latency_ms_mean",
        "counting_mae_mean",
        "mean_gpu_power_w_mean",
    ]

    print(
        comparison[display_columns].round(3).to_string(
            index=False
        )
    )

    print("\nFP16 COUNT AGREEMENT")

    print(
        precision_agreement.round(3).to_string(
            index=False
        )
    )

    print("\nFINAL VERIFICATION")

    print(
        json.dumps(
            final_summary,
            indent=4,
        )
    )

    print(f"\nResults directory: {output_directory}")

    print("\nCPU/GPU BENCHMARK COMPLETE.")


# ================================================================
# 13. SCRIPT ENTRY POINT
# ================================================================

if __name__ == "__main__":
    main()