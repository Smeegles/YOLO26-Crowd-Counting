# -*- coding: utf-8 -*-
"""
@author: Kyle D Dattoo
"""

# ============================================================
# 20 - YOLO26 PILOT TRAINING AND RESOURCE MONITORING
# ============================================================

import csv
import gc
import json
import subprocess
import threading
import time
import traceback

from datetime import datetime
from pathlib import Path

import psutil
import torch

from ultralytics import YOLO


# ============================================================
# 1. CONFIGURATION
# ============================================================

STORAGE_DIR = Path(r"D:\YOLO26")

PRETRAINED_DIR = (
    STORAGE_DIR / "models" / "pretrained"
)

DATASET_YAML = (
    STORAGE_DIR
    / "datasets"
    / "prepared"
    / "CrowdHuman_5000_1000_seed42"
    / "data.yaml"
)

TRAINING_DIR = (
    STORAGE_DIR / "runs" / "training"
)

MODEL_CONFIGURATIONS = [
    {
        "name": "nano",
        "weights": "yolo26n.pt",
        "batch_size": 16
    },
    {
        "name": "small",
        "weights": "yolo26s.pt",
        "batch_size": 16
    },
    {
        "name": "medium",
        "weights": "yolo26m.pt",
        "batch_size": 8
    }
]

PILOT_EPOCHS = 2
TARGET_EPOCHS = 40

TRAIN_IMAGE_COUNT = 5000
VAL_IMAGE_COUNT = 1000

IMAGE_SIZE = 640
WORKERS = 4
RANDOM_SEED = 42

DEVICE = 0
USE_AMP = True

MONITOR_INTERVAL_SECONDS = 2.0


# ============================================================
# 2. GPU RESOURCE MEASUREMENT
# ============================================================

def read_gpu_statistics():
    """Read GPU measurements using NVIDIA SMI."""

    command = [
        "nvidia-smi",
        "-i",
        str(DEVICE),
        "--query-gpu=utilization.gpu,"
        "memory.used,memory.total,"
        "temperature.gpu,power.draw",
        "--format=csv,noheader,nounits"
    ]

    statistics = {
        "gpu_utilization_percent": None,
        "gpu_memory_used_mib": None,
        "gpu_memory_total_mib": None,
        "gpu_temperature_c": None,
        "gpu_power_w": None
    }

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW
        )

        values = result.stdout.strip().split(",")

        if len(values) != len(statistics):
            return statistics

        for field_name, value in zip(
            statistics.keys(),
            values
        ):

            try:
                statistics[field_name] = float(
                    value.strip()
                )

            except ValueError:
                statistics[field_name] = None

    except (
        subprocess.SubprocessError,
        OSError
    ):
        pass

    return statistics


# ============================================================
# 3. BACKGROUND RESOURCE MONITOR
# ============================================================

def monitor_resources(
    output_path,
    stop_event,
    start_time
):
    """Record system resource usage until training stops."""

    fieldnames = [
        "timestamp",
        "elapsed_seconds",
        "cpu_utilization_percent",
        "ram_used_gib",
        "ram_available_gib",
        "ram_utilization_percent",
        "gpu_utilization_percent",
        "gpu_memory_used_mib",
        "gpu_memory_total_mib",
        "gpu_temperature_c",
        "gpu_power_w"
    ]

    # Initialize CPU utilization measurement.

    psutil.cpu_percent(interval=None)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        while not stop_event.is_set():

            memory = psutil.virtual_memory()

            ram_used_gib = (
                memory.total - memory.available
            ) / (1024 ** 3)

            measurements = {
                "timestamp": datetime.now().isoformat(
                    timespec="milliseconds"
                ),
                "elapsed_seconds": round(
                    time.perf_counter() - start_time,
                    3
                ),
                "cpu_utilization_percent": (
                    psutil.cpu_percent(interval=None)
                ),
                "ram_used_gib": round(
                    ram_used_gib,
                    3
                ),
                "ram_available_gib": round(
                    memory.available / (1024 ** 3),
                    3
                ),
                "ram_utilization_percent": memory.percent
            }

            measurements.update(
                read_gpu_statistics()
            )

            writer.writerow(measurements)

            # Preserve measurements if training
            # is interrupted unexpectedly.

            output_file.flush()

            stop_event.wait(
                MONITOR_INTERVAL_SECONDS
            )


# ============================================================
# 4. SUMMARIZE RESOURCE MEASUREMENTS
# ============================================================

def summarize_resources(csv_path):
    """Calculate sampled average and peak resource usage."""

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as input_file:

        rows = list(
            csv.DictReader(input_file)
        )

    resource_fields = [
        "cpu_utilization_percent",
        "ram_used_gib",
        "ram_utilization_percent",
        "gpu_utilization_percent",
        "gpu_memory_used_mib",
        "gpu_temperature_c",
        "gpu_power_w"
    ]

    summary = {
        "resource_samples": len(rows)
    }

    for field_name in resource_fields:

        values = [
            float(row[field_name])
            for row in rows
            if row[field_name] != ""
        ]

        summary[f"{field_name}_average"] = (
            round(sum(values) / len(values), 3)
            if values else None
        )

        summary[f"{field_name}_peak"] = (
            round(max(values), 3)
            if values else None
        )

    return summary


# ============================================================
# 5. TRAIN ONE PILOT MODEL
# ============================================================

def train_pilot_model(
    configuration,
    pilot_directory
):
    """Train and monitor one YOLO26 model."""

    model_name = configuration["name"]

    weights_path = (
        PRETRAINED_DIR / configuration["weights"]
    )

    batch_size = configuration["batch_size"]

    run_name = f"pilot_{model_name}"

    resource_path = (
        pilot_directory
        / f"{run_name}_resources.csv"
    )

    print("\n" + "=" * 65)
    print(f"STARTING {model_name.upper()} PILOT")
    print("=" * 65)

    print(f"Weights: {weights_path}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {PILOT_EPOCHS}")

    # Load original pretrained weights.

    model = YOLO(str(weights_path))

    epoch_records = []

    epoch_start_time = None
    training_end_time = None

    # --------------------------------------------------------
    # Record training and validation time separately.
    # --------------------------------------------------------

    def on_epoch_start(trainer):

        nonlocal epoch_start_time
        nonlocal training_end_time

        epoch_start_time = time.perf_counter()
        training_end_time = None

    def on_train_epoch_end(trainer):

        nonlocal training_end_time

        torch.cuda.synchronize(DEVICE)

        training_end_time = time.perf_counter()

    def on_fit_epoch_end(trainer):

        # Ignore callbacks outside the requested
        # training epoch range.
    
        epoch_number = trainer.epoch + 1
    
        if not 1 <= epoch_number <= PILOT_EPOCHS:
            return
    
        # Prevent duplicate epoch measurements.
    
        recorded_epochs = [
            record["epoch"]
            for record in epoch_records
        ]
    
        if epoch_number in recorded_epochs:
            return
    
        # Ensure valid timing measurements exist.
    
        if (
            epoch_start_time is None
            or training_end_time is None
        ):
            return

        epoch_end_time = time.perf_counter()

        training_seconds = (
            training_end_time - epoch_start_time
        )

        total_epoch_seconds = (
            epoch_end_time - epoch_start_time
        )

        remaining_seconds = (
            total_epoch_seconds - training_seconds
        )

        throughput = (
            TRAIN_IMAGE_COUNT / training_seconds
            if training_seconds > 0
            else 0.0
        )

        record = {
            "epoch": trainer.epoch + 1,
            "training_seconds": round(
                training_seconds,
                3
            ),
            "validation_and_overhead_seconds": round(
                remaining_seconds,
                3
            ),
            "total_epoch_seconds": round(
                total_epoch_seconds,
                3
            ),
            "training_images_per_second": round(
                throughput,
                3
            )
        }

        epoch_records.append(record)

        print("\nPILOT EPOCH MEASUREMENT")

        for name, value in record.items():
            print(f"{name}: {value}")

    model.add_callback(
        "on_train_epoch_start",
        on_epoch_start
    )

    model.add_callback(
        "on_train_epoch_end",
        on_train_epoch_end
    )

    model.add_callback(
        "on_fit_epoch_end",
        on_fit_epoch_end
    )

    # --------------------------------------------------------
    # Start system resource monitoring.
    # --------------------------------------------------------

    stop_event = threading.Event()

    start_time = time.perf_counter()

    monitor_thread = threading.Thread(
        target=monitor_resources,
        args=(
            resource_path,
            stop_event,
            start_time
        ),
        daemon=True
    )

    monitor_thread.start()

    # --------------------------------------------------------
    # Execute pilot training.
    # --------------------------------------------------------

    training_error = None

    try:

        model.train(
            data=str(DATASET_YAML),
            epochs=PILOT_EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=batch_size,
            device=DEVICE,
            workers=WORKERS,
            amp=USE_AMP,
            cache=False,
            pretrained=True,
            optimizer="auto",
            seed=RANDOM_SEED,
            deterministic=True,
            val=True,
            save=True,
            save_period=1,
            plots=True,
            patience=0,
            project=str(pilot_directory),
            name=run_name,
            exist_ok=False,
            verbose=True
        )

    except Exception:

        training_error = traceback.format_exc()

        print("\nPILOT TRAINING FAILED")
        print(training_error)

    finally:

        stop_event.set()

        monitor_thread.join()

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Export individual epoch measurements.
    # --------------------------------------------------------

    epoch_path = (
        pilot_directory
        / f"{run_name}_epochs.csv"
    )

    if epoch_records:

        with epoch_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as epoch_file:

            writer = csv.DictWriter(
                epoch_file,
                fieldnames=list(
                    epoch_records[0].keys()
                )
            )

            writer.writeheader()
            writer.writerows(epoch_records)

    # --------------------------------------------------------
    # Estimate full training duration.
    # --------------------------------------------------------

    estimated_training_hours = None

    # Use the second epoch when available.
    # The first epoch can include warm-up overhead.

    if len(epoch_records) >= 2:

        steady_epoch_seconds = (
            epoch_records[-1]["total_epoch_seconds"]
        )

        estimated_training_hours = (
            steady_epoch_seconds
            * TARGET_EPOCHS
            / 3600
        )

    model_output_directory = (
        pilot_directory / run_name
    )

    best_checkpoint = (
        model_output_directory
        / "weights"
        / "best.pt"
    )

    last_checkpoint = (
        model_output_directory
        / "weights"
        / "last.pt"
    )

    summary = {
        "model": model_name,
        "batch_size": batch_size,
        "requested_epochs": PILOT_EPOCHS,
        "completed_epoch_records": len(epoch_records),
        "elapsed_seconds": round(
            elapsed_seconds,
            3
        ),
        "estimated_40_epoch_hours": (
            round(estimated_training_hours, 3)
            if estimated_training_hours is not None
            else None
        ),
        "best_checkpoint_exists": (
            best_checkpoint.is_file()
        ),
        "last_checkpoint_exists": (
            last_checkpoint.is_file()
        ),
        "training_successful": (
            training_error is None
            and len(epoch_records) == PILOT_EPOCHS
            and best_checkpoint.is_file()
            and last_checkpoint.is_file()
        ),
        "training_error": training_error
    }

    summary.update(
        summarize_resources(resource_path)
    )

    summary_path = (
        pilot_directory
        / f"{run_name}_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "-" * 65)
    print(f"{model_name.upper()} PILOT SUMMARY")
    print("-" * 65)

    for name, value in summary.items():
        print(f"{name}: {value}")

    # Release model resources before the next run.

    del model

    gc.collect()

    torch.cuda.empty_cache()

    return summary


# ============================================================
# 6. MAIN TRAINING CONTROLLER
# ============================================================

def main():

    print("=" * 65)
    print("YOLO26 PILOT TRAINING")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not DATASET_YAML.is_file():
        raise FileNotFoundError(DATASET_YAML)

    for configuration in MODEL_CONFIGURATIONS:

        weights_path = (
            PRETRAINED_DIR
            / configuration["weights"]
        )

        if not weights_path.is_file():
            raise FileNotFoundError(weights_path)

    print(f"PyTorch: {torch.__version__}")

    print(
        f"GPU: {torch.cuda.get_device_name(DEVICE)}"
    )

    print(f"Dataset: {DATASET_YAML}")

    run_timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    pilot_directory = (
        TRAINING_DIR
        / "pilot"
        / run_timestamp
    )

    pilot_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    print(f"Pilot directory: {pilot_directory}")

    summaries = []

    for configuration in MODEL_CONFIGURATIONS:

        # Nano pilot already completed successfully.

        if configuration["name"] == "nano":
            continue
    
        summary = train_pilot_model(
            configuration,
            pilot_directory
        )

        summaries.append(summary)

        # Preserve results after each model.

        combined_path = (
            pilot_directory
            / "combined_pilot_summary.json"
        )

        combined_path.write_text(
            json.dumps(summaries, indent=4),
            encoding="utf-8"
        )

        if not summary["training_successful"]:

            print(
                "\nStopping pilot sequence "
                "because a model failed."
            )

            break

        # Brief interval between models.

        time.sleep(5)

    # ========================================================
    # 7. FINAL PILOT SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("COMBINED PILOT RESULTS")
    print("=" * 65)

    estimated_total_hours = 0.0
    successful_models = 0

    for summary in summaries:

        print(f"\nModel: {summary['model']}")

        print(
            "Successful: "
            f"{summary['training_successful']}"
        )

        print(
            "Estimated 40-epoch hours: "
            f"{summary['estimated_40_epoch_hours']}"
        )

        print(
            "Peak GPU memory (MiB): "
            f"{summary['gpu_memory_used_mib_peak']}"
        )

        print(
            "Peak GPU temperature (C): "
            f"{summary['gpu_temperature_c_peak']}"
        )

        if summary["training_successful"]:

            successful_models += 1

            estimated_hours = (
                summary["estimated_40_epoch_hours"]
            )

            if estimated_hours is not None:
                estimated_total_hours += estimated_hours

    print(
        f"\nSuccessful models: "
        f"{successful_models}/"
        f"{len(MODEL_CONFIGURATIONS) - 1}"
    )

    if successful_models == len(MODEL_CONFIGURATIONS) - 1:

        print(
            f"Estimated sequential training time: "
            f"{estimated_total_hours:.2f} hours"
        )

        print("\nALL PILOT TRAINING RUNS COMPLETED.")

    else:

        print("\nPILOT TRAINING REQUIRES REVIEW.")

    print(f"\nResults directory:\n{pilot_directory}")

    print("\nFull training has not been started.")

    print("=" * 65)


# ============================================================
# 8. WINDOWS MULTIPROCESSING ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()