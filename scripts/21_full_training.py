# -*- coding: utf-8 -*-
"""
@author: Kyle D Dattoo
"""

# ============================================================
# 21 - YOLO26 FULL TRAINING
# Sequential CrowdHuman fine-tuning and resource monitoring
# ============================================================

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time

from datetime import datetime
from pathlib import Path

import psutil


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

STORAGE_DIR = Path(r"D:\YOLO26")

PRETRAINED_DIR = STORAGE_DIR / "models" / "pretrained"

CUSTOM_DIR = STORAGE_DIR / "models" / "custom"

TRAINING_DIR = STORAGE_DIR / "runs" / "training"

DATASET_YAML = (
    STORAGE_DIR
    / "datasets"
    / "prepared"
    / "CrowdHuman_5000_1000_seed42"
    / "data.yaml"
)

MODEL_CONFIGURATIONS = {
    "nano": {
        "weights": "yolo26n.pt",
        "batch_size": 16
    },
    "small": {
        "weights": "yolo26s.pt",
        "batch_size": 16
    },
    "medium": {
        "weights": "yolo26m.pt",
        "batch_size": 8
    }
}

EPOCHS = 40
IMAGE_SIZE = 640
WORKERS = 4
RANDOM_SEED = 42

TRAIN_IMAGE_COUNT = 5000
VAL_IMAGE_COUNT = 1000

DEVICE = 0

MONITOR_INTERVAL_SECONDS = 2.0
COOLDOWN_SECONDS = 30

GPU_TEMPERATURE_WARNING = 85
GPU_MEMORY_WARNING_MIB = 11000
RAM_WARNING_GIB = 28


# ============================================================
# 2. FINAL TRAINING PARAMETERS
# ============================================================

TRAINING_PARAMETERS = {
    "epochs": EPOCHS,
    "imgsz": IMAGE_SIZE,
    "workers": WORKERS,
    "device": DEVICE,

    # Optimization

    "optimizer": "AdamW",
    "lr0": 0.002,
    "lrf": 0.01,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "nbs": 64,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "cos_lr": False,

    # Data augmentation

    "mosaic": 1.0,
    "close_mosaic": 10,
    "fliplr": 0.5,
    "flipud": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,

    # Training behavior

    "pretrained": True,
    "amp": True,
    "cache": False,
    "seed": RANDOM_SEED,
    "deterministic": True,
    "fraction": 1.0,

    # Validation and checkpoints

    "val": True,
    "max_det": 500,
    "save": True,
    "save_period": 5,
    "patience": 0,
    "plots": True,
    "verbose": True,
    "exist_ok": False
}


# ============================================================
# 3. GENERAL FILE UTILITIES
# ============================================================

def save_json(output_path, data):
    """Save structured information as a JSON file."""

    temporary_path = output_path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )

    temporary_path.replace(output_path)


def append_csv(output_path, record):
    """Append one record without losing previous measurements."""

    file_exists = output_path.is_file()

    with output_path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=list(record.keys())
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


def calculate_sha256(file_path):
    """Calculate a file checksum for reproducibility."""

    file_hash = hashlib.sha256()

    with file_path.open("rb") as input_file:

        while True:

            chunk = input_file.read(1024 * 1024)

            if not chunk:
                break

            file_hash.update(chunk)

    return file_hash.hexdigest()


# ============================================================
# 4. GPU RESOURCE MONITORING
# ============================================================

def read_gpu_statistics():
    """Read GPU measurements from NVIDIA SMI."""

    statistics = {
        "gpu_utilization_percent": None,
        "gpu_memory_used_mib": None,
        "gpu_memory_total_mib": None,
        "gpu_temperature_c": None,
        "gpu_power_w": None
    }

    command = [
        "nvidia-smi",
        "-i",
        str(DEVICE),
        "--query-gpu=utilization.gpu,"
        "memory.used,memory.total,"
        "temperature.gpu,power.draw",
        "--format=csv,noheader,nounits"
    ]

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
# 5. SYSTEM RESOURCE MONITORING
# ============================================================

def read_system_statistics(start_time):
    """Collect CPU, RAM and GPU resource measurements."""

    memory = psutil.virtual_memory()

    used_ram_gib = (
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
        "ram_used_gib": round(used_ram_gib, 3),
        "ram_available_gib": round(
            memory.available / (1024 ** 3),
            3
        ),
        "ram_utilization_percent": memory.percent
    }

    measurements.update(
        read_gpu_statistics()
    )

    return measurements


def check_resource_warnings(measurements):
    """Identify resource measurements requiring attention."""

    warnings = []

    gpu_temperature = measurements["gpu_temperature_c"]

    gpu_memory = measurements["gpu_memory_used_mib"]

    ram_used = measurements["ram_used_gib"]

    if (
        gpu_temperature is not None
        and gpu_temperature >= GPU_TEMPERATURE_WARNING
    ):

        warnings.append(
            f"GPU temperature: {gpu_temperature:.1f} C"
        )

    if (
        gpu_memory is not None
        and gpu_memory >= GPU_MEMORY_WARNING_MIB
    ):

        warnings.append(
            f"GPU memory: {gpu_memory:.0f} MiB"
        )

    if ram_used >= RAM_WARNING_GIB:

        warnings.append(
            f"System RAM: {ram_used:.2f} GiB"
        )

    return warnings


# ============================================================
# 6. RESOURCE SUMMARY AND ENERGY ESTIMATION
# ============================================================

def summarize_resources(resource_path):
    """Calculate sampled resource usage and GPU energy."""

    with resource_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as input_file:

        rows = list(csv.DictReader(input_file))

    summary = {
        "resource_samples": len(rows)
    }

    resource_fields = [
        "cpu_utilization_percent",
        "ram_used_gib",
        "ram_utilization_percent",
        "gpu_utilization_percent",
        "gpu_memory_used_mib",
        "gpu_temperature_c",
        "gpu_power_w"
    ]

    for field_name in resource_fields:

        values = [
            float(row[field_name])
            for row in rows
            if row[field_name] != ""
        ]

        summary[f"{field_name}_valid_samples"] = len(values)

        summary[f"{field_name}_average"] = (
            round(sum(values) / len(values), 3)
            if values else None
        )

        summary[f"{field_name}_peak"] = (
            round(max(values), 3)
            if values else None
        )

    # Estimate energy using trapezoidal integration.
    #
    # Energy = average interval power * interval duration
    #
    # Only integrate intervals with valid power readings
    # at both endpoints.

    energy_joules = 0.0
    covered_seconds = 0.0

    for index in range(1, len(rows)):

        previous_row = rows[index - 1]
        current_row = rows[index]

        previous_power = previous_row["gpu_power_w"]
        current_power = current_row["gpu_power_w"]

        if previous_power == "" or current_power == "":
            continue

        interval_seconds = (
            float(current_row["elapsed_seconds"])
            - float(previous_row["elapsed_seconds"])
        )

        if interval_seconds <= 0:
            continue

        average_power = (
            float(previous_power)
            + float(current_power)
        ) / 2

        energy_joules += (
            average_power * interval_seconds
        )

        covered_seconds += interval_seconds

    summary["gpu_energy_wh_estimated"] = (
        round(energy_joules / 3600, 4)
        if covered_seconds > 0 else None
    )

    summary["gpu_energy_covered_seconds"] = round(
        covered_seconds,
        3
    )

    return summary


# ============================================================
# 7. INDIVIDUAL MODEL TRAINING PROCESS
# ============================================================

def train_single_model(model_name, run_directory):
    """Train one model in an isolated Python process."""

    # Import training libraries only inside the worker.
    # The controller does not need to initialize CUDA.

    import torch
    import ultralytics

    from ultralytics import YOLO

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is unavailable.")

    configuration = MODEL_CONFIGURATIONS[model_name]

    weights_path = (
        PRETRAINED_DIR / configuration["weights"]
    )

    model_run_name = f"custom_{model_name}"

    epoch_path = (
        run_directory
        / f"{model_name}_epochs.csv"
    )

    worker_summary_path = (
        run_directory
        / f"{model_name}_worker_summary.json"
    )

    parameters = TRAINING_PARAMETERS.copy()

    parameters.update({
        "data": str(DATASET_YAML),
        "batch": configuration["batch_size"],
        "project": str(run_directory),
        "name": model_run_name
    })

    print("\n" + "=" * 65)
    print(f"TRAINING YOLO26 {model_name.upper()}")
    print("=" * 65)

    print(f"PyTorch: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")
    print(f"Weights: {weights_path}")
    print(f"Batch size: {configuration['batch_size']}")
    print(f"Epochs: {EPOCHS}")

    model = YOLO(str(weights_path))

    recorded_epochs = set()

    epoch_start_time = None
    training_end_time = None

    # --------------------------------------------------------
    # Start timing each training epoch.
    # --------------------------------------------------------

    def on_epoch_start(trainer):

        nonlocal epoch_start_time
        nonlocal training_end_time

        epoch_start_time = time.perf_counter()

        training_end_time = None

    # --------------------------------------------------------
    # Record the end of the training portion.
    # --------------------------------------------------------

    def on_train_epoch_end(trainer):

        nonlocal training_end_time

        torch.cuda.synchronize(DEVICE)

        training_end_time = time.perf_counter()

    # --------------------------------------------------------
    # Record validation and total epoch duration.
    # --------------------------------------------------------

    def on_fit_epoch_end(trainer):

        epoch_number = trainer.epoch + 1

        # Exclude final best-checkpoint validation.

        if not 1 <= epoch_number <= EPOCHS:
            return

        # Prevent duplicate epoch records.

        if epoch_number in recorded_epochs:
            return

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

        validation_seconds = (
            total_epoch_seconds - training_seconds
        )

        throughput = (
            TRAIN_IMAGE_COUNT / training_seconds
            if training_seconds > 0 else 0.0
        )

        record = {
            "epoch": epoch_number,
            "training_seconds": round(
                training_seconds,
                3
            ),
            "validation_and_overhead_seconds": round(
                validation_seconds,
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

        append_csv(epoch_path, record)

        recorded_epochs.add(epoch_number)

        print(
            f"\nRecorded epoch "
            f"{epoch_number}/{EPOCHS}: "
            f"{total_epoch_seconds:.2f} seconds"
        )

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
    # Execute training.
    # --------------------------------------------------------

    start_time = time.perf_counter()

    model.train(**parameters)

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Verify training outputs.
    # --------------------------------------------------------

    model_directory = Path(model.trainer.save_dir)

    best_checkpoint = (
        model_directory / "weights" / "best.pt"
    )

    last_checkpoint = (
        model_directory / "weights" / "last.pt"
    )

    results_path = model_directory / "results.csv"

    completed_epochs = sorted(recorded_epochs)

    expected_epochs = list(range(1, EPOCHS + 1))

    checks = {
        "all_epochs_recorded": (
            completed_epochs == expected_epochs
        ),
        "best_checkpoint_exists": (
            best_checkpoint.is_file()
        ),
        "last_checkpoint_exists": (
            last_checkpoint.is_file()
        ),
        "results_csv_exists": results_path.is_file()
    }

    successful = all(checks.values())

    summary = {
        "model": model_name,
        "training_successful": successful,
        "requested_epochs": EPOCHS,
        "completed_epochs": len(completed_epochs),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "pretrained_weights": str(weights_path),
        "best_checkpoint": str(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "results_csv": str(results_path),
        "checks": checks,
        "pytorch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "training_parameters": parameters
    }

    save_json(worker_summary_path, summary)

    if not successful:

        raise RuntimeError(
            "Training output verification failed."
        )

    print(f"\n{model_name.upper()} TRAINING COMPLETED.")

    print(f"Best checkpoint: {best_checkpoint}")

    print(f"Last checkpoint: {last_checkpoint}")


# ============================================================
# 8. MODEL PROCESS CONTROLLER
# ============================================================

def execute_model(model_name, run_directory):
    """Launch one worker and monitor its resources."""

    resource_path = (
        run_directory
        / f"{model_name}_resources.csv"
    )

    warning_path = (
        run_directory
        / f"{model_name}_warnings.csv"
    )

    worker_summary_path = (
        run_directory
        / f"{model_name}_worker_summary.json"
    )

    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        model_name,
        "--run-dir",
        str(run_directory)
    ]

    print("\n" + "=" * 65)
    print(f"LAUNCHING {model_name.upper()} PROCESS")
    print("=" * 65)

    psutil.cpu_percent(interval=None)

    start_time = time.perf_counter()

    process = subprocess.Popen(command)

    # --------------------------------------------------------
    # Monitor resources while the worker is running.
    # --------------------------------------------------------

    try:

        while process.poll() is None:

            measurements = read_system_statistics(
                start_time
            )

            append_csv(resource_path, measurements)

            warnings = check_resource_warnings(
                measurements
            )

            for warning in warnings:

                warning_record = {
                    "timestamp": measurements["timestamp"],
                    "elapsed_seconds": (
                        measurements["elapsed_seconds"]
                    ),
                    "warning": warning
                }

                append_csv(
                    warning_path,
                    warning_record
                )

                print(f"\nRESOURCE WARNING: {warning}")

            time.sleep(MONITOR_INTERVAL_SECONDS)

    except KeyboardInterrupt:

        print("\nTraining interruption requested.")

        # Give the worker an opportunity to handle the
        # console interrupt before forced termination.

        try:

            process.wait(timeout=15)

        except subprocess.TimeoutExpired:

            process.terminate()

            process.wait()

        raise

    finally:

        if process.poll() is None:

            process.terminate()

            process.wait()

    return_code = process.wait()

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Collect worker results.
    # --------------------------------------------------------

    if worker_summary_path.is_file():

        summary = json.loads(
            worker_summary_path.read_text(
                encoding="utf-8"
            )
        )

    else:

        summary = {
            "model": model_name,
            "training_successful": False,
            "error": "Worker summary was not created."
        }

    summary["process_return_code"] = return_code

    summary["process_elapsed_seconds"] = round(
        elapsed_seconds,
        3
    )

    summary["training_successful"] = (
        summary.get("training_successful", False)
        and return_code == 0
    )

    if resource_path.is_file():

        summary.update(
            summarize_resources(resource_path)
        )

    summary_path = (
        run_directory
        / f"{model_name}_summary.json"
    )

    save_json(summary_path, summary)

    return summary


# ============================================================
# 9. PRESERVE COMPLETED CUSTOM MODELS
# ============================================================

def export_custom_model(summary, export_directory):
    """Copy the verified best checkpoint for evaluation."""

    import shutil

    model_name = summary["model"]

    source_path = Path(
        summary["best_checkpoint"]
    )

    original_weights_name = (
        MODEL_CONFIGURATIONS[model_name]["weights"]
    )

    model_stem = Path(original_weights_name).stem

    destination_path = (
        export_directory
        / f"{model_stem}_crowdhuman_40ep_best.pt"
    )

    if destination_path.exists():

        raise FileExistsError(destination_path)

    shutil.copy2(
        source_path,
        destination_path
    )

    source_hash = calculate_sha256(source_path)

    destination_hash = calculate_sha256(
        destination_path
    )

    if source_hash != destination_hash:

        raise RuntimeError(
            "Exported checkpoint checksum mismatch."
        )

    summary["exported_model"] = str(destination_path)

    summary["exported_model_sha256"] = destination_hash

    summary["exported_model_size_bytes"] = (
        destination_path.stat().st_size
    )

    print(f"\nExported model: {destination_path}")

    print("Checkpoint checksum verification passed.")

    return summary


# ============================================================
# 10. FULL SEQUENTIAL TRAINING CONTROLLER
# ============================================================

def main():

    print("=" * 65)
    print("YOLO26 FULL SEQUENTIAL TRAINING")
    print("=" * 65)

    if not DATASET_YAML.is_file():

        raise FileNotFoundError(DATASET_YAML)

    # Verify the original pretrained checkpoints.

    pretrained_hashes = {}

    for model_name, configuration in (
        MODEL_CONFIGURATIONS.items()
    ):

        weights_path = (
            PRETRAINED_DIR / configuration["weights"]
        )

        if not weights_path.is_file():

            raise FileNotFoundError(weights_path)

        pretrained_hashes[model_name] = (
            calculate_sha256(weights_path)
        )

    # Create unique output directories.

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_directory = (
        TRAINING_DIR / "full" / run_id
    )

    export_directory = (
        CUSTOM_DIR / run_id
    )

    run_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    export_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    print(f"Training directory: {run_directory}")

    print(f"Custom model directory: {export_directory}")

    # Save the complete requested experiment configuration.

    experiment_configuration = {
        "run_id": run_id,
        "dataset_yaml": str(DATASET_YAML),
        "dataset_yaml_sha256": calculate_sha256(
            DATASET_YAML
        ),
        "training_images": TRAIN_IMAGE_COUNT,
        "validation_images": VAL_IMAGE_COUNT,
        "model_configurations": MODEL_CONFIGURATIONS,
        "training_parameters": TRAINING_PARAMETERS,
        "pretrained_sha256": pretrained_hashes,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "psutil_version": psutil.__version__,
        "monitor_interval_seconds": (
            MONITOR_INTERVAL_SECONDS
        )
    }

    save_json(
        run_directory / "experiment_configuration.json",
        experiment_configuration
    )

    summaries = []

    sequence_start_time = time.perf_counter()

    # --------------------------------------------------------
    # Train Nano, Small and Medium sequentially.
    # --------------------------------------------------------

    for index, model_name in enumerate(
        MODEL_CONFIGURATIONS
    ):

        summary = execute_model(
            model_name,
            run_directory
        )

        if summary["training_successful"]:

            summary = export_custom_model(
                summary,
                export_directory
            )

        summaries.append(summary)

        save_json(
            run_directory / f"{model_name}_summary.json",
            summary
        )

        save_json(
            run_directory / "combined_training_summary.json",
            summaries
        )

        if not summary["training_successful"]:

            print(
                f"\n{model_name.upper()} requires review."
            )

            print("Stopping the training sequence.")

            break

        # Allow a brief cooldown between models.

        if index < len(MODEL_CONFIGURATIONS) - 1:

            print(
                f"\nCooling down for "
                f"{COOLDOWN_SECONDS} seconds."
            )

            time.sleep(COOLDOWN_SECONDS)

    # ========================================================
    # 11. FINAL TRAINING SUMMARY
    # ========================================================

    sequence_elapsed_seconds = (
        time.perf_counter() - sequence_start_time
    )

    successful_models = sum(
        summary["training_successful"]
        for summary in summaries
    )

    print("\n" + "=" * 65)
    print("FINAL TRAINING RESULTS")
    print("=" * 65)

    for summary in summaries:

        print(f"\nModel: {summary['model']}")

        print(
            f"Successful: "
            f"{summary['training_successful']}"
        )

        print(
            f"Completed epochs: "
            f"{summary.get('completed_epochs')}"
        )

        print(
            f"Execution seconds: "
            f"{summary['process_elapsed_seconds']}"
        )

        print(
            f"Peak GPU memory (MiB): "
            f"{summary.get('gpu_memory_used_mib_peak')}"
        )

        print(
            f"Peak GPU temperature (C): "
            f"{summary.get('gpu_temperature_c_peak')}"
        )

        print(
            f"Estimated GPU energy (Wh): "
            f"{summary.get('gpu_energy_wh_estimated')}"
        )

        print(
            f"Exported model: "
            f"{summary.get('exported_model')}"
        )

    print(
        f"\nSuccessful models: "
        f"{successful_models}/"
        f"{len(MODEL_CONFIGURATIONS)}"
    )

    print(
        f"Total elapsed hours: "
        f"{sequence_elapsed_seconds / 3600:.3f}"
    )

    final_summary = {
        "run_id": run_id,
        "successful_models": successful_models,
        "requested_models": len(MODEL_CONFIGURATIONS),
        "sequence_elapsed_seconds": round(
            sequence_elapsed_seconds,
            3
        ),
        "training_directory": str(run_directory),
        "custom_model_directory": str(export_directory)
    }

    save_json(
        run_directory / "final_sequence_summary.json",
        final_summary
    )

    print(f"\nTraining results:\n{run_directory}")

    print(f"\nCustom models:\n{export_directory}")

    if successful_models == len(MODEL_CONFIGURATIONS):

        print("\nALL FULL TRAINING RUNS COMPLETED.")

    else:

        print("\nTRAINING SEQUENCE REQUIRES REVIEW.")

    print("=" * 65)

    return (
        0
        if successful_models == len(MODEL_CONFIGURATIONS)
        else 1
    )


# ============================================================
# 12. WINDOWS MULTIPROCESSING ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--worker",
        choices=list(MODEL_CONFIGURATIONS.keys()),
        default=None
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None
    )

    arguments = parser.parse_args()

    if arguments.worker is not None:

        if arguments.run_dir is None:

            parser.error(
                "--worker requires --run-dir."
            )

        train_single_model(
            arguments.worker,
            arguments.run_dir
        )

    else:

        sys.exit(main())
