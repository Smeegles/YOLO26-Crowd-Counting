# -*- coding: utf-8 -*-
"""
@author: Kyle D Dattoo
"""

# ============================================================
# 22 - YOLO26 THERMAL WATCHDOG
# Independent GPU temperature monitoring
# ============================================================

import csv
import subprocess
import time

from datetime import datetime
from pathlib import Path

import psutil


# ============================================================
# 1. CONFIGURATION
# ============================================================

TRAINING_SCRIPT = Path(
    r"C:\Dev\Projects\YOLO26\scripts\21_full_training.py"
)

LOG_DIRECTORY = Path(
    r"D:\YOLO26\runs\training\watchdog"
)

GPU_INDEX = 0

SAMPLE_INTERVAL_SECONDS = 5

WARNING_TEMPERATURE = 85
SUSTAINED_CUTOFF_TEMPERATURE = 87
IMMEDIATE_CUTOFF_TEMPERATURE = 90

SUSTAINED_CUTOFF_SECONDS = 30


# ============================================================
# 2. IDENTIFY THE TRAINING CONTROLLER
# ============================================================

def find_training_controller():
    """Find the main training process, excluding workers."""

    matching_processes = []

    for process in psutil.process_iter(
        ["pid", "cmdline"]
    ):

        try:

            arguments = process.info["cmdline"] or []

            if "--worker" in arguments:
                continue

            for argument in arguments[1:]:

                if not argument.lower().endswith(".py"):
                    continue

                script_path = Path(argument)

                if not script_path.is_absolute():

                    script_path = (
                        Path(process.cwd()) / script_path
                    )

                if script_path.resolve() == TRAINING_SCRIPT:

                    matching_processes.append(process)

                    break

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            OSError
        ):

            continue

    if len(matching_processes) != 1:

        raise RuntimeError(
            "Expected exactly one training controller. "
            f"Found {len(matching_processes)}. "
            "No processes have been stopped."
        )

    return matching_processes[0]


# ============================================================
# 3. READ GPU TEMPERATURE
# ============================================================

def read_gpu_temperature():
    """Query the GPU without initializing CUDA."""

    command = [
        "nvidia-smi",
        "-i",
        str(GPU_INDEX),
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
        creationflags=subprocess.CREATE_NO_WINDOW
    )

    return float(result.stdout.strip())


# ============================================================
# 4. WRITE MONITORING RECORDS
# ============================================================

def write_log(log_path, temperature, status):
    """Append a timestamped temperature measurement."""

    file_exists = log_path.is_file()

    record = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "gpu_temperature_c": temperature,
        "status": status
    }

    with log_path.open(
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


# ============================================================
# 5. EMERGENCY TRAINING INTERRUPTION
# ============================================================

def stop_training(controller):
    """Stop the training controller and its descendants."""

    print("\nTHERMAL CUTOFF TRIGGERED.")
    print("Stopping the training process tree.")

    try:

        # Suspend the controller first so that it cannot
        # launch another model during the interruption.

        controller.suspend()

    except psutil.NoSuchProcess:

        print("Training controller has already exited.")

        return

    # Identify workers and dataloader processes before
    # terminating the controller.

    children = controller.children(recursive=True)

    targets = [controller] + children

    for process in targets:

        try:

            process.terminate()

        except psutil.NoSuchProcess:

            continue

        except psutil.AccessDenied:

            print(
                f"Unable to terminate PID {process.pid}."
            )

    # Verify that the identified processes have exited.

    terminated, remaining = psutil.wait_procs(
        targets,
        timeout=5
    )

    for process in remaining:

        try:

            process.kill()

        except psutil.NoSuchProcess:

            continue

        except psutil.AccessDenied:

            print(
                f"Unable to stop PID {process.pid}."
            )

    terminated_again, remaining = psutil.wait_procs(
        remaining,
        timeout=5
    )

    if remaining:

        remaining_pids = [
            process.pid
            for process in remaining
        ]

        print(
            "WARNING: Some processes remain active:"
        )

        print(remaining_pids)

        print("Manual intervention is required.")

    else:

        print("Identified training processes stopped.")

    print("The laptop has not been shut down.")

    print("Do not restart training until reviewed.")


# ============================================================
# 6. MAIN MONITORING LOOP
# ============================================================

def main():

    print("=" * 60)
    print("YOLO26 THERMAL WATCHDOG")
    print("=" * 60)

    controller = find_training_controller()

    LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    log_path = (
        LOG_DIRECTORY
        / f"thermal_watchdog_{run_id}.csv"
    )

    print(f"Training controller PID: {controller.pid}")

    print(f"Warning: {WARNING_TEMPERATURE} C")

    print(
        f"Sustained cutoff: "
        f"{SUSTAINED_CUTOFF_TEMPERATURE} C "
        f"for {SUSTAINED_CUTOFF_SECONDS} seconds"
    )

    print(
        f"Immediate cutoff: "
        f"{IMMEDIATE_CUTOFF_TEMPERATURE} C"
    )

    print(f"Log file: {log_path}")

    print("\nMonitoring started.\n")

    excessive_temperature_start = None

    consecutive_read_failures = 0

    try:

        while controller.is_running():

            try:

                temperature = read_gpu_temperature()

                consecutive_read_failures = 0

            except (
                subprocess.SubprocessError,
                OSError,
                ValueError
            ) as error:

                consecutive_read_failures += 1

                excessive_temperature_start = None

                print(
                    f"WARNING: Temperature query failed: "
                    f"{error}"
                )

                write_log(
                    log_path,
                    None,
                    "sensor_read_failure"
                )

                if consecutive_read_failures >= 3:

                    print(
                        "WARNING: Thermal monitoring "
                        "is currently unavailable."
                    )

                time.sleep(SAMPLE_INTERVAL_SECONDS)

                continue

            current_time = time.perf_counter()

            timestamp = datetime.now().strftime(
                "%H:%M:%S"
            )

            status = "NORMAL"

            # Immediate thermal cutoff.

            if temperature >= IMMEDIATE_CUTOFF_TEMPERATURE:

                write_log(
                    log_path,
                    temperature,
                    "immediate_cutoff"
                )

                stop_training(controller)

                return

            # Sustained excessive temperature detection.

            if temperature >= SUSTAINED_CUTOFF_TEMPERATURE:

                if excessive_temperature_start is None:

                    excessive_temperature_start = (
                        current_time
                    )

                excessive_duration = (
                    current_time
                    - excessive_temperature_start
                )

                status = (
                    f"HIGH TEMPERATURE "
                    f"({excessive_duration:.1f} seconds)"
                )

                if excessive_duration >= SUSTAINED_CUTOFF_SECONDS:

                    write_log(
                        log_path,
                        temperature,
                        "sustained_cutoff"
                    )

                    stop_training(controller)

                    return

            else:

                excessive_temperature_start = None

                if temperature >= WARNING_TEMPERATURE:

                    status = "WARNING"

            # Record the current measurement.

            write_log(
                log_path,
                temperature,
                status
            )

            print(
                f"[{timestamp}] "
                f"GPU: {temperature:.1f} C | "
                f"{status}"
            )

            time.sleep(SAMPLE_INTERVAL_SECONDS)

        print("\nTraining controller has exited.")

        print("Watchdog monitoring completed.")

    except KeyboardInterrupt:

        print("\nWatchdog manually stopped.")

        print("Training has not been interrupted.")

    print(f"Monitoring log: {log_path}")


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()

