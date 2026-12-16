# -*- coding: utf-8 -*-
"""
@author: Kyle D Dattoo

Independent MOT20 tracking experiment.

Modes:
    --mode pilot
        Custom Nano on MOT20-01.

    --mode full
        All six models on all four annotated sequences.

Completed model-sequence combinations can be reused.
Incomplete combinations are processed again from frame 1.
"""

# ============================================================
# 1. Imports
# ============================================================

import argparse
import configparser
import csv
import hashlib
import json
import math
import subprocess
import time

from datetime import datetime
from pathlib import Path
from importlib.metadata import version

import cv2
import numpy as np
import pandas as pd
import psutil
import torch
import ultralytics
import yaml

from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace


# ============================================================
# 2. Experiment configuration
# ============================================================

DATASET_ROOT = Path(
    r"D:\YOLO26\datasets\raw\MOT20\MOT20\train"
)

MODEL_ROOT = Path(
    r"D:\YOLO26\models"
)

CUSTOM_MODEL_DIRECTORY = (
    MODEL_ROOT
    / "custom"
    / "20261214_132954"
)

OUTPUT_ROOT = Path(
    r"D:\YOLO26\runs\evaluation\mot20"
)

GROUND_TRUTH_PATH = (
    OUTPUT_ROOT
    / "ground_truth_verification"
    / "frame_occupancy.csv"
)

PREDICTION_ROOT = (
    OUTPUT_ROOT / "predictions"
)

DIAGNOSTICS_ROOT = (
    OUTPUT_ROOT / "tracking_diagnostics"
)

MODEL_PATHS = {
    "pretrained_nano": (
        MODEL_ROOT / "pretrained" / "yolo26n.pt"
    ),
    "custom_nano": (
        CUSTOM_MODEL_DIRECTORY
        / "yolo26n_crowdhuman_40ep_best.pt"
    ),
    "pretrained_small": (
        MODEL_ROOT / "pretrained" / "yolo26s.pt"
    ),
    "custom_small": (
        CUSTOM_MODEL_DIRECTORY
        / "yolo26s_crowdhuman_40ep_best.pt"
    ),
    "pretrained_medium": (
        MODEL_ROOT / "pretrained" / "yolo26m.pt"
    ),
    "custom_medium": (
        CUSTOM_MODEL_DIRECTORY
        / "yolo26m_crowdhuman_40ep_best.pt"
    ),
}

SEQUENCES = {
    "MOT20-01": 429,
    "MOT20-02": 2782,
    "MOT20-03": 2405,
    "MOT20-05": 3315,
}

DEVICE = 0
IMAGE_SIZE = 640
PRECISION_BITS = 32

TRACKING_CONFIDENCE = 0.10
COUNTING_CONFIDENCE = 0.25

MAX_DETECTIONS = 500

WARMUP_FRAMES = 5
COOLDOWN_SECONDS = 15

RESOURCE_INTERVAL_SECONDS = 2
PROGRESS_INTERVAL_FRAMES = 100

GPU_WARNING_TEMPERATURE = 85

TRACKER_CONFIGURATION_PATH = (
    Path(ultralytics.__file__).parent
    / "cfg"
    / "trackers"
    / "bytetrack.yaml"
)


# ============================================================
# 3. General utility functions
# ============================================================

def require(condition, message):
    """Stop execution when a required condition fails."""

    if not condition:
        raise RuntimeError(message)


def calculate_sha256(file_path):
    """Calculate a file fingerprint."""

    digest = hashlib.sha256()

    with file_path.open("rb") as input_file:

        while True:

            data = input_file.read(1024 * 1024)

            if not data:
                break

            digest.update(data)

    return digest.hexdigest()


def save_json(data, output_path):
    """Save JSON using a temporary file."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        json.dump(
            data,
            output_file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(output_path)


def load_json(input_path):
    """Load an existing JSON file."""

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as input_file:

        return json.load(input_file)


# ============================================================
# 4. Experiment fingerprint
# ============================================================

def prepare_experiment_configuration():
    """Record settings used by every tracking combination."""

    require(
        torch.cuda.is_available(),
        "CUDA is not available.",
    )

    require(
        TRACKER_CONFIGURATION_PATH.is_file(),
        "ByteTrack configuration was not found.",
    )

    require(
        GROUND_TRUTH_PATH.is_file(),
        "Run script 25 before script 26.",
    )

    with TRACKER_CONFIGURATION_PATH.open(
        "r",
        encoding="utf-8",
    ) as configuration_file:

        tracker_settings = yaml.safe_load(
            configuration_file
        )

    model_hashes = {}

    for model_name, model_path in MODEL_PATHS.items():

        require(
            model_path.is_file(),
            f"Missing model: {model_path}",
        )

        model_hashes[model_name] = (
            calculate_sha256(model_path)
        )

    configuration = {
        "dataset_root": str(DATASET_ROOT),
        "models": {
            name: str(path)
            for name, path in MODEL_PATHS.items()
        },
        "model_sha256": model_hashes,
        "sequences": SEQUENCES,
        "device": DEVICE,
        "gpu_name": torch.cuda.get_device_name(DEVICE),
        "image_size": IMAGE_SIZE,
        "precision_bits": PRECISION_BITS,
        "tracking_confidence": TRACKING_CONFIDENCE,
        "counting_confidence": COUNTING_CONFIDENCE,
        "max_detections": MAX_DETECTIONS,
        "warmup_frames": WARMUP_FRAMES,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "tracker": "ByteTrack",
        "tracker_settings": tracker_settings,
        "tracker_buffer_frames": int(
            tracker_settings["track_buffer"]
            ),
        "tracker_configuration_sha256": (
            calculate_sha256(
                TRACKER_CONFIGURATION_PATH
            )
        ),
        "ground_truth_sha256": (
            calculate_sha256(GROUND_TRUTH_PATH)
        ),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "trackeval_version": version("trackeval"),
        "lap_version": version("lap"),
        "script_sha256": calculate_sha256(
            Path(__file__).resolve()
        ),
    }

    configuration_text = json.dumps(
        configuration,
        sort_keys=True,
    )

    configuration["experiment_fingerprint"] = (
        hashlib.sha256(
            configuration_text.encode("utf-8")
        ).hexdigest()
    )

    configuration_path = (
        OUTPUT_ROOT
        / "tracking_experiment_configuration.json"
    )

    if configuration_path.exists():

        previous_configuration = load_json(
            configuration_path
        )

        require(
            previous_configuration[
                "experiment_fingerprint"
            ]
            == configuration[
                "experiment_fingerprint"
            ],
            (
                "Existing tracking results use a different "
                "configuration. Preserve or relocate them "
                "before starting a changed experiment."
            ),
        )

    else:

        save_json(
            configuration,
            configuration_path,
        )

    return configuration


# ============================================================
# 5. Ground-truth occupancy
# ============================================================

def load_ground_truth():
    """Load the verified frame occupancy baseline."""

    ground_truth = pd.read_csv(
        GROUND_TRUTH_PATH
    )

    require(
        len(ground_truth) == sum(SEQUENCES.values()),
        "Unexpected ground-truth frame count.",
    )

    require(
        not ground_truth.duplicated(
            subset=["sequence", "frame"]
        ).any(),
        "Duplicate ground-truth frame entries.",
    )

    sequence_counts = {}

    for sequence_name, expected_frames in SEQUENCES.items():

        sequence_data = ground_truth.loc[
            ground_truth["sequence"] == sequence_name
        ].sort_values("frame")

        require(
            np.array_equal(
                sequence_data["frame"].to_numpy(),
                np.arange(1, expected_frames + 1),
            ),
            f"Invalid frame sequence: {sequence_name}",
        )

        sequence_counts[sequence_name] = (
            sequence_data[
                "ground_truth_count"
            ].to_numpy(dtype=np.int64)
        )

    return sequence_counts


# ============================================================
# 6. Sequence metadata
# ============================================================

def load_sequence_metadata(sequence_name):
    """Load sequence information and ordered image paths."""

    sequence_directory = (
        DATASET_ROOT / sequence_name
    )

    configuration = configparser.ConfigParser()

    configuration.read(
        sequence_directory / "seqinfo.ini",
        encoding="utf-8-sig",
    )

    sequence = configuration["Sequence"]

    frame_count = sequence.getint("seqLength")
    frame_rate = sequence.getfloat("frameRate")

    image_directory = (
        sequence_directory / sequence["imDir"]
    )

    image_extension = sequence["imExt"]

    require(
        frame_count == SEQUENCES[sequence_name],
        f"Unexpected sequence length: {sequence_name}",
    )

    image_paths = [
        image_directory
        / f"{frame_number:06d}{image_extension}"
        for frame_number in range(
            1,
            frame_count + 1,
        )
    ]

    require(
        all(path.is_file() for path in image_paths),
        f"Missing images: {sequence_name}",
    )

    return {
        "sequence": sequence_name,
        "frames": frame_count,
        "fps": frame_rate,
        "width": sequence.getint("imWidth"),
        "height": sequence.getint("imHeight"),
        "image_paths": image_paths,
    }


# ============================================================
# 7. Resource monitoring
# ============================================================

def sample_resources(elapsed_seconds):
    """Sample system-wide CPU, RAM and GPU resources."""

    memory = psutil.virtual_memory()

    sample = {
        "timestamp": datetime.now().isoformat(
            timespec="milliseconds"
        ),
        "elapsed_seconds": elapsed_seconds,
        "cpu_utilization_percent": (
            psutil.cpu_percent(interval=None)
        ),
        "ram_used_gib": memory.used / 1024**3,
        "ram_utilization_percent": memory.percent,
        "gpu_utilization_percent": None,
        "gpu_memory_used_mib": None,
        "gpu_temperature_c": None,
        "gpu_power_w": None,
    }

    command = [
        "nvidia-smi",
        "-i",
        str(DEVICE),
        (
            "--query-gpu=utilization.gpu,"
            "memory.used,temperature.gpu,power.draw"
        ),
        "--format=csv,noheader,nounits",
    ]

    try:

        completed_process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        values = (
            completed_process.stdout.strip()
            .split(",")
        )

        gpu_fields = [
            "gpu_utilization_percent",
            "gpu_memory_used_mib",
            "gpu_temperature_c",
            "gpu_power_w",
        ]

        for field, value in zip(gpu_fields, values):

            try:

                numeric_value = float(value.strip())

                if math.isfinite(numeric_value):
                    sample[field] = numeric_value

            except ValueError:

                sample[field] = None

    except (
        OSError,
        subprocess.SubprocessError,
    ):

        print("WARNING: GPU resource sample unavailable.")

    temperature = sample["gpu_temperature_c"]

    if (
        temperature is not None
        and temperature >= GPU_WARNING_TEMPERATURE
    ):

        print(
            f"WARNING: GPU temperature "
            f"{temperature:.1f} C"
        )

    return sample


# ============================================================
# 8. Counting metrics
# ============================================================

def calculate_counting_metrics(
    ground_truth_counts,
    predicted_counts,
):
    """Calculate frame-level occupancy errors."""

    ground_truth_counts = np.asarray(
        ground_truth_counts,
        dtype=np.int64,
    )

    predicted_counts = np.asarray(
        predicted_counts,
        dtype=np.int64,
    )

    errors = (
        predicted_counts - ground_truth_counts
    )

    absolute_errors = np.abs(errors)

    total_ground_truth = int(
        ground_truth_counts.sum()
    )

    return {
        "frames": len(ground_truth_counts),
        "total_ground_truth": total_ground_truth,
        "total_predicted": int(
            predicted_counts.sum()
        ),
        "mean_ground_truth": float(
            ground_truth_counts.mean()
        ),
        "mean_predicted": float(
            predicted_counts.mean()
        ),
        "mae": float(absolute_errors.mean()),
        "rmse": float(
            np.sqrt(np.mean(errors.astype(float)**2))
        ),
        "mean_signed_error": float(errors.mean()),
        "median_absolute_error": float(
            np.median(absolute_errors)
        ),
        "p95_absolute_error": float(
            np.percentile(absolute_errors, 95)
        ),
        "maximum_absolute_error": int(
            absolute_errors.max()
        ),
        "exact_count_accuracy_percent": float(
            np.mean(errors == 0) * 100
        ),
        "normalized_absolute_error_percent": float(
            absolute_errors.sum()
            / total_ground_truth
            * 100
        ),
        "undercounted_frames": int(
            np.sum(errors < 0)
        ),
        "overcounted_frames": int(
            np.sum(errors > 0)
        ),
    }


# ============================================================
# 9. Image loading and model prediction
# ============================================================

def read_frame(image_path, metadata):
    """Read one original MOT20 image."""

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
        | cv2.IMREAD_IGNORE_ORIENTATION,
    )

    require(
        image is not None,
        f"Unable to read: {image_path}",
    )

    require(
        image.shape[:2]
        == (metadata["height"], metadata["width"]),
        f"Unexpected image dimensions: {image_path}",
    )

    return image


def predict_people(model, image):
    """Generate person detections before tracking."""

    results = model.predict(
        source=image,
        mode="predict",
        device=DEVICE,
        imgsz=IMAGE_SIZE,
        quantize=PRECISION_BITS,
        classes=[0],
        conf=TRACKING_CONFIDENCE,
        max_det=MAX_DETECTIONS,
        batch=1,
        rect=False,
        augment=False,
        verbose=False,
        save=False,
    )

    require(
        len(results) == 1,
        "Expected one prediction result.",
    )

    return results[0]


# ============================================================
# 10. Output locations and resume verification
# ============================================================

def get_output_paths(model_name, sequence_name):
    """Prepare paths for one model-sequence combination."""

    prediction_directory = (
        PREDICTION_ROOT / model_name / "data"
    )

    diagnostics_directory = (
        DIAGNOSTICS_ROOT
        / model_name
        / sequence_name
    )

    prediction_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    diagnostics_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return {
        "predictions": (
            prediction_directory
            / f"{sequence_name}.txt"
        ),
        "frames": (
            diagnostics_directory
            / "frame_results.csv"
        ),
        "resources": (
            diagnostics_directory
            / "resources.csv"
        ),
        "summary": (
            diagnostics_directory
            / "sequence_summary.json"
        ),
    }


def load_completed_summary(paths, configuration):
    """Reuse only complete and fingerprint-matched outputs."""

    if not paths["summary"].is_file():
        return None

    summary = load_json(paths["summary"])

    require(
        summary.get("experiment_fingerprint")
        == configuration["experiment_fingerprint"],
        "Completed result configuration mismatch.",
    )

    if not summary.get("successful"):
        return None

    for output_name in [
        "predictions",
        "frames",
        "resources",
    ]:

        require(
            paths[output_name].is_file(),
            f"Missing completed output: {output_name}",
        )

        require(
            calculate_sha256(paths[output_name])
            == summary["output_sha256"][output_name],
            f"Completed output changed: {output_name}",
        )

    return summary


# ============================================================
# 11. Track one complete sequence
# ============================================================

def track_sequence(
    model_name,
    sequence_name,
    configuration,
    ground_truth_counts,
):
    """Generate detections, tracks and MOT-format output."""

    paths = get_output_paths(
        model_name,
        sequence_name,
    )

    completed_summary = load_completed_summary(
        paths,
        configuration,
    )

    if completed_summary is not None:

        print(
            f"SKIPPING COMPLETED: "
            f"{model_name} / {sequence_name}"
        )

        return completed_summary

    metadata = load_sequence_metadata(
        sequence_name
    )

    print("\n" + "=" * 65)
    print(f"MODEL: {model_name}")
    print(f"SEQUENCE: {sequence_name}")
    print(f"FRAMES: {metadata['frames']:,}")
    print("=" * 65)

    model = YOLO(
        str(MODEL_PATHS[model_name])
    )

    # Warm up detection only. No tracker state is created
    # until after the warmup has finished.

    warmup_image = read_frame(
        metadata["image_paths"][0],
        metadata,
    )

    for _ in range(WARMUP_FRAMES):

        warmup_result = predict_people(
            model,
            warmup_image,
        )

    torch.cuda.synchronize(DEVICE)

    backend = model.predictor.model

    require(
        torch.device(backend.device)
        == torch.device("cuda:0"),
        "Inference backend is not CUDA:0.",
    )

    require(
        not bool(backend.fp16),
        "Unexpected FP16 inference backend.",
    )

    require(
        warmup_result.boxes.data.device.type == "cuda",
        "Prediction boxes are not on CUDA.",
    )

    del warmup_result
    del warmup_image

    # Use the installed ByteTrack configuration.
    # Ultralytics 8.4.220 uses a frame-based tracking
    # buffer directly, without a frame_rate argument.
    
    tracker_arguments = IterableSimpleNamespace(
        **configuration["tracker_settings"]
    )
    
    tracker_arguments.device = backend.device
    
    tracker = BYTETracker(
        args=tracker_arguments,
    )
    
    tracker.reset()

    frame_records = []
    resource_records = []
    track_ids = set()

    total_tracking_rows = 0
    maximum_raw_detections = 0
    frames_at_detection_limit = 0

    torch.cuda.reset_peak_memory_stats(DEVICE)

    psutil.cpu_percent(interval=None)

    sequence_start = time.perf_counter()

    last_resource_sample = (
        -RESOURCE_INTERVAL_SECONDS
    )

    temporary_prediction_path = (
        paths["predictions"].with_suffix(".txt.partial")
    )

    with temporary_prediction_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as prediction_file:

        prediction_writer = csv.writer(
            prediction_file,
            lineterminator="\n",
        )

        for frame_number, image_path in enumerate(
            metadata["image_paths"],
            start=1,
        ):

            frame_start = time.perf_counter()

            # ------------------------------------------------
            # A. Decode the current frame
            # ------------------------------------------------

            image = read_frame(
                image_path,
                metadata,
            )

            decode_seconds = (
                time.perf_counter() - frame_start
            )

            # ------------------------------------------------
            # B. Person detection
            # ------------------------------------------------

            torch.cuda.synchronize(DEVICE)

            prediction_start = time.perf_counter()

            result = predict_people(
                model,
                image,
            )

            torch.cuda.synchronize(DEVICE)

            prediction_seconds = (
                time.perf_counter()
                - prediction_start
            )

            detection_boxes = (
                result.boxes.cpu().numpy()
            )

            raw_detection_count = len(
                detection_boxes
            )

            require(
                raw_detection_count <= MAX_DETECTIONS,
                "Unexpected detection count.",
            )

            require(
                np.isfinite(detection_boxes.data).all(),
                "Non-finite detection output.",
            )

            require(
                np.all(detection_boxes.cls == 0),
                "Unexpected non-person detection.",
            )

            detection_count = int(
                np.sum(
                    detection_boxes.conf
                    >= COUNTING_CONFIDENCE
                )
            )

            maximum_raw_detections = max(
                maximum_raw_detections,
                raw_detection_count,
            )

            if raw_detection_count == MAX_DETECTIONS:

                frames_at_detection_limit += 1

            # ------------------------------------------------
            # C. ByteTrack association
            # ------------------------------------------------

            tracking_start = time.perf_counter()

            # Update on EVERY frame, including frames
            # without detections, so tracker time advances.

            tracks = tracker.update(
                detection_boxes,
                image,
            )

            tracks = np.asarray(tracks)

            tracking_seconds = (
                time.perf_counter()
                - tracking_start
            )

            tracking_count = len(tracks)

            frame_track_ids = set()

            # ------------------------------------------------
            # D. Export MOTChallenge-format predictions
            # ------------------------------------------------

            for track in tracks:

                require(
                    len(track) == 8,
                    (
                        "Unexpected ByteTrack output format. "
                        "Expected eight columns."
                    ),
                )

                require(
                    np.isfinite(track).all(),
                    "Non-finite tracking output.",
                )

                x1, y1, x2, y2 = (
                    float(value)
                    for value in track[:4]
                )

                identity = int(track[4])
                confidence = float(track[5])
                class_id = int(track[6])

                width = x2 - x1
                height = y2 - y1

                require(
                    identity > 0
                    and track[4] == identity,
                    "Invalid track identity.",
                )

                require(
                    identity not in frame_track_ids,
                    "Duplicate track identity in frame.",
                )

                require(
                    width > 0 and height > 0,
                    "Invalid tracking bounding box.",
                )

                require(
                    class_id == 0,
                    "Unexpected tracking class.",
                )

                require(
                    0 <= confidence <= 1,
                    "Invalid tracking confidence.",
                )

                frame_track_ids.add(identity)
                track_ids.add(identity)

                # MOT uses one-based image coordinates.
                # YOLO returns zero-based image coordinates.

                prediction_writer.writerow([
                    frame_number,
                    identity,
                    f"{x1 + 1:.6f}",
                    f"{y1 + 1:.6f}",
                    f"{width:.6f}",
                    f"{height:.6f}",
                    f"{confidence:.8f}",
                    -1,
                    -1,
                    -1,
                ])

                total_tracking_rows += 1

            # ------------------------------------------------
            # E. Frame-level occupancy and timing
            # ------------------------------------------------

            ground_truth_count = int(
                ground_truth_counts[frame_number - 1]
            )

            frame_seconds = (
                time.perf_counter() - frame_start
            )

            frame_records.append({
                "model": model_name,
                "sequence": sequence_name,
                "frame": frame_number,
                "timestamp_seconds": (
                    (frame_number - 1)
                    / metadata["fps"]
                ),
                "ground_truth_count": ground_truth_count,
                "raw_detection_count": raw_detection_count,
                "detection_count": detection_count,
                "tracking_count": tracking_count,
                "detection_error": (
                    detection_count - ground_truth_count
                ),
                "tracking_error": (
                    tracking_count - ground_truth_count
                ),
                "decode_ms": decode_seconds * 1000,
                "prediction_ms": prediction_seconds * 1000,
                "tracking_ms": tracking_seconds * 1000,
                "frame_processing_ms": frame_seconds * 1000,
            })

            # ------------------------------------------------
            # F. Resource monitoring and progress
            # ------------------------------------------------

            elapsed_seconds = (
                time.perf_counter() - sequence_start
            )

            if (
                elapsed_seconds - last_resource_sample
                >= RESOURCE_INTERVAL_SECONDS
            ):

                resource_records.append(
                    sample_resources(elapsed_seconds)
                )

                last_resource_sample = elapsed_seconds

            if (
                frame_number % PROGRESS_INTERVAL_FRAMES == 0
                or frame_number == metadata["frames"]
            ):

                elapsed_seconds = (
                    time.perf_counter() - sequence_start
                )

                processing_fps = (
                    frame_number / elapsed_seconds
                )

                print(
                    f"Frame {frame_number:,}/"
                    f"{metadata['frames']:,} | "
                    f"GT: {ground_truth_count} | "
                    f"Detections: {detection_count} | "
                    f"Tracks: {tracking_count} | "
                    f"{processing_fps:.2f} FPS"
                )

            del result
            del detection_boxes

    torch.cuda.synchronize(DEVICE)

    elapsed_seconds = (
        time.perf_counter() - sequence_start
    )

    peak_allocated_vram_mib = (
        torch.cuda.max_memory_allocated(DEVICE)
        / 1024**2
    )

    # ========================================================
    # 12. Sequence results and consistency checks
    # ========================================================

    frame_table = pd.DataFrame(
        frame_records
    )

    resource_table = pd.DataFrame(
        resource_records
    )

    detection_metrics = calculate_counting_metrics(
        frame_table["ground_truth_count"],
        frame_table["detection_count"],
    )

    tracking_metrics = calculate_counting_metrics(
        frame_table["ground_truth_count"],
        frame_table["tracking_count"],
    )

    with temporary_prediction_path.open(
        "r",
        encoding="utf-8",
    ) as prediction_file:

        exported_rows = sum(
            1 for _ in prediction_file
        )

    checks = {
        "all_frames_processed": (
            len(frame_table) == metadata["frames"]
        ),
        "correct_frame_order": bool(
            np.array_equal(
                frame_table["frame"].to_numpy(),
                np.arange(
                    1,
                    metadata["frames"] + 1,
                ),
            )
        ),
        "ground_truth_agreement": bool(
            np.array_equal(
                frame_table[
                    "ground_truth_count"
                ].to_numpy(),
                ground_truth_counts,
            )
        ),
        "tracking_row_count": (
            total_tracking_rows
            == int(frame_table["tracking_count"].sum())
        ),
        "exported_row_count": (
            exported_rows == total_tracking_rows
        ),
        "detection_threshold_consistency": bool(
            (
                frame_table["detection_count"]
                <= frame_table["raw_detection_count"]
            ).all()
        ),
        "nonnegative_counts": bool(
            (
                frame_table[
                    [
                        "ground_truth_count",
                        "detection_count",
                        "tracking_count",
                    ]
                ] >= 0
            ).all().all()
        ),
        "resource_samples_present": (
            not resource_table.empty
        ),
    }

    require(
        all(checks.values()),
        f"Sequence checks failed: {checks}",
    )

    # Publish final files only after the checks pass.

    temporary_prediction_path.replace(
        paths["predictions"]
    )

    frame_table.to_csv(
        paths["frames"],
        index=False,
    )

    resource_table.to_csv(
        paths["resources"],
        index=False,
    )

    resource_summary = {}

    resource_fields = [
        "cpu_utilization_percent",
        "ram_used_gib",
        "ram_utilization_percent",
        "gpu_utilization_percent",
        "gpu_memory_used_mib",
        "gpu_temperature_c",
        "gpu_power_w",
    ]

    for field in resource_fields:

        valid_values = (
            resource_table[field].dropna()
        )

        resource_summary[field] = {
            "valid_samples": len(valid_values),
            "mean": (
                float(valid_values.mean())
                if len(valid_values) else None
            ),
            "maximum": (
                float(valid_values.max())
                if len(valid_values) else None
            ),
        }

    summary = {
        "model": model_name,
        "sequence": sequence_name,
        "frames": metadata["frames"],
        "source_fps": metadata["fps"],
        "elapsed_seconds": elapsed_seconds,
        "processing_fps": (
            metadata["frames"] / elapsed_seconds
        ),
        "realtime_percent": (
            metadata["frames"]
            / elapsed_seconds
            / metadata["fps"]
            * 100
        ),
        "mean_decode_ms": float(
            frame_table["decode_ms"].mean()
        ),
        "mean_prediction_ms": float(
            frame_table["prediction_ms"].mean()
        ),
        "mean_tracking_ms": float(
            frame_table["tracking_ms"].mean()
        ),
        "mean_frame_processing_ms": float(
            frame_table["frame_processing_ms"].mean()
        ),
        "p95_frame_processing_ms": float(
            frame_table[
                "frame_processing_ms"
            ].quantile(0.95)
        ),
        "peak_allocated_vram_mib": (
            peak_allocated_vram_mib
        ),
        "unique_track_ids": len(track_ids),
        "total_tracking_rows": total_tracking_rows,
        "maximum_raw_detections": maximum_raw_detections,
        "frames_at_detection_limit": (
            frames_at_detection_limit
        ),
        "detection_counting_metrics": detection_metrics,
        "tracking_counting_metrics": tracking_metrics,
        "resources": resource_summary,
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "experiment_fingerprint": (
            configuration["experiment_fingerprint"]
        ),
        "output_sha256": {
            name: calculate_sha256(paths[name])
            for name in [
                "predictions",
                "frames",
                "resources",
            ]
        },
        "successful": True,
    }

    # The summary is the final completion marker.

    save_json(
        summary,
        paths["summary"],
    )

    print("\nSEQUENCE COMPLETE")
    print(f"Elapsed seconds: {elapsed_seconds:.2f}")
    print(
        f"Processing FPS: "
        f"{summary['processing_fps']:.2f}"
    )
    print(
        f"Unique track identities: "
        f"{len(track_ids):,}"
    )
    print(
        f"Exported tracking rows: "
        f"{total_tracking_rows:,}"
    )
    print(
        f"Detection counting MAE: "
        f"{detection_metrics['mae']:.4f}"
    )
    print(
        f"Tracking counting MAE: "
        f"{tracking_metrics['mae']:.4f}"
    )
    print(
        f"Internal checks: "
        f"{sum(checks.values())}/{len(checks)}"
    )
    print(
        f"Predictions: {paths['predictions']}"
    )

    del tracker
    del model

    torch.cuda.empty_cache()

    return summary


# ============================================================
# 13. Pilot and full experiment controller
# ============================================================

def main():
    """Run the requested tracking experiment."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        required=True,
    )

    arguments = parser.parse_args()

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    configuration = (
        prepare_experiment_configuration()
    )

    ground_truth = load_ground_truth()

    if arguments.mode == "pilot":

        combinations = [
            ("custom_nano", "MOT20-01")
        ]

    else:

        combinations = [
            (model_name, sequence_name)
            for model_name in MODEL_PATHS
            for sequence_name in SEQUENCES
        ]

    total_requested_frames = sum(
        SEQUENCES[sequence_name]
        for _, sequence_name in combinations
    )

    print("=" * 65)
    print("MOT20 TRACKING EXPERIMENT")
    print("=" * 65)

    print(f"Mode: {arguments.mode}")
    print(
        f"GPU: {configuration['gpu_name']}"
    )
    print(
        f"Requested combinations: "
        f"{len(combinations)}"
    )
    print(
        f"Requested frame evaluations: "
        f"{total_requested_frames:,}"
    )

    experiment_start = time.perf_counter()

    summaries = []

    for combination_index, combination in enumerate(
        combinations,
        start=1,
    ):

        model_name, sequence_name = combination

        print(
            f"\nCOMBINATION "
            f"{combination_index}/{len(combinations)}"
        )

        paths = get_output_paths(
            model_name,
            sequence_name,
        )

        already_completed = (
            load_completed_summary(
                paths,
                configuration,
            ) is not None
        )

        summary = track_sequence(
            model_name,
            sequence_name,
            configuration,
            ground_truth[sequence_name],
        )

        summaries.append(summary)

        save_json(
            summaries,
            OUTPUT_ROOT
            / f"{arguments.mode}_tracking_summary.json",
        )

        if (
            not already_completed
            and combination_index < len(combinations)
        ):

            print(
                f"Cooldown: {COOLDOWN_SECONDS} seconds"
            )

            time.sleep(COOLDOWN_SECONDS)

    comparison_rows = []

    for summary in summaries:

        comparison_rows.append({
            "model": summary["model"],
            "sequence": summary["sequence"],
            "frames": summary["frames"],
            "processing_fps": summary["processing_fps"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "unique_track_ids": summary["unique_track_ids"],
            "detection_mae": summary[
                "detection_counting_metrics"
            ]["mae"],
            "tracking_mae": summary[
                "tracking_counting_metrics"
            ]["mae"],
            "detection_rmse": summary[
                "detection_counting_metrics"
            ]["rmse"],
            "tracking_rmse": summary[
                "tracking_counting_metrics"
            ]["rmse"],
            "peak_allocated_vram_mib": summary[
                "peak_allocated_vram_mib"
            ],
        })

    comparison_table = pd.DataFrame(
        comparison_rows
    )

    comparison_table.to_csv(
        OUTPUT_ROOT
        / f"{arguments.mode}_tracking_comparison.csv",
        index=False,
    )

    elapsed_seconds = (
        time.perf_counter() - experiment_start
    )

    final_summary = {
        "mode": arguments.mode,
        "requested_combinations": len(combinations),
        "completed_combinations": len(summaries),
        "total_frame_evaluations": sum(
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
        "current_invocation_seconds": elapsed_seconds,
        "successful": True,
    }

    save_json(
        final_summary,
        OUTPUT_ROOT
        / f"{arguments.mode}_final_summary.json",
    )

    print("\n" + "=" * 65)
    print("FINAL TRACKING EXPERIMENT SUMMARY")
    print("=" * 65)

    print(
        comparison_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(
        f"\nCompleted combinations: "
        f"{len(summaries)}/{len(combinations)}"
    )

    print(
        f"Total frame evaluations: "
        f"{final_summary['total_frame_evaluations']:,}"
    )

    print(
        f"Internal checks: "
        f"{final_summary['checks_passed']}/"
        f"{final_summary['checks_total']}"
    )

    print(
        f"Current invocation minutes: "
        f"{elapsed_seconds / 60:.2f}"
    )

    print(f"Output directory: {OUTPUT_ROOT}")

    print("\nTRACKING EXPERIMENT COMPLETE.")


# ============================================================
# 14. Script entry point
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nExperiment interrupted. "
            "Completed combinations have been preserved."
        )

        raise SystemExit(130)

