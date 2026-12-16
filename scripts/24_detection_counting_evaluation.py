# -*- coding: utf-8 -*-
"""
@author: Kyle D Dattoo

Comparative detection and crowd counting evaluation.

Evaluate six YOLO26 models on the same CrowdHuman
validation subset.

Outputs:
    - Detection accuracy
    - Counting accuracy
    - Per-image counting results
    - Crowd-size-specific counting results
    - Inference timings
    - Comparative figures
    - Experiment configuration

No model training is performed.
"""

# ============================================================
# 1. Imports
# ============================================================

import gc
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import ultralytics

from ultralytics import YOLO


# ============================================================
# 2. Configuration
# ============================================================

DATASET_DIRECTORY = Path(
    r"D:\YOLO26\datasets\prepared"
    r"\CrowdHuman_5000_1000_seed42"
)

IMAGE_DIRECTORY = DATASET_DIRECTORY / "images" / "val"
LABEL_DIRECTORY = DATASET_DIRECTORY / "labels" / "val"

PRETRAINED_DIRECTORY = Path(
    r"D:\YOLO26\models\pretrained"
)

CUSTOM_DIRECTORY = Path(
    r"D:\YOLO26\models\custom\20261214_132954"
)

OUTPUT_ROOT = Path(
    r"D:\YOLO26\runs\evaluation\detection_counting"
)

VERIFICATION_PATH = Path(
    r"D:\YOLO26\runs\evaluation\model_verification"
    r"\model_verification_summary.json"
)

DEVICE = 0
IMAGE_SIZE = 640
BATCH_SIZE = 8
PRECISION = 32

DETECTION_CONFIDENCE = 0.001
COUNTING_CONFIDENCE = 0.25

MAX_DETECTIONS = 500
WARMUP_ITERATIONS = 3
COOLDOWN_SECONDS = 15

EXPECTED_IMAGES = 1000
EXPECTED_PEOPLE = 22512

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)

MODEL_CONFIGURATIONS = [
    (
        "pretrained_nano",
        PRETRAINED_DIRECTORY / "yolo26n.pt",
    ),
    (
        "custom_nano",
        CUSTOM_DIRECTORY / "yolo26n_crowdhuman_40ep_best.pt",
    ),
    (
        "pretrained_small",
        PRETRAINED_DIRECTORY / "yolo26s.pt",
    ),
    (
        "custom_small",
        CUSTOM_DIRECTORY / "yolo26s_crowdhuman_40ep_best.pt",
    ),
    (
        "pretrained_medium",
        PRETRAINED_DIRECTORY / "yolo26m.pt",
    ),
    (
        "custom_medium",
        CUSTOM_DIRECTORY / "yolo26m_crowdhuman_40ep_best.pt",
    ),
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}


# ============================================================
# 3. General utility functions
# ============================================================

def save_json(data, output_path):
    """Save a dictionary as a formatted JSON file."""

    temporary_path = output_path.with_suffix(".tmp")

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


def load_verified_models():
    """Load the previously verified model information."""

    with VERIFICATION_PATH.open(
        "r",
        encoding="utf-8",
    ) as input_file:
        verification_summary = json.load(input_file)

    verified_models = {}

    for model_record in verification_summary["models"]:
        if not model_record["successful"]:
            raise RuntimeError(
                f"Unverified model: {model_record['model']}"
            )

        verified_models[model_record["model"]] = model_record

    if len(verified_models) != 6:
        raise RuntimeError(
            "Expected six successfully verified models."
        )

    return verified_models


def synchronize_gpu():
    """Wait for queued CUDA operations to finish."""

    torch.cuda.synchronize(DEVICE)


# ============================================================
# 4. Dataset discovery and annotation loading
# ============================================================

def discover_images():
    """Return the validation images in a consistent order."""

    image_paths = sorted(
        image_path
        for image_path in IMAGE_DIRECTORY.rglob("*")
        if image_path.is_file()
        and image_path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(image_paths) != EXPECTED_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_IMAGES} images, "
            f"found {len(image_paths)}."
        )

    image_stems = {
        image_path.stem
        for image_path in image_paths
    }

    if len(image_stems) != len(image_paths):
        raise ValueError("Duplicate image identifiers found.")

    return image_paths


def load_ground_truth(image_path):
    """
    Load normalized YOLO annotations.

    Convert center-based coordinates into normalized
    corner coordinates: x1, y1, x2, y2.
    """

    relative_path = image_path.relative_to(IMAGE_DIRECTORY)

    label_path = (
        LABEL_DIRECTORY
        / relative_path.with_suffix(".txt")
    )

    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    ground_truth_boxes = []

    with label_path.open(
        "r",
        encoding="utf-8",
    ) as label_file:

        for line in label_file:
            line = line.strip()

            if not line:
                continue

            values = line.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid annotation: {label_path}"
                )

            class_id = int(values[0])

            if class_id != 0:
                raise ValueError(
                    f"Unexpected class: {label_path}"
                )

            center_x, center_y, width, height = map(
                float,
                values[1:],
            )

            coordinates = np.array(
                [center_x, center_y, width, height]
            )

            if not np.all(np.isfinite(coordinates)):
                raise ValueError(
                    f"Non-finite annotation: {label_path}"
                )

            if width <= 0 or height <= 0:
                raise ValueError(
                    f"Invalid box dimensions: {label_path}"
                )

            x1 = center_x - width / 2
            y1 = center_y - height / 2
            x2 = center_x + width / 2
            y2 = center_y + height / 2

            box = np.array([x1, y1, x2, y2])

            if np.any(box < -1e-6):
                raise ValueError(
                    f"Box outside image: {label_path}"
                )

            if np.any(box > 1 + 1e-6):
                raise ValueError(
                    f"Box outside image: {label_path}"
                )

            ground_truth_boxes.append(
                np.clip(box, 0.0, 1.0)
            )

    return np.asarray(
        ground_truth_boxes,
        dtype=np.float32,
    ).reshape(-1, 4)


def prepare_ground_truth(image_paths):
    """Load and verify all ground-truth annotations."""

    ground_truth = {}

    for image_path in image_paths:
        ground_truth[image_path.stem] = load_ground_truth(
            image_path
        )

    total_people = sum(
        len(boxes)
        for boxes in ground_truth.values()
    )

    if total_people != EXPECTED_PEOPLE:
        raise ValueError(
            f"Expected {EXPECTED_PEOPLE} people, "
            f"found {total_people}."
        )

    print(f"Validation images: {len(image_paths):,}")
    print(f"Ground-truth people: {total_people:,}")
    print("Dataset verification: PASS")

    return ground_truth


# ============================================================
# 5. Bounding-box IoU calculation
# ============================================================

def calculate_iou_matrix(predicted_boxes, ground_truth_boxes):
    """
    Calculate intersection over union for every
    prediction and ground-truth box pair.
    """

    number_of_predictions = len(predicted_boxes)
    number_of_targets = len(ground_truth_boxes)

    if number_of_predictions == 0 or number_of_targets == 0:
        return np.zeros(
            (number_of_predictions, number_of_targets),
            dtype=np.float32,
        )

    intersection_top_left = np.maximum(
        predicted_boxes[:, None, :2],
        ground_truth_boxes[None, :, :2],
    )

    intersection_bottom_right = np.minimum(
        predicted_boxes[:, None, 2:],
        ground_truth_boxes[None, :, 2:],
    )

    intersection_dimensions = np.maximum(
        intersection_bottom_right - intersection_top_left,
        0,
    )

    intersection_area = (
        intersection_dimensions[:, :, 0]
        * intersection_dimensions[:, :, 1]
    )

    predicted_dimensions = np.maximum(
        predicted_boxes[:, 2:] - predicted_boxes[:, :2],
        0,
    )

    ground_truth_dimensions = np.maximum(
        ground_truth_boxes[:, 2:] - ground_truth_boxes[:, :2],
        0,
    )

    predicted_area = (
        predicted_dimensions[:, 0]
        * predicted_dimensions[:, 1]
    )

    ground_truth_area = (
        ground_truth_dimensions[:, 0]
        * ground_truth_dimensions[:, 1]
    )

    union_area = (
        predicted_area[:, None]
        + ground_truth_area[None, :]
        - intersection_area
    )

    iou_matrix = np.divide(
        intersection_area,
        union_area,
        out=np.zeros_like(intersection_area),
        where=union_area > 0,
    )

    return iou_matrix


# ============================================================
# 6. Detection matching
# ============================================================

def match_detections(
    predicted_boxes,
    confidence_scores,
    ground_truth_boxes,
):
    """
    Match predictions to ground truth independently
    at each IoU threshold.

    Predictions are processed in descending confidence
    order. Each ground-truth box can be matched once.
    """

    number_of_predictions = len(predicted_boxes)

    true_positives = np.zeros(
        (
            number_of_predictions,
            len(IOU_THRESHOLDS),
        ),
        dtype=bool,
    )

    if number_of_predictions == 0:
        return true_positives

    if len(ground_truth_boxes) == 0:
        return true_positives

    iou_matrix = calculate_iou_matrix(
        predicted_boxes,
        ground_truth_boxes,
    )

    confidence_order = np.argsort(
        -confidence_scores,
        kind="stable",
    )

    for threshold_index, iou_threshold in enumerate(
        IOU_THRESHOLDS
    ):

        matched_targets = np.zeros(
            len(ground_truth_boxes),
            dtype=bool,
        )

        for prediction_index in confidence_order:

            available_targets = np.flatnonzero(
                (~matched_targets)
                & (
                    iou_matrix[prediction_index]
                    >= iou_threshold
                )
            )

            if len(available_targets) == 0:
                continue

            available_ious = iou_matrix[
                prediction_index,
                available_targets,
            ]

            best_target_index = available_targets[
                np.argmax(available_ious)
            ]

            matched_targets[best_target_index] = True

            true_positives[
                prediction_index,
                threshold_index,
            ] = True

    return true_positives


# ============================================================
# 7. Average precision calculation
# ============================================================

def calculate_average_precision(
    true_positive_flags,
    confidence_scores,
    total_ground_truth,
):
    """
    Calculate interpolated AP using 101 recall points.

    Matching is confidence-ordered and one-to-one.
    """

    if len(confidence_scores) == 0:
        return 0.0

    confidence_order = np.argsort(
        -confidence_scores,
        kind="stable",
    )

    sorted_true_positives = true_positive_flags[
        confidence_order
    ].astype(np.int64)

    cumulative_true_positives = np.cumsum(
        sorted_true_positives
    )

    cumulative_false_positives = np.cumsum(
        1 - sorted_true_positives
    )

    recall = (
        cumulative_true_positives
        / total_ground_truth
    )

    precision = (
        cumulative_true_positives
        / (
            cumulative_true_positives
            + cumulative_false_positives
        )
    )

    precision_envelope = np.maximum.accumulate(
        precision[::-1]
    )[::-1]

    recall_points = np.linspace(
        0.0,
        1.0,
        101,
    )

    interpolated_precision = np.zeros(
        len(recall_points)
    )

    for point_index, recall_point in enumerate(
        recall_points
    ):

        matching_indices = np.flatnonzero(
            recall >= recall_point
        )

        if len(matching_indices) > 0:
            interpolated_precision[point_index] = (
                precision_envelope[matching_indices[0]]
            )

    return float(
        np.mean(interpolated_precision)
    )


def calculate_detection_metrics(
    all_true_positives,
    all_confidences,
    total_ground_truth,
):
    """Calculate AP and fixed-threshold detection metrics."""

    average_precisions = []

    for threshold_index in range(len(IOU_THRESHOLDS)):

        average_precision = calculate_average_precision(
            all_true_positives[:, threshold_index],
            all_confidences,
            total_ground_truth,
        )

        average_precisions.append(average_precision)

    operational_mask = (
        all_confidences >= COUNTING_CONFIDENCE
    )

    operational_matches = all_true_positives[
        operational_mask,
        0,
    ]

    true_positives = int(
        np.sum(operational_matches)
    )

    false_positives = int(
        len(operational_matches) - true_positives
    )

    false_negatives = (
        total_ground_truth - true_positives
    )

    predicted_people = (
        true_positives + false_positives
    )

    if predicted_people > 0:
        precision = true_positives / predicted_people
    else:
        precision = 0.0

    recall = true_positives / total_ground_truth

    if precision + recall > 0:
        f1_score = (
            2 * precision * recall
            / (precision + recall)
        )
    else:
        f1_score = 0.0

    metrics = {
        "precision_at_025": float(precision),
        "recall_at_025": float(recall),
        "f1_at_025": float(f1_score),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "ap50": average_precisions[0],
        "ap75": average_precisions[5],
        "ap50_95": float(
            np.mean(average_precisions)
        ),
    }

    for iou_threshold, average_precision in zip(
        IOU_THRESHOLDS,
        average_precisions,
    ):

        metric_name = f"ap_iou_{iou_threshold:.2f}"

        metrics[metric_name] = average_precision

    return metrics


# ============================================================
# 8. Counting accuracy metrics
# ============================================================

def calculate_counting_metrics(frame_results):
    """Calculate counting errors across evaluated images."""

    actual_counts = frame_results[
        "ground_truth_count"
    ].to_numpy(dtype=np.float64)

    predicted_counts = frame_results[
        "predicted_count"
    ].to_numpy(dtype=np.float64)

    errors = predicted_counts - actual_counts

    absolute_errors = np.abs(errors)
    squared_errors = np.square(errors)

    total_actual = float(np.sum(actual_counts))
    total_predicted = float(np.sum(predicted_counts))

    metrics = {
        "images": int(len(frame_results)),
        "total_ground_truth": int(total_actual),
        "total_predicted": int(total_predicted),
        "mean_ground_truth_count": float(
            np.mean(actual_counts)
        ),
        "mean_predicted_count": float(
            np.mean(predicted_counts)
        ),
        "mae": float(np.mean(absolute_errors)),
        "rmse": float(
            np.sqrt(np.mean(squared_errors))
        ),
        "mean_signed_error": float(np.mean(errors)),
        "median_absolute_error": float(
            np.median(absolute_errors)
        ),
        "p95_absolute_error": float(
            np.percentile(absolute_errors, 95)
        ),
        "maximum_absolute_error": int(
            np.max(absolute_errors)
        ),
        "exact_count_accuracy_percent": float(
            np.mean(errors == 0) * 100
        ),
        "undercounted_images": int(
            np.sum(errors < 0)
        ),
        "overcounted_images": int(
            np.sum(errors > 0)
        ),
        "exact_count_images": int(
            np.sum(errors == 0)
        ),
        "normalized_absolute_error_percent": float(
            np.sum(absolute_errors)
            / total_actual
            * 100
        ),
    }

    return metrics


# ============================================================
# 9. Crowd-size-specific evaluation
# ============================================================

def evaluate_crowd_sizes(frame_results, model_name):
    """Compare counting errors across crowd sizes."""

    crowd_categories = [
        ("1-10", 1, 10),
        ("11-25", 11, 25),
        ("26-50", 26, 50),
        ("51-100", 51, 100),
        ("101+", 101, float("inf")),
    ]

    category_results = []

    for category_name, minimum_count, maximum_count in (
        crowd_categories
    ):

        selected_images = frame_results[
            (
                frame_results["ground_truth_count"]
                >= minimum_count
            )
            & (
                frame_results["ground_truth_count"]
                <= maximum_count
            )
        ]

        if selected_images.empty:
            continue

        metrics = calculate_counting_metrics(
            selected_images
        )

        metrics["model"] = model_name
        metrics["crowd_category"] = category_name

        category_results.append(metrics)

    return category_results


# ============================================================
# 10. Model inference configuration
# ============================================================

def predict_images(model, images):
    """Run person-only inference using fixed settings."""

    return model.predict(
        source=images,
        device=DEVICE,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        classes=[0],
        conf=DETECTION_CONFIDENCE,
        max_det=MAX_DETECTIONS,
        quantize=PRECISION,
        augment=False,
        rect=False,
        verbose=False,
        save=False,
    )


def verify_inference_backend(model):
    """Verify CUDA placement and configured precision."""

    inference_backend = model.predictor.model

    backend_device = torch.device(
        inference_backend.device
    )

    if backend_device.type != "cuda":
        raise RuntimeError(
            "Inference backend is not using CUDA."
        )

    if inference_backend.fp16:
        raise RuntimeError(
            "Inference backend is unexpectedly using FP16."
        )


def read_image(image_path):
    """Read an image without EXIF orientation changes."""

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
        | cv2.IMREAD_IGNORE_ORIENTATION,
    )

    if image is None:
        raise RuntimeError(
            f"Unable to read image: {image_path}"
        )

    return image


# ============================================================
# 11. Individual model evaluation
# ============================================================

def evaluate_model(
    model_name,
    model_path,
    image_paths,
    ground_truth,
    model_directory,
    verified_model,
):
    """Evaluate one model on the complete validation set."""

    print("\n" + "=" * 70)
    print(f"EVALUATING: {model_name}")
    print("=" * 70)

    model_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    model = YOLO(str(model_path))

    # Warm up the inference backend using a full batch.

    warmup_images = [
        read_image(image_path)
        for image_path in image_paths[:BATCH_SIZE]
    ]

    print("Warming up inference backend...")

    for _ in range(WARMUP_ITERATIONS):
        warmup_results = predict_images(
            model,
            warmup_images,
        )

        synchronize_gpu()

        del warmup_results

    verify_inference_backend(model)

    del warmup_images

    print("CUDA backend verification: PASS")

    image_records = []
    all_confidences = []
    all_true_positives = []

    prediction_times = []
    inference_times = []

    total_prediction_seconds = 0.0

    maximum_observed_detections = 0
    images_at_requested_limit = 0
    images_at_or_above_300 = 0

    torch.cuda.reset_peak_memory_stats(DEVICE)

    evaluation_start = time.perf_counter()

    # Process validation images in fixed-size batches.

    for batch_start in range(
        0,
        len(image_paths),
        BATCH_SIZE,
    ):

        batch_paths = image_paths[
            batch_start:batch_start + BATCH_SIZE
        ]

        batch_images = [
            read_image(image_path)
            for image_path in batch_paths
        ]

        synchronize_gpu()

        prediction_start = time.perf_counter()

        prediction_results = predict_images(
            model,
            batch_images,
        )

        synchronize_gpu()

        batch_prediction_seconds = (
            time.perf_counter() - prediction_start
        )

        total_prediction_seconds += (
            batch_prediction_seconds
        )

        if len(prediction_results) != len(batch_paths):
            raise RuntimeError(
                "Prediction batch size mismatch."
            )

        per_image_prediction_ms = (
            batch_prediction_seconds
            / len(batch_paths)
            * 1000
        )

        # Evaluate each image in the batch.

        for image_path, result in zip(
            batch_paths,
            prediction_results,
        ):

            if result.boxes.data.device.type != "cuda":
                raise RuntimeError(
                    "Prediction tensor is not on CUDA."
                )

            ground_truth_boxes = ground_truth[
                image_path.stem
            ]

            predicted_boxes = (
                result.boxes.xyxyn
                .detach()
                .cpu()
                .numpy()
            )

            confidence_scores = (
                result.boxes.conf
                .detach()
                .cpu()
                .numpy()
            )

            predicted_classes = (
                result.boxes.cls
                .detach()
                .cpu()
                .numpy()
            )

            if np.any(predicted_classes != 0):
                raise RuntimeError(
                    "Non-person prediction encountered."
                )

            if not np.all(np.isfinite(predicted_boxes)):
                raise RuntimeError(
                    "Non-finite predicted coordinates."
                )

            if not np.all(np.isfinite(confidence_scores)):
                raise RuntimeError(
                    "Non-finite confidence scores."
                )

            true_positive_flags = match_detections(
                predicted_boxes,
                confidence_scores,
                ground_truth_boxes,
            )

            all_confidences.append(confidence_scores)

            all_true_positives.append(
                true_positive_flags
            )

            operational_mask = (
                confidence_scores >= COUNTING_CONFIDENCE
            )

            predicted_count = int(
                np.sum(operational_mask)
            )

            ground_truth_count = len(
                ground_truth_boxes
            )

            counting_error = (
                predicted_count - ground_truth_count
            )

            operational_true_positives = int(
                np.sum(
                    true_positive_flags[
                        operational_mask,
                        0,
                    ]
                )
            )

            raw_detection_count = len(
                confidence_scores
            )

            maximum_observed_detections = max(
                maximum_observed_detections,
                raw_detection_count,
            )

            if raw_detection_count >= MAX_DETECTIONS:
                images_at_requested_limit += 1

            if raw_detection_count >= 300:
                images_at_or_above_300 += 1

            inference_ms = float(
                result.speed["inference"]
            )

            inference_times.append(inference_ms)

            prediction_times.append(
                per_image_prediction_ms
            )

            image_records.append({
                "model": model_name,
                "image_id": image_path.stem,
                "ground_truth_count": ground_truth_count,
                "predicted_count": predicted_count,
                "counting_error": counting_error,
                "absolute_error": abs(counting_error),
                "squared_error": counting_error ** 2,
                "true_positives_iou50": (
                    operational_true_positives
                ),
                "false_positives_iou50": (
                    predicted_count
                    - operational_true_positives
                ),
                "false_negatives_iou50": (
                    ground_truth_count
                    - operational_true_positives
                ),
                "raw_detection_count": raw_detection_count,
                "inference_ms": inference_ms,
                "batch_amortized_prediction_ms": (
                    per_image_prediction_ms
                ),
            })

        processed_images = len(image_records)

        if (
            processed_images % 200 == 0
            or processed_images == len(image_paths)
        ):

            elapsed_seconds = (
                time.perf_counter() - evaluation_start
            )

            print(
                f"Processed {processed_images:,}/"
                f"{len(image_paths):,} images | "
                f"Elapsed: {elapsed_seconds:.1f} s"
            )

        del prediction_results
        del batch_images
        del result

    evaluation_seconds = (
        time.perf_counter() - evaluation_start
    )

    peak_allocated_vram_mib = (
        torch.cuda.max_memory_allocated(DEVICE)
        / 1024**2
    )

    # Combine all prediction matching results.

    confidence_array = np.concatenate(
        all_confidences
    )

    true_positive_array = np.concatenate(
        all_true_positives,
        axis=0,
    )

    frame_results = pd.DataFrame(image_records)

    detection_metrics = calculate_detection_metrics(
        true_positive_array,
        confidence_array,
        EXPECTED_PEOPLE,
    )

    counting_metrics = calculate_counting_metrics(
        frame_results
    )

    crowd_size_results = evaluate_crowd_sizes(
        frame_results,
        model_name,
    )

    # Collect the final model summary.

    summary = {
        "model": model_name,
        "model_path": str(model_path),
        "verified_sha256": verified_model["sha256"],
        "parameter_count": verified_model["parameter_count"],
        "model_size_bytes": model_path.stat().st_size,
        "model_size_mib": (
            model_path.stat().st_size / 1024**2
        ),
        "evaluation_seconds": evaluation_seconds,
        "prediction_seconds": total_prediction_seconds,
        "evaluation_images_per_second": (
            len(image_paths) / evaluation_seconds
        ),
        "prediction_images_per_second": (
            len(image_paths) / total_prediction_seconds
        ),
        "mean_inference_ms": float(
            np.mean(inference_times)
        ),
        "mean_batch_amortized_prediction_ms": float(
            np.mean(prediction_times)
        ),
        "p95_batch_amortized_prediction_ms": float(
            np.percentile(prediction_times, 95)
        ),
        "peak_allocated_vram_mib": (
            peak_allocated_vram_mib
        ),
        "maximum_observed_detections": (
            maximum_observed_detections
        ),
        "images_at_requested_detection_limit": (
            images_at_requested_limit
        ),
        "images_at_or_above_300_detections": (
            images_at_or_above_300
        ),
    }

    summary.update(detection_metrics)
    summary.update(counting_metrics)

    # Verify internal metric consistency.

    checks = {
        "expected_image_count": (
            len(frame_results) == EXPECTED_IMAGES
        ),
        "expected_ground_truth_count": (
            summary["total_ground_truth"]
            == EXPECTED_PEOPLE
        ),
        "ground_truth_accounted_for": (
            summary["true_positives"]
            + summary["false_negatives"]
            == EXPECTED_PEOPLE
        ),
        "predictions_accounted_for": (
            summary["true_positives"]
            + summary["false_positives"]
            == summary["total_predicted"]
        ),
        "count_categories_accounted_for": (
            summary["undercounted_images"]
            + summary["overcounted_images"]
            + summary["exact_count_images"]
            == EXPECTED_IMAGES
        ),
        "crowd_categories_accounted_for": (
            sum(
                category["images"]
                for category in crowd_size_results
            )
            == EXPECTED_IMAGES
        ),
        "rmse_not_below_mae": (
            summary["rmse"] + 1e-9
            >= summary["mae"]
        ),
        "per_image_true_positives_match": (
            int(
                frame_results[
                    "true_positives_iou50"
                ].sum()
            )
            == summary["true_positives"]
        ),
    }

    summary["checks"] = checks

    summary["successful"] = all(
        checks.values()
    )

    # Save results before evaluating the next model.

    frame_results.to_csv(
        model_directory / "per_image_results.csv",
        index=False,
    )

    pd.DataFrame(crowd_size_results).to_csv(
        model_directory / "crowd_size_results.csv",
        index=False,
    )

    np.savez_compressed(
        model_directory / "detection_matches.npz",
        confidence_scores=confidence_array,
        true_positive_flags=true_positive_array,
        iou_thresholds=IOU_THRESHOLDS,
    )

    save_json(
        summary,
        model_directory / "model_summary.json",
    )

    print("\nMODEL RESULTS")
    print(f"AP50: {summary['ap50']:.4f}")
    print(f"AP50-95: {summary['ap50_95']:.4f}")
    print(f"Precision: {summary['precision_at_025']:.4f}")
    print(f"Recall: {summary['recall_at_025']:.4f}")
    print(f"F1: {summary['f1_at_025']:.4f}")
    print(f"Counting MAE: {summary['mae']:.4f}")
    print(f"Counting RMSE: {summary['rmse']:.4f}")
    print(
        f"Counting bias: "
        f"{summary['mean_signed_error']:.4f}"
    )
    print(
        f"Exact count accuracy: "
        f"{summary['exact_count_accuracy_percent']:.2f}%"
    )
    print(
        f"Prediction throughput: "
        f"{summary['prediction_images_per_second']:.2f} "
        f"images/s"
    )
    print(f"Evaluation seconds: {evaluation_seconds:.2f}")
    print(
        f"Internal checks: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    # Release model and inference memory.

    del model

    gc.collect()
    torch.cuda.empty_cache()

    if not summary["successful"]:
        raise RuntimeError(
            f"Evaluation checks failed: {model_name}"
        )

    return summary, crowd_size_results


# ============================================================
# 12. Comparative figures
# ============================================================

def create_comparative_figures(
    comparison_results,
    crowd_size_results,
    figure_directory,
):
    """Generate report-ready comparative figures."""

    figure_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_labels = [
        model_name.replace("pretrained_", "Pre. ")
        .replace("custom_", "Custom ")
        .title()
        for model_name in comparison_results["model"]
    ]

    figure_configurations = [
        (
            "ap50",
            "Detection AP50",
            "AP50 (%)",
            "detection_ap50.png",
            100,
        ),
        (
            "ap50_95",
            "Detection AP50-95",
            "AP50-95 (%)",
            "detection_ap50_95.png",
            100,
        ),
        (
            "mae",
            "Crowd Counting Mean Absolute Error",
            "MAE (people/image)",
            "counting_mae.png",
            1,
        ),
        (
            "rmse",
            "Crowd Counting Root Mean Squared Error",
            "RMSE (people/image)",
            "counting_rmse.png",
            1,
        ),
        (
            "mean_signed_error",
            "Crowd Counting Bias",
            "Mean signed error (people/image)",
            "counting_bias.png",
            1,
        ),
        (
            "prediction_images_per_second",
            "Batch Prediction Throughput",
            "Images per second",
            "prediction_throughput.png",
            1,
        ),
        (
            "exact_count_accuracy_percent",
            "Exact Count Accuracy",
            "Correctly counted images (%)",
            "exact_count_accuracy.png",
            1,
        ),
    ]

    colors = [
        "#64748b" if name.startswith("pretrained")
        else "#0d9488"
        for name in comparison_results["model"]
    ]

    for (
        metric_name,
        figure_title,
        axis_label,
        file_name,
        scale,
    ) in figure_configurations:

        values = (
            comparison_results[metric_name]
            .to_numpy()
            * scale
        )

        figure, axis = plt.subplots(
            figsize=(9, 5)
        )

        bars = axis.bar(
            model_labels,
            values,
            color=colors,
        )

        axis.set_title(figure_title)
        axis.set_ylabel(axis_label)

        axis.tick_params(
            axis="x",
            labelrotation=25,
        )

        axis.grid(
            axis="y",
            alpha=0.25,
        )

        axis.set_axisbelow(True)

        axis.axhline(
            0,
            color="black",
            linewidth=0.8,
        )

        axis.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

        axis.margins(y=0.15)

        figure.tight_layout()

        figure.savefig(
            figure_directory / file_name,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

    # Compare counting errors across crowd sizes.

    crowd_dataframe = pd.DataFrame(
        crowd_size_results
    )

    category_order = [
        "1-10",
        "11-25",
        "26-50",
        "51-100",
        "101+",
    ]

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    for model_name in comparison_results["model"]:

        model_categories = crowd_dataframe[
            crowd_dataframe["model"] == model_name
        ]

        category_mae = (
            model_categories
            .set_index("crowd_category")["mae"]
            .reindex(category_order)
        )

        axis.plot(
            category_order,
            category_mae.to_numpy(),
            marker="o",
            label=model_name.replace("_", " ").title(),
        )

    axis.set_title(
        "Counting Error by Ground-Truth Crowd Size"
    )

    axis.set_xlabel("Annotated people per image")
    axis.set_ylabel("MAE (people/image)")

    axis.grid(alpha=0.25)
    axis.legend(fontsize=9)

    figure.tight_layout()

    figure.savefig(
        figure_directory / "mae_by_crowd_size.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# 13. Main evaluation sequence
# ============================================================

def main():
    """Run the complete comparative evaluation."""

    print("=" * 70)
    print("YOLO26 DETECTION AND COUNTING EVALUATION")
    print("=" * 70)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print(f"PyTorch: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

    verified_models = load_verified_models()

    image_paths = discover_images()

    ground_truth = prepare_ground_truth(
        image_paths
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_directory = OUTPUT_ROOT / run_id

    run_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    configuration = {
        "run_id": run_id,
        "dataset_directory": str(DATASET_DIRECTORY),
        "dataset_role": "training_validation_subset",
        "expected_images": EXPECTED_IMAGES,
        "expected_people": EXPECTED_PEOPLE,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "device": DEVICE,
        "requested_precision_bits": PRECISION,
        "detection_confidence": DETECTION_CONFIDENCE,
        "counting_confidence": COUNTING_CONFIDENCE,
        "max_detections_requested": MAX_DETECTIONS,
        "rectangular_inference": False,
        "iou_thresholds": IOU_THRESHOLDS.tolist(),
        "warmup_iterations": WARMUP_ITERATIONS,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "matching_method": (
            "confidence_ordered_greedy_one_to_one"
        ),
        "average_precision_method": (
            "101_point_interpolated_precision"
        ),
        "pytorch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "numpy_version": np.__version__,
        "opencv_version": cv2.__version__,
        "gpu": torch.cuda.get_device_name(DEVICE),
        "models": [
            {
                "name": model_name,
                "path": str(model_path),
            }
            for model_name, model_path
            in MODEL_CONFIGURATIONS
        ],
    }

    save_json(
        configuration,
        run_directory / "experiment_configuration.json",
    )

    pd.DataFrame([
        {
            "image_id": image_path.stem,
            "image_path": str(image_path),
            "ground_truth_count": len(
                ground_truth[image_path.stem]
            ),
        }
        for image_path in image_paths
    ]).to_csv(
        run_directory / "evaluation_manifest.csv",
        index=False,
    )

    all_model_results = []
    all_crowd_size_results = []

    sequence_start = time.perf_counter()

    for model_index, (
        model_name,
        model_path,
    ) in enumerate(MODEL_CONFIGURATIONS):

        model_summary, crowd_size_results = evaluate_model(
            model_name=model_name,
            model_path=model_path,
            image_paths=image_paths,
            ground_truth=ground_truth,
            model_directory=run_directory / model_name,
            verified_model=verified_models[model_name],
        )

        all_model_results.append(model_summary)

        all_crowd_size_results.extend(
            crowd_size_results
        )

        # Update combined results after each model.
        # Completed results survive later failures.

        save_json(
            all_model_results,
            run_directory / "combined_model_summary.json",
        )

        comparison_results = pd.DataFrame([
            {
                key: value
                for key, value in summary.items()
                if key != "checks"
            }
            for summary in all_model_results
        ])

        comparison_results.to_csv(
            run_directory / "model_comparison.csv",
            index=False,
        )

        pd.DataFrame(
            all_crowd_size_results
        ).to_csv(
            run_directory / "crowd_size_comparison.csv",
            index=False,
        )

        if model_index < len(MODEL_CONFIGURATIONS) - 1:

            print(
                f"\nCooling down for "
                f"{COOLDOWN_SECONDS} seconds..."
            )

            time.sleep(COOLDOWN_SECONDS)

    # Generate final comparative figures.

    create_comparative_figures(
        comparison_results,
        all_crowd_size_results,
        run_directory / "figures",
    )

    sequence_seconds = (
        time.perf_counter() - sequence_start
    )

    final_summary = {
        "run_id": run_id,
        "successful_models": len(all_model_results),
        "requested_models": len(MODEL_CONFIGURATIONS),
        "total_model_image_evaluations": (
            len(all_model_results) * EXPECTED_IMAGES
        ),
        "sequence_seconds": sequence_seconds,
        "sequence_minutes": sequence_seconds / 60,
        "output_directory": str(run_directory),
    }

    save_json(
        final_summary,
        run_directory / "final_sequence_summary.json",
    )

    # Print the final comparative table.

    display_columns = [
        "model",
        "ap50",
        "ap50_95",
        "precision_at_025",
        "recall_at_025",
        "f1_at_025",
        "mae",
        "rmse",
        "mean_signed_error",
        "prediction_images_per_second",
    ]

    print("\n" + "=" * 70)
    print("FINAL COMPARATIVE RESULTS")
    print("=" * 70)

    print(
        comparison_results[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(
        f"\nSuccessful models: "
        f"{len(all_model_results)}/"
        f"{len(MODEL_CONFIGURATIONS)}"
    )

    print(
        f"Total evaluated model-image pairs: "
        f"{final_summary['total_model_image_evaluations']:,}"
    )

    print(
        f"Total elapsed minutes: "
        f"{sequence_seconds / 60:.2f}"
    )

    print(f"Results directory: {run_directory}")

    print("\nALL MODEL EVALUATIONS COMPLETED.")


# ============================================================
# 14. Script entry point
# ============================================================

if __name__ == "__main__":
    main()
