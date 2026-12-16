# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 2026

@author: Kyle D Dattoo
"""

# ============================================================
# 18 - CROWDHUMAN DATASET PREPARATION
# ============================================================

import csv
import json
import math
import random
import shutil
import time

from pathlib import Path

import cv2


# ============================================================
# 1. CONFIGURATION
# ============================================================

STORAGE_DIR = Path(r"D:\YOLO26")

RAW_DIR = (
    STORAGE_DIR / "datasets" / "raw" / "CrowdHuman"
)

PREPARED_DIR = (
    STORAGE_DIR
    / "datasets"
    / "prepared"
    / "CrowdHuman_5000_1000_seed42"
)

TRAIN_IMAGE_COUNT = 5000
VAL_IMAGE_COUNT = 1000

RANDOM_SEED = 42
CLASS_ID = 0
BOUNDING_BOX_TYPE = "fbox"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

START_TIME = time.perf_counter()


# ============================================================
# 2. LOAD ORIGINAL ANNOTATIONS
# ============================================================

def load_annotations(annotation_path):
    """Load CrowdHuman annotations indexed by image ID."""

    annotations = {}

    with annotation_path.open(
        "r",
        encoding="utf-8"
    ) as annotation_file:

        for line in annotation_file:

            if not line.strip():
                continue

            record = json.loads(line)

            image_id = record["ID"]

            if image_id in annotations:
                raise ValueError(
                    f"Duplicate annotation ID: {image_id}"
                )

            annotations[image_id] = record["gtboxes"]

    return annotations


# ============================================================
# 3. INDEX ORIGINAL IMAGES
# ============================================================

def index_images(image_directory):
    """Create an image ID to file path mapping."""

    image_index = {}

    for image_path in image_directory.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        image_id = image_path.stem

        if image_id in image_index:
            raise ValueError(
                f"Duplicate image ID: {image_id}"
            )

        image_index[image_id] = image_path

    return image_index


# ============================================================
# 4. CONVERT INDIVIDUAL BOUNDING BOXES
# ============================================================

def convert_bounding_box(
    bounding_box,
    image_width,
    image_height
):
    """Clip and convert a CrowdHuman box to YOLO format."""

    if not isinstance(bounding_box, (list, tuple)):
        return None, False

    if len(bounding_box) != 4:
        return None, False

    try:
        x, y, width, height = map(
            float,
            bounding_box
        )

    except (TypeError, ValueError):
        return None, False

    coordinates = [x, y, width, height]

    if not all(
        math.isfinite(value)
        for value in coordinates
    ):
        return None, False

    if width <= 0 or height <= 0:
        return None, False

    original_x1 = x
    original_y1 = y

    original_x2 = x + width
    original_y2 = y + height

    # Clip the box to the actual image boundaries.

    x1 = max(0.0, min(original_x1, image_width))
    y1 = max(0.0, min(original_y1, image_height))

    x2 = max(0.0, min(original_x2, image_width))
    y2 = max(0.0, min(original_y2, image_height))

    was_clipped = (
        x1 != original_x1
        or y1 != original_y1
        or x2 != original_x2
        or y2 != original_y2
    )

    clipped_width = x2 - x1
    clipped_height = y2 - y1

    if clipped_width <= 0 or clipped_height <= 0:
        return None, was_clipped

    # Convert pixel coordinates to normalized
    # YOLO center coordinates.

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    normalized_x = center_x / image_width
    normalized_y = center_y / image_height

    normalized_width = clipped_width / image_width
    normalized_height = clipped_height / image_height

    yolo_box = (
        normalized_x,
        normalized_y,
        normalized_width,
        normalized_height
    )

    if not all(
        0.0 <= value <= 1.0
        for value in yolo_box
    ):
        return None, was_clipped

    return yolo_box, was_clipped


# ============================================================
# 5. PREPARE ONE DATASET SPLIT
# ============================================================

def prepare_split(
    split_name,
    selected_ids,
    image_index,
    annotations
):
    """Prepare images and YOLO labels for one split."""

    output_images = (
        PREPARED_DIR / "images" / split_name
    )

    output_labels = (
        PREPARED_DIR / "labels" / split_name
    )

    output_images.mkdir(
        parents=True,
        exist_ok=True
    )

    output_labels.mkdir(
        parents=True,
        exist_ok=True
    )

    statistics = {
        "images": 0,
        "original_boxes": 0,
        "valid_boxes": 0,
        "ignored_boxes": 0,
        "invalid_boxes": 0,
        "clipped_boxes": 0,
        "duplicate_boxes": 0,
        "empty_label_files": 0
    }

    manifest_rows = []

    print("\n" + "=" * 65)
    print(f"PREPARING {split_name.upper()} SPLIT")
    print("=" * 65)

    for index, image_id in enumerate(
        selected_ids,
        start=1
    ):

        source_image = image_index[image_id]

        # Decode the image to verify that it is readable
        # and obtain its original dimensions.

        image = cv2.imread(
            str(source_image),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )

        if image is None:
            raise ValueError(
                f"Unreadable image: {source_image}"
            )

        image_height, image_width = image.shape[:2]

        original_boxes = annotations[image_id]

        label_lines = []
        unique_labels = set()

        ignored_count = 0
        invalid_count = 0
        clipped_count = 0
        duplicate_count = 0

        statistics["original_boxes"] += len(
            original_boxes
        )

        for annotation in original_boxes:

            extra_attributes = annotation.get(
                "extra",
                {}
            )

            is_ignored = (
                annotation.get("tag") != "person"
                or extra_attributes.get("ignore", 0) == 1
            )

            if is_ignored:
                ignored_count += 1
                continue

            bounding_box = annotation.get(
                BOUNDING_BOX_TYPE
            )

            yolo_box, was_clipped = convert_bounding_box(
                bounding_box,
                image_width,
                image_height
            )

            if yolo_box is None:
                invalid_count += 1
                continue

            coordinate_text = " ".join(
                f"{value:.10f}"
                for value in yolo_box
            )

            label_line = (
                f"{CLASS_ID} {coordinate_text}"
            )

            # Remove identical converted labels.

            if label_line in unique_labels:
                duplicate_count += 1
                continue

            unique_labels.add(label_line)
            label_lines.append(label_line)

            if was_clipped:
                clipped_count += 1

        # Preserve original image quality.
        # Resizing will occur during YOLO training.

        destination_image = (
            output_images / source_image.name
        )

        destination_label = (
            output_labels / f"{image_id}.txt"
        )

        shutil.copy2(
            source_image,
            destination_image
        )

        label_text = "\n".join(label_lines)

        if label_text:
            label_text += "\n"

        destination_label.write_text(
            label_text,
            encoding="utf-8"
        )

        valid_count = len(label_lines)

        statistics["images"] += 1
        statistics["valid_boxes"] += valid_count
        statistics["ignored_boxes"] += ignored_count
        statistics["invalid_boxes"] += invalid_count
        statistics["clipped_boxes"] += clipped_count
        statistics["duplicate_boxes"] += duplicate_count

        if valid_count == 0:
            statistics["empty_label_files"] += 1

        manifest_rows.append({
            "split": split_name,
            "image_id": image_id,
            "source_image": str(source_image),
            "prepared_image": str(destination_image),
            "image_width": image_width,
            "image_height": image_height,
            "original_boxes": len(original_boxes),
            "valid_boxes": valid_count,
            "ignored_boxes": ignored_count,
            "invalid_boxes": invalid_count,
            "clipped_boxes": clipped_count,
            "duplicate_boxes": duplicate_count
        })

        if index % 500 == 0 or index == len(selected_ids):

            percentage = (
                100 * index / len(selected_ids)
            )

            print(
                f"Progress: {index:,}/"
                f"{len(selected_ids):,} "
                f"({percentage:.1f}%)"
            )

    print(f"\n{split_name.upper()} statistics:")

    for name, value in statistics.items():
        print(f"{name}: {value:,}")

    return statistics, manifest_rows


# ============================================================
# 6. MAIN DATASET PREPARATION
# ============================================================

def main():

    print("=" * 65)
    print("CROWDHUMAN DATASET PREPARATION")
    print("=" * 65)

    print(f"Random seed: {RANDOM_SEED}")
    print(f"Bounding box type: {BOUNDING_BOX_TYPE}")
    print(f"Output directory: {PREPARED_DIR}")

    # Prevent accidental mixing with an earlier dataset.

    if PREPARED_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {PREPARED_DIR}"
        )

    annotation_directory = RAW_DIR / "annotations"

    train_annotations = load_annotations(
        annotation_directory / "annotation_train.odgt"
    )

    val_annotations = load_annotations(
        annotation_directory / "annotation_val.odgt"
    )

    train_images = index_images(
        RAW_DIR / "train"
    )

    val_images = index_images(
        RAW_DIR / "val"
    )

    print("\nOriginal dataset:")
    print(f"Training images: {len(train_images):,}")
    print(f"Validation images: {len(val_images):,}")

    if set(train_images) != set(train_annotations):
        raise ValueError(
            "Training image and annotation IDs do not match."
        )

    if set(val_images) != set(val_annotations):
        raise ValueError(
            "Validation image and annotation IDs do not match."
        )

    # Check for image ID overlap between original splits.

    overlapping_ids = (
        set(train_images) & set(val_images)
    )

    print(
        f"Cross-split overlapping IDs: "
        f"{len(overlapping_ids):,}"
    )

    if overlapping_ids:
        raise ValueError(
            "Training and validation IDs overlap."
        )

    # Sort IDs before sampling so selection does not
    # depend on filesystem traversal order.

    random_generator = random.Random(
        RANDOM_SEED
    )

    selected_train_ids = sorted(
        random_generator.sample(
            sorted(train_images),
            TRAIN_IMAGE_COUNT
        )
    )

    selected_val_ids = sorted(
        random_generator.sample(
            sorted(val_images),
            VAL_IMAGE_COUNT
        )
    )

    print("\nSelected subset:")
    print(f"Training images: {len(selected_train_ids):,}")
    print(f"Validation images: {len(selected_val_ids):,}")

    PREPARED_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    train_statistics, train_manifest = prepare_split(
        "train",
        selected_train_ids,
        train_images,
        train_annotations
    )

    val_statistics, val_manifest = prepare_split(
        "val",
        selected_val_ids,
        val_images,
        val_annotations
    )

    # ========================================================
    # 7. EXPORT SELECTION MANIFEST
    # ========================================================

    manifest_rows = train_manifest + val_manifest

    manifest_path = (
        PREPARED_DIR / "selection_manifest.csv"
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as manifest_file:

        writer = csv.DictWriter(
            manifest_file,
            fieldnames=list(manifest_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    # ========================================================
    # 8. VERIFY PREPARED DATASET
    # ========================================================

    checks = {}

    for split_name, expected_count, statistics in [
        ("train", TRAIN_IMAGE_COUNT, train_statistics),
        ("val", VAL_IMAGE_COUNT, val_statistics)
    ]:

        prepared_images = index_images(
            PREPARED_DIR / "images" / split_name
        )

        label_directory = (
            PREPARED_DIR / "labels" / split_name
        )

        label_paths = list(
            label_directory.glob("*.txt")
        )

        label_ids = {
            label_path.stem
            for label_path in label_paths
        }

        checks[f"{split_name}_image_count"] = (
            len(prepared_images) == expected_count
        )

        checks[f"{split_name}_label_count"] = (
            len(label_paths) == expected_count
        )

        checks[f"{split_name}_matching_ids"] = (
            set(prepared_images) == label_ids
        )

        accounted_boxes = (
            statistics["valid_boxes"]
            + statistics["ignored_boxes"]
            + statistics["invalid_boxes"]
            + statistics["duplicate_boxes"]
        )

        checks[f"{split_name}_box_accounting"] = (
            accounted_boxes
            == statistics["original_boxes"]
        )

        checks[f"{split_name}_has_person_labels"] = (
            statistics["valid_boxes"] > 0
        )

    checks["no_selected_id_overlap"] = (
        not set(selected_train_ids)
        & set(selected_val_ids)
    )

    checks["manifest_row_count"] = (
        len(manifest_rows)
        == TRAIN_IMAGE_COUNT + VAL_IMAGE_COUNT
    )

    # ========================================================
    # 9. SAVE PREPARATION CONFIGURATION
    # ========================================================

    configuration = {
        "dataset": "CrowdHuman",
        "random_seed": RANDOM_SEED,
        "training_images": TRAIN_IMAGE_COUNT,
        "validation_images": VAL_IMAGE_COUNT,
        "bounding_box_type": BOUNDING_BOX_TYPE,
        "class_id": CLASS_ID,
        "class_name": "person",
        "ignored_annotations": "excluded",
        "image_resizing": False,
        "train_statistics": train_statistics,
        "val_statistics": val_statistics,
        "verification_checks": checks
    }

    configuration_path = (
        PREPARED_DIR / "preparation_configuration.json"
    )

    configuration_path.write_text(
        json.dumps(configuration, indent=4),
        encoding="utf-8"
    )

    # ========================================================
    # 10. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("DATASET PREPARATION VERIFICATION")
    print("=" * 65)

    for check_name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {check_name}")

    passed_checks = sum(checks.values())
    total_checks = len(checks)

    total_valid_boxes = (
        train_statistics["valid_boxes"]
        + val_statistics["valid_boxes"]
    )

    elapsed_time = (
        time.perf_counter() - START_TIME
    )

    print(f"\nTotal prepared images: {len(manifest_rows):,}")
    print(f"Total valid person labels: {total_valid_boxes:,}")

    print(
        f"Verification checks: "
        f"{passed_checks}/{total_checks}"
    )

    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    print(f"Elapsed time: {elapsed_time / 60:.2f} minutes")

    print(f"\nOutput directory:\n{PREPARED_DIR}")

    if all(checks.values()):
        print("\nDATASET PREPARATION PASSED.")

    else:
        print("\nWARNING: Dataset verification failed.")

    print("=" * 65)


if __name__ == "__main__":
    main()