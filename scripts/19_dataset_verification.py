# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 2026

@author: Kyle D Dattoo
"""

# ============================================================
# 19 - FINAL DATASET VERIFICATION AND CONFIGURATION
# ============================================================

import csv
import hashlib
import json
import math
import random
import time

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import yaml


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_DIR = Path(
    r"D:\YOLO26\datasets\prepared"
    r"\CrowdHuman_5000_1000_seed42"
)

EXPECTED_TRAIN_IMAGES = 5000
EXPECTED_VAL_IMAGES = 1000

EXPECTED_TRAIN_BOXES = 117190
EXPECTED_VAL_BOXES = 22512

RANDOM_SEED = 42
PREVIEW_IMAGES_PER_SPLIT = 6

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

COORDINATE_TOLERANCE = 0.000001

PREVIEW_DIR = DATASET_DIR / "verification_previews"

START_TIME = time.perf_counter()


# ============================================================
# 2. LOAD PREPARATION MANIFEST
# ============================================================

print("=" * 65)
print("FINAL DATASET VERIFICATION")
print("=" * 65)

manifest_path = DATASET_DIR / "selection_manifest.csv"

with manifest_path.open(
    "r",
    newline="",
    encoding="utf-8"
) as manifest_file:

    manifest_rows = list(
        csv.DictReader(manifest_file)
    )

manifest_index = {
    (row["split"], row["image_id"]): row
    for row in manifest_rows
}

print(f"Manifest records: {len(manifest_rows):,}")

checks = {}

checks["manifest_count"] = (
    len(manifest_rows) == 6000
)

checks["manifest_unique_records"] = (
    len(manifest_index) == len(manifest_rows)
)


# ============================================================
# 3. DEFINE FILE HASHING FUNCTION
# ============================================================

def calculate_sha256(file_path):
    """Calculate a SHA-256 hash for an image file."""

    hasher = hashlib.sha256()

    with file_path.open("rb") as file:

        while True:

            data = file.read(1024 * 1024)

            if not data:
                break

            hasher.update(data)

    return hasher.hexdigest()


# ============================================================
# 4. DEFINE YOLO LABEL VALIDATION
# ============================================================

def read_and_validate_labels(label_path):
    """Read and independently validate saved YOLO labels."""

    validated_boxes = []

    label_lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line_number, line in enumerate(
        label_lines,
        start=1
    ):

        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:
            raise ValueError(
                f"Incorrect label format: "
                f"{label_path}, line {line_number}"
            )

        class_id = int(values[0])

        coordinates = [
            float(value)
            for value in values[1:]
        ]

        if class_id != 0:
            raise ValueError(
                f"Unexpected class ID: {label_path}"
            )

        if not all(
            math.isfinite(value)
            for value in coordinates
        ):
            raise ValueError(
                f"Non-finite coordinate: {label_path}"
            )

        if not all(
            0.0 <= value <= 1.0
            for value in coordinates
        ):
            raise ValueError(
                f"Coordinate outside [0, 1]: {label_path}"
            )

        center_x, center_y, width, height = coordinates

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Zero-area bounding box: {label_path}"
            )

        # Reconstruct normalized corner coordinates.

        x1 = center_x - width / 2
        y1 = center_y - height / 2

        x2 = center_x + width / 2
        y2 = center_y + height / 2

        if (
            x1 < -COORDINATE_TOLERANCE
            or y1 < -COORDINATE_TOLERANCE
            or x2 > 1 + COORDINATE_TOLERANCE
            or y2 > 1 + COORDINATE_TOLERANCE
        ):
            raise ValueError(
                f"Box extends outside image: {label_path}"
            )

        validated_boxes.append(
            (center_x, center_y, width, height)
        )

    return validated_boxes


# ============================================================
# 5. VERIFY EACH DATASET SPLIT
# ============================================================

def verify_split(
    split_name,
    expected_images,
    expected_boxes
):
    """Verify saved images, labels and manifest records."""

    image_directory = (
        DATASET_DIR / "images" / split_name
    )

    label_directory = (
        DATASET_DIR / "labels" / split_name
    )

    image_paths = sorted([
        file_path
        for file_path in image_directory.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in IMAGE_EXTENSIONS
    ])

    label_paths = sorted(
        label_directory.glob("*.txt")
    )

    image_ids = {
        image_path.stem
        for image_path in image_paths
    }

    label_ids = {
        label_path.stem
        for label_path in label_paths
    }

    manifest_ids = {
        row["image_id"]
        for row in manifest_rows
        if row["split"] == split_name
    }

    print("\n" + "-" * 65)
    print(f"VERIFYING {split_name.upper()}")
    print("-" * 65)

    checks[f"{split_name}_image_count"] = (
        len(image_paths) == expected_images
    )

    checks[f"{split_name}_label_count"] = (
        len(label_paths) == expected_images
    )

    checks[f"{split_name}_matching_ids"] = (
        image_ids == label_ids == manifest_ids
        and len(image_ids) == len(image_paths)
        and len(label_ids) == len(label_paths)
    )

    total_boxes = 0
    empty_labels = 0
    manifest_mismatches = 0
    duplicate_labels = 0

    image_hashes = {}
    image_records = []

    for index, image_path in enumerate(
        image_paths,
        start=1
    ):

        image_id = image_path.stem

        label_path = (
            label_directory / f"{image_id}.txt"
        )

        boxes = read_and_validate_labels(
            label_path
        )

        box_count = len(boxes)

        total_boxes += box_count

        if box_count == 0:
            empty_labels += 1

        duplicate_labels += (
            box_count - len(set(boxes))
        )

        manifest_record = manifest_index[
            (split_name, image_id)
        ]

        expected_label_count = int(
            manifest_record["valid_boxes"]
        )

        if box_count != expected_label_count:
            manifest_mismatches += 1

        image_hash = calculate_sha256(
            image_path
        )

        image_hashes.setdefault(
            image_hash,
            []
        ).append(image_id)

        image_records.append({
            "image_path": image_path,
            "label_path": label_path,
            "image_id": image_id,
            "box_count": box_count
        })

        if index % 1000 == 0 or index == len(image_paths):

            print(
                f"Verified: {index:,}/"
                f"{len(image_paths):,}"
            )

    duplicate_images = sum(
        len(ids) - 1
        for ids in image_hashes.values()
    )

    checks[f"{split_name}_total_boxes"] = (
        total_boxes == expected_boxes
    )

    checks[f"{split_name}_no_empty_labels"] = (
        empty_labels == 0
    )

    checks[f"{split_name}_manifest_agreement"] = (
        manifest_mismatches == 0
    )

    checks[f"{split_name}_no_duplicate_labels"] = (
        duplicate_labels == 0
    )

    print(f"\nImages: {len(image_paths):,}")
    print(f"Labels: {len(label_paths):,}")
    print(f"Person boxes: {total_boxes:,}")
    print(f"Empty labels: {empty_labels:,}")
    print(f"Manifest mismatches: {manifest_mismatches:,}")
    print(f"Duplicate labels: {duplicate_labels:,}")
    print(f"Byte-identical images within split: {duplicate_images:,}")

    statistics = {
        "images": len(image_paths),
        "labels": len(label_paths),
        "person_boxes": total_boxes,
        "empty_labels": empty_labels,
        "manifest_mismatches": manifest_mismatches,
        "duplicate_labels": duplicate_labels,
        "duplicate_images": duplicate_images
    }

    return image_records, image_hashes, statistics


train_records, train_hashes, train_statistics = verify_split(
    "train",
    EXPECTED_TRAIN_IMAGES,
    EXPECTED_TRAIN_BOXES
)

val_records, val_hashes, val_statistics = verify_split(
    "val",
    EXPECTED_VAL_IMAGES,
    EXPECTED_VAL_BOXES
)


# ============================================================
# 6. CHECK FOR CROSS-SPLIT DATA LEAKAGE
# ============================================================

overlapping_hashes = (
    set(train_hashes) & set(val_hashes)
)

checks["no_cross_split_identical_images"] = (
    len(overlapping_hashes) == 0
)

print("\n" + "-" * 65)
print("CROSS-SPLIT DUPLICATION CHECK")
print("-" * 65)

print(
    f"Shared image hashes: "
    f"{len(overlapping_hashes):,}"
)

for image_hash in sorted(overlapping_hashes):

    print(f"Training IDs: {train_hashes[image_hash]}")
    print(f"Validation IDs: {val_hashes[image_hash]}")


# ============================================================
# 7. GENERATE ANNOTATED IMAGE PREVIEWS
# ============================================================

PREVIEW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

random_generator = random.Random(
    RANDOM_SEED
)


def create_preview(split_name, image_records):
    """Generate a visual inspection grid."""

    sorted_records = sorted(
        image_records,
        key=lambda record: record["box_count"]
    )

    # Include the least and most crowded images,
    # plus four reproducibly selected images.

    selected_records = [
        sorted_records[0],
        sorted_records[-1]
    ]

    selected_records.extend(
        random_generator.sample(
            sorted_records[1:-1],
            PREVIEW_IMAGES_PER_SPLIT - 2
        )
    )

    figure, axes = plt.subplots(
        2,
        3,
        figsize=(18, 12)
    )

    for axis, record in zip(
        axes.flat,
        selected_records
    ):

        image = cv2.imread(
            str(record["image_path"]),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )

        if image is None:
            raise ValueError(
                f"Unreadable preview image: "
                f"{record['image_path']}"
            )

        image_height, image_width = image.shape[:2]

        boxes = read_and_validate_labels(
            record["label_path"]
        )

        # Convert normalized YOLO labels back
        # into original pixel coordinates.

        for center_x, center_y, width, height in boxes:

            x1 = round(
                (center_x - width / 2) * image_width
            )

            y1 = round(
                (center_y - height / 2) * image_height
            )

            x2 = round(
                (center_x + width / 2) * image_width
            )

            y2 = round(
                (center_y + height / 2) * image_height
            )

            x1 = max(0, min(x1, image_width - 1))
            x2 = max(0, min(x2, image_width - 1))

            y1 = max(0, min(y1, image_height - 1))
            y2 = max(0, min(y2, image_height - 1))

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        axis.imshow(rgb_image)

        axis.set_title(
            f"{record['box_count']} person labels",
            fontsize=12
        )

        axis.axis("off")

    figure.suptitle(
        f"CrowdHuman {split_name.title()} Label Verification",
        fontsize=18
    )

    figure.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    preview_path = (
        PREVIEW_DIR
        / f"{split_name}_label_preview.png"
    )

    figure.savefig(
        preview_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(figure)

    print(f"Saved preview: {preview_path}")

    return preview_path


print("\nGenerating annotated previews:")

train_preview = create_preview(
    "train",
    train_records
)

val_preview = create_preview(
    "val",
    val_records
)

checks["training_preview_created"] = (
    train_preview.is_file()
    and train_preview.stat().st_size > 0
)

checks["validation_preview_created"] = (
    val_preview.is_file()
    and val_preview.stat().st_size > 0
)


# ============================================================
# 8. CREATE YOLO DATASET CONFIGURATION
# ============================================================

yaml_path = DATASET_DIR / "data.yaml"

dataset_configuration = {
    "path": DATASET_DIR.as_posix(),
    "train": "images/train",
    "val": "images/val",
    "nc": 1,
    "names": {
        0: "person"
    }
}

# Only create the training configuration when
# the preceding automated checks have passed.

if all(checks.values()):

    with yaml_path.open(
        "w",
        encoding="utf-8"
    ) as yaml_file:

        yaml.safe_dump(
            dataset_configuration,
            yaml_file,
            sort_keys=False
        )

    with yaml_path.open(
        "r",
        encoding="utf-8"
    ) as yaml_file:

        saved_configuration = yaml.safe_load(
            yaml_file
        )

    checks["yaml_configuration"] = (
        saved_configuration == dataset_configuration
    )

    print("\nYOLO dataset configuration created:")
    print(yaml_path)

    print("\nConfiguration contents:")
    print(yaml_path.read_text(encoding="utf-8"))

else:

    checks["yaml_configuration"] = False

    print(
        "\nDataset configuration not created "
        "because verification failed."
    )


# ============================================================
# 9. EXPORT VERIFICATION RESULTS
# ============================================================

verification_results = {
    "dataset": "CrowdHuman",
    "train_statistics": train_statistics,
    "val_statistics": val_statistics,
    "cross_split_duplicate_hashes": len(overlapping_hashes),
    "checks": checks,
    "automated_verification_passed": all(checks.values()),
    "visual_review_required": True
}

verification_path = (
    DATASET_DIR / "verification_results.json"
)

verification_path.write_text(
    json.dumps(
        verification_results,
        indent=4
    ),
    encoding="utf-8"
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL DATASET VERIFICATION SUMMARY")
print("=" * 65)

for check_name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {check_name}")

passed_checks = sum(checks.values())
total_checks = len(checks)

elapsed_time = (
    time.perf_counter() - START_TIME
)

print(
    f"\nVerification checks: "
    f"{passed_checks}/{total_checks}"
)

print(f"Elapsed time: {elapsed_time:.2f} seconds")
print(f"Elapsed time: {elapsed_time / 60:.2f} minutes")

print(f"\nVerification report:\n{verification_path}")
print(f"\nPreview directory:\n{PREVIEW_DIR}")

if all(checks.values()):

    print("\nAUTOMATED DATASET VERIFICATION PASSED.")
    print("Awaiting visual inspection of preview images.")
    print("No model training has been started.")

else:

    print("\nWARNING: Dataset verification failed.")

print("=" * 65)