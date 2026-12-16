# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 2026

@author: Kyle D Dattoo
"""

# ============================================================
# 17 - DATASET EXTRACTION AND INITIAL INSPECTION
# ============================================================

import json
import shutil
import time
import zipfile

from configparser import ConfigParser
from pathlib import Path
from zlib import crc32


# ============================================================
# 1. CONFIGURATION
# ============================================================

STORAGE_DIR = Path(r"D:\YOLO26")

ARCHIVE_DIR = STORAGE_DIR / "datasets" / "archives"
RAW_DIR = STORAGE_DIR / "datasets" / "raw"

CROWDHUMAN_ARCHIVES = ARCHIVE_DIR / "CrowdHuman"
CROWDHUMAN_RAW = RAW_DIR / "CrowdHuman"

MOT20_ARCHIVES = ARCHIVE_DIR / "MOT20"
MOT20_RAW = RAW_DIR / "MOT20"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

EXPECTED_TRAIN_IMAGES = 15000
EXPECTED_VAL_IMAGES = 4370
EXPECTED_MOT20_FRAMES = 13410

START_TIME = time.perf_counter()


# ============================================================
# 2. DEFINE ARCHIVE EXTRACTION JOBS
# ============================================================

extraction_jobs = [
    (
        CROWDHUMAN_ARCHIVES / "CrowdHuman_train01.zip",
        CROWDHUMAN_RAW / "train"
    ),
    (
        CROWDHUMAN_ARCHIVES / "CrowdHuman_train02.zip",
        CROWDHUMAN_RAW / "train"
    ),
    (
        CROWDHUMAN_ARCHIVES / "CrowdHuman_train03.zip",
        CROWDHUMAN_RAW / "train"
    ),
    (
        CROWDHUMAN_ARCHIVES / "CrowdHuman_val.zip",
        CROWDHUMAN_RAW / "val"
    ),
    (
        MOT20_ARCHIVES / "MOT20.zip",
        MOT20_RAW
    ),
    (
        MOT20_ARCHIVES / "MOT20Labels.zip",
        MOT20_RAW / "supplementary_labels"
    )
]

annotation_names = [
    "annotation_train.odgt",
    "annotation_val.odgt"
]


# ============================================================
# 3. VERIFY REQUIRED SOURCE FILES
# ============================================================

print("=" * 65)
print("DATASET EXTRACTION AND INITIAL INSPECTION")
print("=" * 65)

required_files = [
    archive_path
    for archive_path, destination in extraction_jobs
]

for annotation_name in annotation_names:
    required_files.append(
        CROWDHUMAN_ARCHIVES / annotation_name
    )

for file_path in required_files:
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required file is missing: {file_path}"
        )

    if file_path.stat().st_size == 0:
        raise ValueError(
            f"Required file is empty: {file_path}"
        )

    print(f"Found: {file_path.name}")

print("\nAll required source files are present.")


# ============================================================
# 4. DEFINE EXTRACTION FUNCTION
# ============================================================

def calculate_file_crc(file_path):
    """Calculate a file's CRC32 checksum."""

    checksum = 0

    with file_path.open("rb") as file:
        while True:
            data = file.read(1024 * 1024)

            if not data:
                break

            checksum = crc32(data, checksum)

    return checksum & 0xFFFFFFFF


def extract_archive(archive_path, destination):
    """Extract an archive without silently replacing files."""

    destination.mkdir(parents=True, exist_ok=True)

    destination_root = destination.resolve()

    extracted_count = 0
    skipped_count = 0

    archive_start = time.perf_counter()

    print("\n" + "-" * 65)
    print(f"Archive: {archive_path.name}")
    print(f"Destination: {destination}")

    with zipfile.ZipFile(archive_path, "r") as archive:

        members = [
            member
            for member in archive.infolist()
            if not member.is_dir()
        ]

        total_members = len(members)

        print(f"Archive files: {total_members:,}")

        for index, member in enumerate(members, start=1):

            target_path = (
                destination / member.filename
            ).resolve()

            # Prevent archive paths from escaping the
            # intended extraction directory.

            if not target_path.is_relative_to(
                destination_root
            ):
                raise ValueError(
                    f"Unsafe archive path: {member.filename}"
                )

            # Existing files are skipped only if their
            # size and CRC match the archive metadata.

            if target_path.exists():

                same_size = (
                    target_path.stat().st_size
                    == member.file_size
                )

                same_crc = (
                    same_size
                    and calculate_file_crc(target_path)
                    == member.CRC
                )

                if not same_crc:
                    raise ValueError(
                        f"Conflicting existing file: {target_path}"
                    )

                skipped_count += 1

            else:

                target_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                temporary_path = target_path.with_name(
                    target_path.name + ".extracting"
                )

                try:
                    with archive.open(member) as source:
                        with temporary_path.open("wb") as output:
                            shutil.copyfileobj(
                                source,
                                output,
                                length=1024 * 1024
                            )

                    # Reading the complete ZIP member also
                    # performs its CRC integrity check.

                    temporary_path.replace(target_path)

                except Exception:
                    temporary_path.unlink(missing_ok=True)
                    raise

                extracted_count += 1

            if index % 1000 == 0 or index == total_members:
                percentage = 100 * index / total_members

                print(
                    f"Progress: {index:,}/{total_members:,} "
                    f"({percentage:.1f}%)"
                )

    elapsed = time.perf_counter() - archive_start

    print(f"Extracted files: {extracted_count:,}")
    print(f"Verified existing files: {skipped_count:,}")
    print(f"Extraction time: {elapsed:.2f} seconds")

    return extracted_count, skipped_count


# ============================================================
# 5. EXTRACT ALL DATASET ARCHIVES
# ============================================================

total_extracted = 0
total_skipped = 0

for archive_path, destination in extraction_jobs:

    extracted, skipped = extract_archive(
        archive_path,
        destination
    )

    total_extracted += extracted
    total_skipped += skipped

print("\nAll six ZIP archives processed successfully.")


# ============================================================
# 6. COPY CROWDHUMAN ANNOTATIONS
# ============================================================

annotation_directory = CROWDHUMAN_RAW / "annotations"

annotation_directory.mkdir(
    parents=True,
    exist_ok=True
)

print("\nCopying original CrowdHuman annotations:")

for annotation_name in annotation_names:

    source_path = CROWDHUMAN_ARCHIVES / annotation_name
    destination_path = annotation_directory / annotation_name

    if destination_path.exists():

        if source_path.read_bytes() != destination_path.read_bytes():
            raise ValueError(
                f"Conflicting annotation file: {destination_path}"
            )

        print(f"Already verified: {annotation_name}")

    else:
        shutil.copy2(source_path, destination_path)

        print(f"Copied: {annotation_name}")


# ============================================================
# 7. DEFINE DATASET INSPECTION FUNCTIONS
# ============================================================

def find_images(directory):
    """Find image files recursively."""

    image_paths = [
        file_path
        for file_path in directory.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(image_paths)


def inspect_crowdhuman_annotations(annotation_path):
    """Inspect the original line-delimited JSON annotations."""

    image_ids = []
    total_boxes = 0
    ignored_boxes = 0
    sample_record = None

    with annotation_path.open(
        "r",
        encoding="utf-8"
    ) as annotation_file:

        for line in annotation_file:

            if not line.strip():
                continue

            record = json.loads(line)

            image_ids.append(record["ID"])

            if sample_record is None:
                sample_record = record

            for bounding_box in record["gtboxes"]:

                total_boxes += 1

                extra_attributes = bounding_box.get(
                    "extra",
                    {}
                )

                is_ignored = (
                    extra_attributes.get("ignore", 0) == 1
                    or bounding_box.get("tag") != "person"
                )

                if is_ignored:
                    ignored_boxes += 1

    return {
        "image_ids": image_ids,
        "records": len(image_ids),
        "total_boxes": total_boxes,
        "ignored_boxes": ignored_boxes,
        "sample_record": sample_record
    }


# ============================================================
# 8. INSPECT CROWDHUMAN
# ============================================================

print("\n" + "=" * 65)
print("CROWDHUMAN DATASET INSPECTION")
print("=" * 65)

crowdhuman_checks = {}

for split_name, expected_count in [
    ("train", EXPECTED_TRAIN_IMAGES),
    ("val", EXPECTED_VAL_IMAGES)
]:

    image_directory = CROWDHUMAN_RAW / split_name

    annotation_path = (
        annotation_directory
        / f"annotation_{split_name}.odgt"
    )

    image_paths = find_images(image_directory)

    annotation_info = inspect_crowdhuman_annotations(
        annotation_path
    )

    image_ids = {
        image_path.stem
        for image_path in image_paths
    }

    annotation_ids = set(
        annotation_info["image_ids"]
    )

    missing_images = annotation_ids - image_ids
    missing_annotations = image_ids - annotation_ids

    duplicate_image_ids = (
        len(image_paths) - len(image_ids)
    )

    duplicate_annotation_ids = (
        annotation_info["records"] - len(annotation_ids)
    )

    print(f"\nSplit: {split_name.upper()}")
    print(f"Expected images: {expected_count:,}")
    print(f"Actual images: {len(image_paths):,}")
    print(f"Annotation records: {annotation_info['records']:,}")
    print(f"Total bounding boxes: {annotation_info['total_boxes']:,}")
    print(f"Ignored/non-person boxes: {annotation_info['ignored_boxes']:,}")
    print(f"Missing images: {len(missing_images):,}")
    print(f"Missing annotations: {len(missing_annotations):,}")
    print(f"Duplicate image IDs: {duplicate_image_ids:,}")
    print(f"Duplicate annotation IDs: {duplicate_annotation_ids:,}")

    crowdhuman_checks[f"{split_name}_image_count"] = (
        len(image_paths) == expected_count
    )

    crowdhuman_checks[f"{split_name}_annotation_count"] = (
        annotation_info["records"] == expected_count
    )

    crowdhuman_checks[f"{split_name}_image_matching"] = (
        len(missing_images) == 0
        and len(missing_annotations) == 0
    )

    crowdhuman_checks[f"{split_name}_unique_ids"] = (
        duplicate_image_ids == 0
        and duplicate_annotation_ids == 0
    )

    sample_record = annotation_info["sample_record"]

    if sample_record is not None:

        print("\nSample annotation record:")

        sample_preview = {
            "ID": sample_record["ID"],
            "gtboxes": sample_record["gtboxes"][:2]
        }

        print(
            json.dumps(
                sample_preview,
                indent=4
            )
        )


# ============================================================
# 9. INSPECT MOT20 SEQUENCES
# ============================================================

print("\n" + "=" * 65)
print("MOT20 DATASET INSPECTION")
print("=" * 65)

sequence_files = sorted(
    MOT20_RAW.rglob("seqinfo.ini")
)

total_mot20_frames = 0
annotated_sequences = 0
sequence_count = 0

mot20_checks = {}

for sequence_file in sequence_files:

    sequence_directory = sequence_file.parent

    # Supplementary labels are preserved separately.
    # Inspect only the primary dataset sequences.

    if "supplementary_labels" in sequence_file.parts:
        continue

    configuration = ConfigParser()
    configuration.read(sequence_file)

    sequence_info = configuration["Sequence"]

    sequence_name = sequence_info["name"]
    frame_rate = sequence_info.getint("frameRate")
    expected_frames = sequence_info.getint("seqLength")
    image_width = sequence_info.getint("imWidth")
    image_height = sequence_info.getint("imHeight")

    image_directory = (
        sequence_directory / sequence_info["imDir"]
    )

    image_paths = find_images(image_directory)

    ground_truth_path = (
        sequence_directory / "gt" / "gt.txt"
    )

    has_ground_truth = ground_truth_path.is_file()

    sequence_count += 1
    total_mot20_frames += len(image_paths)

    if has_ground_truth:
        annotated_sequences += 1

    print(f"\nSequence: {sequence_name}")
    print(f"Resolution: {image_width} x {image_height}")
    print(f"Frame rate: {frame_rate}")
    print(f"Expected frames: {expected_frames:,}")
    print(f"Actual frames: {len(image_paths):,}")
    print(f"Ground truth available: {has_ground_truth}")

    mot20_checks[f"{sequence_name}_frame_count"] = (
        len(image_paths) == expected_frames
    )

    if has_ground_truth:

        with ground_truth_path.open(
            "r",
            encoding="utf-8"
        ) as ground_truth_file:

            ground_truth_rows = sum(
                1
                for line in ground_truth_file
                if line.strip()
            )

        print(f"Ground-truth rows: {ground_truth_rows:,}")

        mot20_checks[f"{sequence_name}_ground_truth"] = (
            ground_truth_rows > 0
        )

mot20_checks["total_sequences"] = (
    sequence_count == 8
)

mot20_checks["annotated_sequences"] = (
    annotated_sequences == 4
)

mot20_checks["total_frames"] = (
    total_mot20_frames == EXPECTED_MOT20_FRAMES
)


# ============================================================
# 10. FINAL VERIFICATION SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL VERIFICATION SUMMARY")
print("=" * 65)

all_checks = {
    **crowdhuman_checks,
    **mot20_checks
}

for check_name, passed in all_checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {check_name}")

passed_checks = sum(all_checks.values())
total_checks = len(all_checks)

elapsed_time = time.perf_counter() - START_TIME

print("\nExtraction summary:")
print(f"New files extracted: {total_extracted:,}")
print(f"Existing files verified: {total_skipped:,}")
print(f"MOT20 sequences: {sequence_count}")
print(f"MOT20 annotated sequences: {annotated_sequences}")
print(f"MOT20 total frames: {total_mot20_frames:,}")
print(f"Verification checks: {passed_checks}/{total_checks}")
print(f"Total elapsed time: {elapsed_time:.2f} seconds")
print(f"Total elapsed time: {elapsed_time / 60:.2f} minutes")

if all(all_checks.values()):
    print("\nDATASET EXTRACTION AND INSPECTION PASSED.")
else:
    print("\nWARNING: Some verification checks failed.")

print("=" * 65)
