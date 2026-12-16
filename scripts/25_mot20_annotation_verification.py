# -*- coding: utf-8 -*-
"""
@author: Kyle D Dattoo

MOT20 ground-truth annotation verification.

Analyze the four annotated MOT20 sequences before
performing independent tracking evaluation.

This script does not modify the original dataset
or perform model inference.
"""

# ============================================================
# 1. Imports
# ============================================================

import configparser
import json
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import trackeval


# ============================================================
# 2. Configuration
# ============================================================

DATASET_ROOT = Path(
    r"D:\YOLO26\datasets\raw\MOT20\MOT20"
)

TRAIN_DIRECTORY = DATASET_ROOT / "train"

OUTPUT_DIRECTORY = Path(
    r"D:\YOLO26\runs\evaluation\mot20"
    r"\ground_truth_verification"
)

EXPECTED_SEQUENCES = {
    "MOT20-01": 429,
    "MOT20-02": 2782,
    "MOT20-03": 2405,
    "MOT20-05": 3315,
}

EXPECTED_TOTAL_FRAMES = 8931
EXPECTED_TOTAL_ANNOTATIONS = 1336920

ANNOTATION_COLUMNS = [
    "frame",
    "identity",
    "left",
    "top",
    "width",
    "height",
    "evaluation_mark",
    "class_id",
    "visibility",
]

CLASS_NAMES = {
    1: "pedestrian",
    2: "person_on_vehicle",
    3: "car",
    4: "bicycle",
    5: "motorbike",
    6: "non_motorized_vehicle",
    7: "static_person",
    8: "distractor",
    9: "occluder",
    10: "occluder_on_ground",
    11: "occluder_full",
    12: "reflection",
    13: "crowd",
}


# ============================================================
# 3. Utility functions
# ============================================================

def save_json(data, output_path):
    """Save structured results as formatted JSON."""

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        json.dump(
            data,
            output_file,
            indent=4,
            allow_nan=False,
        )


def require(condition, message):
    """Stop if a required verification check fails."""

    if not condition:
        raise ValueError(message)


# ============================================================
# 4. Sequence metadata
# ============================================================

def load_sequence_metadata(sequence_name):
    """Read the original MOT20 sequence configuration."""

    sequence_directory = (
        TRAIN_DIRECTORY / sequence_name
    )

    configuration_path = (
        sequence_directory / "seqinfo.ini"
    )

    require(
        configuration_path.is_file(),
        f"Missing configuration: {configuration_path}",
    )

    configuration = configparser.ConfigParser()

    configuration.read(
        configuration_path,
        encoding="utf-8-sig",
    )

    sequence = configuration["Sequence"]

    metadata = {
        "sequence": sequence_name,
        "directory": str(sequence_directory),
        "frames": sequence.getint("seqLength"),
        "fps": sequence.getfloat("frameRate"),
        "image_width": sequence.getint("imWidth"),
        "image_height": sequence.getint("imHeight"),
        "image_directory": sequence["imDir"],
        "image_extension": sequence["imExt"],
    }

    require(
        metadata["frames"]
        == EXPECTED_SEQUENCES[sequence_name],
        f"Unexpected frame count: {sequence_name}",
    )

    require(
        metadata["fps"] == 25,
        f"Unexpected frame rate: {sequence_name}",
    )

    metadata["duration_seconds"] = (
        metadata["frames"] / metadata["fps"]
    )

    return metadata


# ============================================================
# 5. Annotation loading and validation
# ============================================================

def load_annotations(sequence_name, metadata):
    """Read and validate the nine-column MOT annotations."""

    annotation_path = (
        TRAIN_DIRECTORY
        / sequence_name
        / "gt"
        / "gt.txt"
    )

    require(
        annotation_path.is_file(),
        f"Missing annotations: {annotation_path}",
    )

    annotations = pd.read_csv(
        annotation_path,
        header=None,
    )

    require(
        annotations.shape[1] == 9,
        f"Unexpected annotation format: {sequence_name}",
    )

    annotations.columns = ANNOTATION_COLUMNS

    annotations = annotations.apply(
        pd.to_numeric,
        errors="raise",
    )

    require(
        np.isfinite(annotations.to_numpy()).all(),
        f"Non-finite annotations: {sequence_name}",
    )

    integer_columns = [
        "frame",
        "identity",
        "evaluation_mark",
        "class_id",
    ]

    for column in integer_columns:

        values = annotations[column].to_numpy()

        require(
            np.all(values == np.floor(values)),
            f"Non-integer {column}: {sequence_name}",
        )

        annotations[column] = (
            annotations[column].astype(np.int64)
        )

    require(
        annotations["frame"].between(
            1,
            metadata["frames"],
        ).all(),
        f"Invalid frame numbers: {sequence_name}",
    )

    require(
        annotations["evaluation_mark"].isin(
            [0, 1]
        ).all(),
        f"Unexpected evaluation marks: {sequence_name}",
    )

    require(
        annotations["class_id"].isin(
            CLASS_NAMES.keys()
        ).all(),
        f"Unexpected object classes: {sequence_name}",
    )

    return annotations


# ============================================================
# 6. Pedestrian annotation filtering
# ============================================================

def select_valid_pedestrians(
    annotations,
    sequence_name,
):
    """Select marked pedestrian ground-truth annotations."""

    valid_mask = (
        (annotations["evaluation_mark"] == 1)
        & (annotations["class_id"] == 1)
    )

    pedestrians = annotations.loc[
        valid_mask
    ].copy()

    require(
        not pedestrians.empty,
        f"No valid pedestrians: {sequence_name}",
    )

    require(
        (pedestrians["identity"] > 0).all(),
        f"Invalid pedestrian identity: {sequence_name}",
    )

    require(
        (pedestrians["width"] > 0).all()
        and (pedestrians["height"] > 0).all(),
        f"Invalid pedestrian bounding box: {sequence_name}",
    )

    require(
        pedestrians["visibility"].between(
            0, 1
        ).all(),
        f"Invalid pedestrian visibility: {sequence_name}",
    )

    duplicate_count = int(
        pedestrians.duplicated(
            subset=["frame", "identity"]
        ).sum()
    )

    require(
        duplicate_count == 0,
        f"Duplicate pedestrian identities: {sequence_name}",
    )

    return pedestrians


# ============================================================
# 7. Frame occupancy analysis
# ============================================================

def calculate_frame_occupancy(
    pedestrians,
    metadata,
):
    """Calculate annotated occupancy for every frame."""

    frame_numbers = np.arange(
        1,
        metadata["frames"] + 1,
    )

    frame_counts = (
        pedestrians.groupby("frame")
        .size()
        .reindex(frame_numbers, fill_value=0)
    )

    occupancy = pd.DataFrame({
        "sequence": metadata["sequence"],
        "frame": frame_numbers,
        "timestamp_seconds": (
            (frame_numbers - 1) / metadata["fps"]
        ),
        "ground_truth_count": frame_counts.to_numpy(),
    })

    return occupancy


# ============================================================
# 8. Ground-truth trajectory analysis
# ============================================================

def calculate_trajectories(
    pedestrians,
    metadata,
):
    """Summarize the annotated lifespan of each identity."""

    trajectories = (
        pedestrians.groupby("identity")
        .agg(
            first_frame=("frame", "min"),
            last_frame=("frame", "max"),
            observed_frames=("frame", "size"),
            mean_visibility=("visibility", "mean"),
        )
        .reset_index()
    )

    trajectories.insert(
        0,
        "sequence",
        metadata["sequence"],
    )

    trajectories["lifespan_frames"] = (
        trajectories["last_frame"]
        - trajectories["first_frame"]
        + 1
    )

    trajectories["missing_frames"] = (
        trajectories["lifespan_frames"]
        - trajectories["observed_frames"]
    )

    trajectories["observed_duration_seconds"] = (
        trajectories["observed_frames"]
        / metadata["fps"]
    )

    trajectories["continuity_percent"] = (
        trajectories["observed_frames"]
        / trajectories["lifespan_frames"]
        * 100
    )

    return trajectories


# ============================================================
# 9. Annotation class distribution
# ============================================================

def calculate_class_distribution(
    annotations,
    sequence_name,
):
    """Count annotation rows by class and evaluation mark."""

    distribution = (
        annotations.groupby(
            ["class_id", "evaluation_mark"]
        )
        .size()
        .reset_index(name="annotation_count")
    )

    distribution.insert(
        0,
        "sequence",
        sequence_name,
    )

    distribution["class_name"] = (
        distribution["class_id"].map(CLASS_NAMES)
    )

    return distribution


# ============================================================
# 10. Individual sequence analysis
# ============================================================

def analyze_sequence(sequence_name):
    """Verify and summarize one MOT20 sequence."""

    print("\n" + "=" * 65)
    print(f"ANALYZING: {sequence_name}")
    print("=" * 65)

    metadata = load_sequence_metadata(
        sequence_name
    )

    annotations = load_annotations(
        sequence_name,
        metadata,
    )

    pedestrians = select_valid_pedestrians(
        annotations,
        sequence_name,
    )

    occupancy = calculate_frame_occupancy(
        pedestrians,
        metadata,
    )

    trajectories = calculate_trajectories(
        pedestrians,
        metadata,
    )

    class_distribution = calculate_class_distribution(
        annotations,
        sequence_name,
    )

    counts = occupancy[
        "ground_truth_count"
    ].to_numpy()

    total_annotations = len(annotations)
    valid_annotations = len(pedestrians)

    summary = {
        **metadata,
        "total_annotations": total_annotations,
        "valid_pedestrian_annotations": valid_annotations,
        "excluded_annotations": (
            total_annotations - valid_annotations
        ),
        "unmarked_annotations": int(
            (annotations["evaluation_mark"] == 0).sum()
        ),
        "marked_nonpedestrian_annotations": int(
            (
                (annotations["evaluation_mark"] == 1)
                & (annotations["class_id"] != 1)
            ).sum()
        ),
        "unique_pedestrian_identities": len(
            trajectories
        ),
        "minimum_occupancy": int(np.min(counts)),
        "maximum_occupancy": int(np.max(counts)),
        "mean_occupancy": float(np.mean(counts)),
        "median_occupancy": float(np.median(counts)),
        "p95_occupancy": float(
            np.percentile(counts, 95)
        ),
        "empty_frames": int(
            np.sum(counts == 0)
        ),
        "mean_visibility": float(
            pedestrians["visibility"].mean()
        ),
        "mean_trajectory_observations": float(
            trajectories["observed_frames"].mean()
        ),
        "longest_trajectory_observations": int(
            trajectories["observed_frames"].max()
        ),
        "identities_with_annotation_gaps": int(
            (trajectories["missing_frames"] > 0).sum()
        ),
        "out_of_frame_boxes": int(
            (
                (pedestrians["left"] < 1)
                | (pedestrians["top"] < 1)
                | (
                    pedestrians["left"]
                    + pedestrians["width"]
                    > metadata["image_width"] + 1
                )
                | (
                    pedestrians["top"]
                    + pedestrians["height"]
                    > metadata["image_height"] + 1
                )
            ).sum()
        ),
    }

    # Check that independent summaries agree.

    checks = {
        "frame_count": (
            len(occupancy) == metadata["frames"]
        ),
        "occupancy_annotation_count": (
            int(counts.sum()) == valid_annotations
        ),
        "trajectory_annotation_count": (
            int(trajectories["observed_frames"].sum())
            == valid_annotations
        ),
        "class_annotation_count": (
            int(
                class_distribution[
                    "annotation_count"
                ].sum()
            )
            == total_annotations
        ),
        "excluded_annotation_count": (
            summary["unmarked_annotations"]
            + summary["marked_nonpedestrian_annotations"]
            == summary["excluded_annotations"]
        ),
        "trajectory_lengths": bool(
            (trajectories["missing_frames"] >= 0).all()
        ),
    }

    summary["checks"] = checks
    summary["successful"] = all(checks.values())

    print(f"Frames: {metadata['frames']:,}")
    print(f"Total annotations: {total_annotations:,}")
    print(f"Valid pedestrians: {valid_annotations:,}")
    print(
        f"Excluded annotations: "
        f"{summary['excluded_annotations']:,}"
    )
    print(
        f"Unique identities: "
        f"{summary['unique_pedestrian_identities']:,}"
    )
    print(
        f"Mean occupancy: "
        f"{summary['mean_occupancy']:.2f}"
    )
    print(
        f"Minimum occupancy: "
        f"{summary['minimum_occupancy']}"
    )
    print(
        f"Maximum occupancy: "
        f"{summary['maximum_occupancy']}"
    )
    print(
        f"Internal checks: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    require(
        summary["successful"],
        f"Verification failed: {sequence_name}",
    )

    return (
        summary,
        occupancy,
        trajectories,
        class_distribution,
    )


# ============================================================
# 11. TrackEval configuration
# ============================================================

def create_trackeval_configuration():
    """Prepare settings for the later tracking evaluation."""

    dataset_configuration = (
        trackeval.datasets.MotChallenge2DBox
        .get_default_dataset_config()
    )

    dataset_configuration.update({
        "GT_FOLDER": str(TRAIN_DIRECTORY),
        "TRACKERS_FOLDER": str(
            OUTPUT_DIRECTORY.parent / "predictions"
        ),
        "BENCHMARK": "MOT20",
        "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True,
        "CLASSES_TO_EVAL": ["pedestrian"],
        "DO_PREPROC": True,
        "INPUT_AS_ZIP": False,
        "TRACKER_SUB_FOLDER": "data",
        "SEQ_INFO": EXPECTED_SEQUENCES.copy(),
        "GT_LOC_FORMAT": (
            "{gt_folder}/{seq}/gt/gt.txt"
        ),
    })

    evaluator_configuration = (
        trackeval.Evaluator
        .get_default_eval_config()
    )

    evaluator_configuration.update({
        "USE_PARALLEL": False,
        "PRINT_RESULTS": True,
        "OUTPUT_SUMMARY": True,
        "OUTPUT_DETAILED": True,
        "PLOT_CURVES": False,
    })

    configuration = {
        "trackeval_version": version("trackeval"),
        "dataset_configuration": dataset_configuration,
        "evaluator_configuration": evaluator_configuration,
        "metrics": ["HOTA", "CLEAR", "Identity"],
        "clear_iou_threshold": 0.5,
        "identity_iou_threshold": 0.5,
        "configuration_status": (
            "prepared_not_yet_runtime_tested"
        ),
    }

    save_json(
        configuration,
        OUTPUT_DIRECTORY
        / "trackeval_configuration.json",
    )


# ============================================================
# 12. Main verification sequence
# ============================================================

def main():
    """Analyze all four annotated MOT20 sequences."""

    start_time = time.perf_counter()

    print("=" * 65)
    print("MOT20 GROUND-TRUTH VERIFICATION")
    print("=" * 65)

    print(f"TrackEval: {version('trackeval')}")
    print(f"Dataset: {DATASET_ROOT}")

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    sequence_summaries = []
    occupancy_tables = []
    trajectory_tables = []
    class_tables = []

    for sequence_name in EXPECTED_SEQUENCES:

        (
            summary,
            occupancy,
            trajectories,
            class_distribution,
        ) = analyze_sequence(sequence_name)

        sequence_summaries.append(summary)
        occupancy_tables.append(occupancy)
        trajectory_tables.append(trajectories)
        class_tables.append(class_distribution)

    # Combine results across the four sequences.

    all_occupancy = pd.concat(
        occupancy_tables,
        ignore_index=True,
    )

    all_trajectories = pd.concat(
        trajectory_tables,
        ignore_index=True,
    )

    all_classes = pd.concat(
        class_tables,
        ignore_index=True,
    )

    summary_table = pd.DataFrame([
        {
            key: value
            for key, value in summary.items()
            if key != "checks"
        }
        for summary in sequence_summaries
    ])

    total_annotations = int(
        summary_table["total_annotations"].sum()
    )

    total_valid_pedestrians = int(
        summary_table[
            "valid_pedestrian_annotations"
        ].sum()
    )

    combined_checks = {
        "expected_sequences": (
            len(sequence_summaries) == 4
        ),
        "expected_frames": (
            len(all_occupancy) == EXPECTED_TOTAL_FRAMES
        ),
        "expected_original_annotations": (
            total_annotations
            == EXPECTED_TOTAL_ANNOTATIONS
        ),
        "combined_occupancy_count": (
            int(
                all_occupancy[
                    "ground_truth_count"
                ].sum()
            )
            == total_valid_pedestrians
        ),
        "combined_trajectory_count": (
            int(
                all_trajectories[
                    "observed_frames"
                ].sum()
            )
            == total_valid_pedestrians
        ),
        "combined_class_count": (
            int(
                all_classes[
                    "annotation_count"
                ].sum()
            )
            == total_annotations
        ),
    }

    require(
        all(combined_checks.values()),
        f"Combined checks failed: {combined_checks}",
    )

    # Export the verified ground-truth baseline.

    summary_table.to_csv(
        OUTPUT_DIRECTORY / "sequence_summary.csv",
        index=False,
    )

    all_occupancy.to_csv(
        OUTPUT_DIRECTORY / "frame_occupancy.csv",
        index=False,
    )

    all_trajectories.to_csv(
        OUTPUT_DIRECTORY / "ground_truth_trajectories.csv",
        index=False,
    )

    all_classes.to_csv(
        OUTPUT_DIRECTORY / "annotation_class_distribution.csv",
        index=False,
    )

    create_trackeval_configuration()

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    sequence_checks_passed = sum(
        sum(summary["checks"].values())
        for summary in sequence_summaries
    )

    sequence_checks_total = sum(
        len(summary["checks"])
        for summary in sequence_summaries
    )

    final_summary = {
        "dataset": "MOT20",
        "dataset_role": "independent_evaluation",
        "sequences": sequence_summaries,
        "total_sequences": len(sequence_summaries),
        "total_frames": len(all_occupancy),
        "total_annotations": total_annotations,
        "valid_pedestrian_annotations": (
            total_valid_pedestrians
        ),
        "excluded_annotations": (
            total_annotations - total_valid_pedestrians
        ),
        "total_sequence_local_identities": len(
            all_trajectories
        ),
        "mean_occupancy": float(
            all_occupancy["ground_truth_count"].mean()
        ),
        "maximum_occupancy": int(
            all_occupancy["ground_truth_count"].max()
        ),
        "combined_checks": combined_checks,
        "checks_passed": (
            sequence_checks_passed
            + sum(combined_checks.values())
        ),
        "checks_total": (
            sequence_checks_total
            + len(combined_checks)
        ),
        "elapsed_seconds": elapsed_seconds,
        "successful": True,
    }

    save_json(
        final_summary,
        OUTPUT_DIRECTORY / "verification_summary.json",
    )

    # Print the final results.

    print("\n" + "=" * 65)
    print("FINAL MOT20 GROUND-TRUTH SUMMARY")
    print("=" * 65)

    display_columns = [
        "sequence",
        "frames",
        "total_annotations",
        "valid_pedestrian_annotations",
        "unique_pedestrian_identities",
        "mean_occupancy",
        "maximum_occupancy",
    ]

    print(
        summary_table[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print(f"\nTotal frames: {len(all_occupancy):,}")
    print(f"Total annotations: {total_annotations:,}")
    print(
        f"Valid pedestrian annotations: "
        f"{total_valid_pedestrians:,}"
    )
    print(
        f"Excluded annotations: "
        f"{final_summary['excluded_annotations']:,}"
    )
    print(
        f"Total sequence-local identities: "
        f"{len(all_trajectories):,}"
    )
    print(
        f"Mean occupancy: "
        f"{final_summary['mean_occupancy']:.2f}"
    )
    print(
        f"Maximum occupancy: "
        f"{final_summary['maximum_occupancy']}"
    )
    print(
        f"Internal checks: "
        f"{final_summary['checks_passed']}/"
        f"{final_summary['checks_total']}"
    )
    print(f"Execution seconds: {elapsed_seconds:.2f}")
    print(f"Results directory: {OUTPUT_DIRECTORY}")

    print("\nMOT20 ANNOTATION VERIFICATION COMPLETE.")


# ============================================================
# 13. Script entry point
# ============================================================

if __name__ == "__main__":
    main()
