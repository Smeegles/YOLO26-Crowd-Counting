# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 2026

@author: Kyle D Dattoo

MOT20 tracking and counting evaluation.

Modes:
    --mode pilot
        Evaluate Custom Nano on MOT20-01.

    --mode full
        Evaluate all six models on all four sequences.

Uses existing tracking predictions.
No model inference or dataset modification.
"""

# ============================================================
# 1. Imports
# ============================================================

import argparse
import hashlib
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

OUTPUT_ROOT = Path(
    r"D:\YOLO26\runs\evaluation\mot20"
)

PREDICTION_ROOT = (
    OUTPUT_ROOT / "predictions"
)

DIAGNOSTICS_ROOT = (
    OUTPUT_ROOT / "tracking_diagnostics"
)

EVALUATION_ROOT = (
    OUTPUT_ROOT / "trackeval_results"
)

TRACKING_CONFIGURATION_PATH = (
    OUTPUT_ROOT
    / "tracking_experiment_configuration.json"
)

TRACKEVAL_CONFIGURATION_PATH = (
    OUTPUT_ROOT
    / "ground_truth_verification"
    / "trackeval_configuration.json"
)

MODEL_NAMES = [
    "pretrained_nano",
    "custom_nano",
    "pretrained_small",
    "custom_small",
    "pretrained_medium",
    "custom_medium",
]

SEQUENCES = {
    "MOT20-01": 429,
    "MOT20-02": 2782,
    "MOT20-03": 2405,
    "MOT20-05": 3315,
}

EXPECTED_GROUND_TRUTH = {
    "MOT20-01": 19870,
    "MOT20-02": 154742,
    "MOT20-03": 313658,
    "MOT20-05": 646344,
}


# ============================================================
# 3. Utility functions
# ============================================================

def require(condition, message):
    """Stop when a required verification check fails."""

    if not condition:
        raise RuntimeError(message)


def load_json(input_path):
    """Read a JSON configuration or summary."""

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as input_file:

        return json.load(input_file)


def save_json(data, output_path):
    """Save structured results atomically."""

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


def calculate_sha256(file_path):
    """Calculate a SHA256 fingerprint."""

    digest = hashlib.sha256()

    with file_path.open("rb") as input_file:

        while True:

            data = input_file.read(1024 * 1024)

            if not data:
                break

            digest.update(data)

    return digest.hexdigest()


# ============================================================
# 4. Validate completed tracking predictions
# ============================================================

def verify_tracking_outputs(
    model_name,
    sequence_name,
    experiment_fingerprint,
):
    """Verify that script 26 completed successfully."""

    prediction_path = (
        PREDICTION_ROOT
        / model_name
        / "data"
        / f"{sequence_name}.txt"
    )

    diagnostics_directory = (
        DIAGNOSTICS_ROOT
        / model_name
        / sequence_name
    )

    summary_path = (
        diagnostics_directory
        / "sequence_summary.json"
    )

    frame_path = (
        diagnostics_directory
        / "frame_results.csv"
    )

    resource_path = (
        diagnostics_directory
        / "resources.csv"
    )

    require(
        summary_path.is_file(),
        f"Missing tracking summary: {summary_path}",
    )

    summary = load_json(summary_path)

    require(
        summary["successful"],
        f"Incomplete tracking result: {sequence_name}",
    )

    require(
        summary["model"] == model_name
        and summary["sequence"] == sequence_name,
        "Tracking summary identity mismatch.",
    )

    require(
        summary["experiment_fingerprint"]
        == experiment_fingerprint,
        "Tracking experiment fingerprint mismatch.",
    )

    require(
        summary["frames"] == SEQUENCES[sequence_name],
        "Unexpected completed frame count.",
    )

    output_paths = {
        "predictions": prediction_path,
        "frames": frame_path,
        "resources": resource_path,
    }

    for output_name, output_path in output_paths.items():

        require(
            output_path.is_file(),
            f"Missing output: {output_path}",
        )

        require(
            calculate_sha256(output_path)
            == summary["output_sha256"][output_name],
            f"Output fingerprint mismatch: {output_path}",
        )

    print(
        f"Verified: {model_name} / {sequence_name}"
    )

    return summary


# ============================================================
# 5. TrackEval configuration
# ============================================================

def prepare_trackeval_configuration(
    model_name,
    selected_sequences,
    output_directory,
):
    """Configure TrackEval for one model."""

    saved_configuration = load_json(
        TRACKEVAL_CONFIGURATION_PATH
    )

    dataset_configuration = (
        trackeval.datasets.MotChallenge2DBox
        .get_default_dataset_config()
    )

    dataset_configuration.update(
        saved_configuration["dataset_configuration"]
    )

    dataset_configuration.update({
        "TRACKERS_FOLDER": str(PREDICTION_ROOT),
        "TRACKERS_TO_EVAL": [model_name],
        "TRACKER_SUB_FOLDER": "data",
        "OUTPUT_FOLDER": str(output_directory),
        "OUTPUT_SUB_FOLDER": "",
        "CLASSES_TO_EVAL": ["pedestrian"],
        "SEQ_INFO": selected_sequences,
        "SKIP_SPLIT_FOL": True,
        "DO_PREPROC": True,
        "PRINT_CONFIG": False,
    })

    evaluator_configuration = (
        trackeval.Evaluator
        .get_default_eval_config()
    )

    evaluator_configuration.update(
        saved_configuration["evaluator_configuration"]
    )

    evaluator_configuration.update({
        "USE_PARALLEL": False,
        "BREAK_ON_ERROR": True,
        "RETURN_ON_ERROR": False,
        "PRINT_RESULTS": True,
        "PRINT_ONLY_COMBINED": False,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": True,
        "OUTPUT_SUMMARY": True,
        "OUTPUT_DETAILED": True,
        "PLOT_CURVES": False,
    })

    return (
        dataset_configuration,
        evaluator_configuration,
    )


# ============================================================
# 6. Tracking metric extraction
# ============================================================

def extract_tracking_metrics(
    model_name,
    sequence_name,
    pedestrian_results,
):
    """Convert TrackEval results into a comparison row."""

    hota_results = pedestrian_results["HOTA"]
    clear_results = pedestrian_results["CLEAR"]
    identity_results = pedestrian_results["Identity"]
    count_results = pedestrian_results["Count"]

    # HOTA metrics contain arrays across localization
    # thresholds. Report their arithmetic mean.
    #
    # TrackEval internally represents accuracy metrics
    # as fractions. Convert them to percentages.

    summary = {
        "model": model_name,
        "sequence": sequence_name,
    }

    hota_fields = [
        "HOTA",
        "DetA",
        "AssA",
        "LocA",
        "DetRe",
        "DetPr",
        "AssRe",
        "AssPr",
    ]

    for field in hota_fields:

        summary[field] = float(
            np.mean(hota_results[field]) * 100
        )

    clear_percentage_fields = [
        "MOTA",
        "MOTP",
        "CLR_Re",
        "CLR_Pr",
        "MTR",
        "PTR",
        "MLR",
    ]

    for field in clear_percentage_fields:

        summary[field] = float(
            clear_results[field] * 100
        )

    clear_count_fields = [
        "CLR_TP",
        "CLR_FP",
        "CLR_FN",
        "IDSW",
        "Frag",
        "MT",
        "PT",
        "ML",
    ]

    for field in clear_count_fields:

        summary[field] = int(
            clear_results[field]
        )

    for field in ["IDF1", "IDP", "IDR"]:

        summary[field] = float(
            identity_results[field] * 100
        )

    for field in ["IDTP", "IDFP", "IDFN"]:

        summary[field] = int(
            identity_results[field]
        )

    summary["evaluated_ground_truth_observations"] = int(
        count_results["GT_Dets"]
    )

    summary["evaluated_tracking_observations"] = int(
        count_results["Dets"]
    )

    summary["evaluated_ground_truth_identities"] = int(
        count_results["GT_IDs"]
    )

    summary["evaluated_tracking_identities"] = int(
        count_results["IDs"]
    )

    return summary


# ============================================================
# 7. Verify extracted tracking metrics
# ============================================================

def verify_metric_consistency(summary):
    """Check mathematical consistency of TrackEval outputs."""

    ground_truth_count = summary[
        "evaluated_ground_truth_observations"
    ]

    tracking_count = summary[
        "evaluated_tracking_observations"
    ]

    ground_truth_identities = summary[
        "evaluated_ground_truth_identities"
    ]

    expected_mota = (
        1
        - (
            summary["CLR_FN"]
            + summary["CLR_FP"]
            + summary["IDSW"]
        )
        / ground_truth_count
    ) * 100

    idf1_denominator = (
        2 * summary["IDTP"]
        + summary["IDFP"]
        + summary["IDFN"]
    )

    expected_idf1 = (
        2 * summary["IDTP"]
        / idf1_denominator
        * 100
    )

    percentage_fields = [
        "HOTA",
        "DetA",
        "AssA",
        "LocA",
        "MOTP",
        "IDF1",
        "IDP",
        "IDR",
    ]

    checks = {
        "clear_ground_truth_count": (
            summary["CLR_TP"]
            + summary["CLR_FN"]
            == ground_truth_count
        ),
        "clear_prediction_count": (
            summary["CLR_TP"]
            + summary["CLR_FP"]
            == tracking_count
        ),
        "identity_ground_truth_count": (
            summary["IDTP"]
            + summary["IDFN"]
            == ground_truth_count
        ),
        "identity_prediction_count": (
            summary["IDTP"]
            + summary["IDFP"]
            == tracking_count
        ),
        "trajectory_categories": (
            summary["MT"]
            + summary["PT"]
            + summary["ML"]
            == ground_truth_identities
        ),
        "mota_formula": bool(
            np.isclose(
                summary["MOTA"],
                expected_mota,
                atol=1e-6,
            )
        ),
        "idf1_formula": bool(
            np.isclose(
                summary["IDF1"],
                expected_idf1,
                atol=1e-6,
            )
        ),
        "accuracy_metric_ranges": all(
            0 <= summary[field] <= 100.000001
            for field in percentage_fields
        ),
        "finite_metric_values": all(
            np.isfinite(value)
            for value in summary.values()
            if isinstance(value, (int, float))
        ),
    }

    require(
        all(checks.values()),
        f"Metric consistency checks failed: {checks}",
    )

    return checks


# ============================================================
# 8. Frame-level counting evaluation
# ============================================================

def calculate_counting_metrics(
    ground_truth_counts,
    predicted_counts,
):
    """Calculate occupancy errors from saved frame results."""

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

    total_predicted = int(
        predicted_counts.sum()
    )

    return {
        "frames": len(ground_truth_counts),
        "total_ground_truth": total_ground_truth,
        "total_predicted": total_predicted,
        "mean_ground_truth": float(
            ground_truth_counts.mean()
        ),
        "mean_predicted": float(
            predicted_counts.mean()
        ),
        "mae": float(
            absolute_errors.mean()
        ),
        "rmse": float(
            np.sqrt(
                np.mean(errors.astype(float) ** 2)
            )
        ),
        "mean_signed_error": float(
            errors.mean()
        ),
        "median_absolute_error": float(
            np.median(absolute_errors)
        ),
        "p95_absolute_error": float(
            np.percentile(absolute_errors, 95)
        ),
        "maximum_absolute_error": int(
            absolute_errors.max()
        ),
        "normalized_absolute_error_percent": float(
            absolute_errors.sum()
            / total_ground_truth
            * 100
        ),
        "exact_count_accuracy_percent": float(
            np.mean(errors == 0) * 100
        ),
        "aggregate_count_ratio_percent": float(
            total_predicted
            / total_ground_truth
            * 100
        ),
        "undercounted_frames": int(
            np.sum(errors < 0)
        ),
        "overcounted_frames": int(
            np.sum(errors > 0)
        ),
        "exact_count_frames": int(
            np.sum(errors == 0)
        ),
    }


def create_counting_row(
    model_name,
    sequence_name,
    frame_table,
):
    """Compare detection and tracking occupancy."""

    detection_metrics = calculate_counting_metrics(
        frame_table["ground_truth_count"],
        frame_table["detection_count"],
    )

    tracking_metrics = calculate_counting_metrics(
        frame_table["ground_truth_count"],
        frame_table["tracking_count"],
    )

    summary = {
        "model": model_name,
        "sequence": sequence_name,
    }

    for field, value in detection_metrics.items():

        summary[f"detection_{field}"] = value

    for field, value in tracking_metrics.items():

        summary[f"tracking_{field}"] = value

    detection_mae = detection_metrics["mae"]
    tracking_mae = tracking_metrics["mae"]

    summary["tracking_mae_change_percent"] = (
        float(
            (tracking_mae - detection_mae)
            / detection_mae
            * 100
        )
        if detection_mae > 0 else None
    )

    return summary


def evaluate_counting(
    model_name,
    selected_sequences,
    tracking_summaries,
):
    """Evaluate individual and combined counting results."""

    counting_rows = []
    frame_tables = []

    for sequence_name in selected_sequences:

        frame_path = (
            DIAGNOSTICS_ROOT
            / model_name
            / sequence_name
            / "frame_results.csv"
        )

        frame_table = pd.read_csv(frame_path)

        require(
            len(frame_table)
            == SEQUENCES[sequence_name],
            "Unexpected frame table length.",
        )

        require(
            np.array_equal(
                frame_table["frame"].to_numpy(),
                np.arange(
                    1,
                    SEQUENCES[sequence_name] + 1,
                ),
            ),
            "Unexpected frame order.",
        )

        require(
            (frame_table["model"] == model_name).all()
            and (
                frame_table["sequence"] == sequence_name
            ).all(),
            "Frame table identity mismatch.",
        )

        require(
            int(frame_table["ground_truth_count"].sum())
            == EXPECTED_GROUND_TRUTH[sequence_name],
            "Ground-truth occupancy mismatch.",
        )

        counting_row = create_counting_row(
            model_name,
            sequence_name,
            frame_table,
        )

        previous_summary = tracking_summaries[
            sequence_name
        ]

        require(
            np.isclose(
                counting_row["detection_mae"],
                previous_summary[
                    "detection_counting_metrics"
                ]["mae"],
            ),
            "Detection MAE verification failed.",
        )

        require(
            np.isclose(
                counting_row["tracking_mae"],
                previous_summary[
                    "tracking_counting_metrics"
                ]["mae"],
            ),
            "Tracking MAE verification failed.",
        )

        counting_rows.append(counting_row)
        frame_tables.append(frame_table)

    # Combine original frame observations, rather than
    # averaging sequence-level MAE or RMSE values.

    combined_frames = pd.concat(
        frame_tables,
        ignore_index=True,
    )

    combined_row = create_counting_row(
        model_name,
        "COMBINED_SEQ",
        combined_frames,
    )

    counting_rows.append(combined_row)

    return counting_rows


# ============================================================
# 9. Evaluate one model with TrackEval
# ============================================================

def evaluate_model(
    model_name,
    selected_sequences,
    experiment_fingerprint,
    output_directory,
):
    """Evaluate all requested sequences for one model."""

    print("\n" + "=" * 65)
    print(f"EVALUATING MODEL: {model_name}")
    print("=" * 65)

    model_start = time.perf_counter()

    tracking_summaries = {}

    for sequence_name in selected_sequences:

        tracking_summaries[sequence_name] = (
            verify_tracking_outputs(
                model_name,
                sequence_name,
                experiment_fingerprint,
            )
        )

    (
        dataset_configuration,
        evaluator_configuration,
    ) = prepare_trackeval_configuration(
        model_name,
        selected_sequences,
        output_directory,
    )

    model_output_directory = (
        output_directory / model_name
    )

    model_output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_json(
        {
            "dataset_configuration": (
                dataset_configuration
            ),
            "evaluator_configuration": (
                evaluator_configuration
            ),
            "trackeval_version": version("trackeval"),
            "metrics": ["HOTA", "CLEAR", "Identity"],
            "clear_iou_threshold": 0.5,
            "identity_iou_threshold": 0.5,
            "experiment_fingerprint": (
                experiment_fingerprint
            ),
        },
        model_output_directory
        / "evaluation_configuration.json",
    )

    evaluator = trackeval.Evaluator(
        evaluator_configuration
    )

    dataset = (
        trackeval.datasets.MotChallenge2DBox(
            dataset_configuration
        )
    )

    metrics = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR({
            "THRESHOLD": 0.5,
            "PRINT_CONFIG": False,
        }),
        trackeval.metrics.Identity({
            "THRESHOLD": 0.5,
            "PRINT_CONFIG": False,
        }),
    ]

    evaluation_results, evaluation_messages = (
        evaluator.evaluate(
            [dataset],
            metrics,
        )
    )

    dataset_name = dataset.get_name()

    require(
        evaluation_messages[dataset_name][model_name]
        == "Success",
        "TrackEval did not report successful evaluation.",
    )

    model_results = evaluation_results[
        dataset_name
    ][model_name]

    tracking_rows = []
    verification_results = []

    evaluation_sequences = (
        list(selected_sequences.keys())
        + ["COMBINED_SEQ"]
    )

    for sequence_name in evaluation_sequences:

        pedestrian_results = model_results[
            sequence_name
        ]["pedestrian"]

        tracking_row = extract_tracking_metrics(
            model_name,
            sequence_name,
            pedestrian_results,
        )

        checks = verify_metric_consistency(
            tracking_row
        )

        tracking_rows.append(tracking_row)

        verification_results.append({
            "model": model_name,
            "sequence": sequence_name,
            "checks": checks,
            "checks_passed": sum(checks.values()),
            "checks_total": len(checks),
        })

    counting_rows = evaluate_counting(
        model_name,
        selected_sequences,
        tracking_summaries,
    )

    elapsed_seconds = (
        time.perf_counter() - model_start
    )

    model_summary = {
        "model": model_name,
        "sequences": list(selected_sequences.keys()),
        "tracking_results": tracking_rows,
        "counting_results": counting_rows,
        "verification_results": verification_results,
        "elapsed_seconds": elapsed_seconds,
        "successful": True,
    }

    pd.DataFrame(tracking_rows).to_csv(
        model_output_directory
        / "tracking_metrics.csv",
        index=False,
    )

    pd.DataFrame(counting_rows).to_csv(
        model_output_directory
        / "counting_metrics.csv",
        index=False,
    )

    save_json(
        model_summary,
        model_output_directory
        / "evaluation_summary.json",
    )

    print(
        f"\nModel evaluation seconds: "
        f"{elapsed_seconds:.2f}"
    )

    return model_summary


# ============================================================
# 10. Main evaluation controller
# ============================================================

def main():
    """Run pilot or full TrackEval evaluation."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        required=True,
    )

    arguments = parser.parse_args()

    start_time = time.perf_counter()

    tracking_configuration = load_json(
        TRACKING_CONFIGURATION_PATH
    )

    experiment_fingerprint = (
        tracking_configuration[
            "experiment_fingerprint"
        ]
    )

    if arguments.mode == "pilot":

        selected_models = ["custom_nano"]

        selected_sequences = {
            "MOT20-01": SEQUENCES["MOT20-01"],
        }

    else:

        selected_models = MODEL_NAMES.copy()
        selected_sequences = SEQUENCES.copy()

    output_directory = (
        EVALUATION_ROOT / arguments.mode
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("MOT20 TRACKEVAL EVALUATION")
    print("=" * 65)

    print(f"Mode: {arguments.mode}")
    print(f"TrackEval: {version('trackeval')}")
    print(f"Models: {len(selected_models)}")
    print(f"Sequences: {len(selected_sequences)}")
    print("Parallel evaluation: Disabled")

    # Verify all requested outputs before starting
    # potentially expensive metric computation.

    print("\nVERIFYING COMPLETED TRACKING OUTPUTS")

    for model_name in selected_models:

        for sequence_name in selected_sequences:

            verify_tracking_outputs(
                model_name,
                sequence_name,
                experiment_fingerprint,
            )

    model_summaries = []
    all_tracking_rows = []
    all_counting_rows = []

    for model_name in selected_models:

        model_summary = evaluate_model(
            model_name,
            selected_sequences,
            experiment_fingerprint,
            output_directory,
        )

        model_summaries.append(model_summary)

        all_tracking_rows.extend(
            model_summary["tracking_results"]
        )

        all_counting_rows.extend(
            model_summary["counting_results"]
        )

        # Preserve results after each completed model.

        pd.DataFrame(all_tracking_rows).to_csv(
            output_directory
            / "tracking_comparison.csv",
            index=False,
        )

        pd.DataFrame(all_counting_rows).to_csv(
            output_directory
            / "counting_comparison.csv",
            index=False,
        )

        save_json(
            model_summaries,
            output_directory
            / "combined_evaluation_summary.json",
        )

    tracking_table = pd.DataFrame(
        all_tracking_rows
    )

    counting_table = pd.DataFrame(
        all_counting_rows
    )

    combined_tracking = tracking_table.loc[
        tracking_table["sequence"] == "COMBINED_SEQ"
    ]

    combined_counting = counting_table.loc[
        counting_table["sequence"] == "COMBINED_SEQ"
    ]

    combined_tracking.to_csv(
        output_directory
        / "combined_tracking_metrics.csv",
        index=False,
    )

    combined_counting.to_csv(
        output_directory
        / "combined_counting_metrics.csv",
        index=False,
    )

    checks_passed = sum(
        result["checks_passed"]
        for summary in model_summaries
        for result in summary["verification_results"]
    )

    checks_total = sum(
        result["checks_total"]
        for summary in model_summaries
        for result in summary["verification_results"]
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    final_summary = {
        "mode": arguments.mode,
        "models_evaluated": len(model_summaries),
        "sequences_per_model": len(selected_sequences),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "elapsed_seconds": elapsed_seconds,
        "successful": True,
    }

    save_json(
        final_summary,
        output_directory / "final_summary.json",
    )

    # Display the principal tracking results.

    print("\n" + "=" * 65)
    print("COMBINED TRACKING RESULTS")
    print("=" * 65)

    tracking_display_columns = [
        "model",
        "HOTA",
        "DetA",
        "AssA",
        "LocA",
        "MOTA",
        "MOTP",
        "IDF1",
        "IDSW",
        "Frag",
        "MT",
        "ML",
    ]

    print(
        combined_tracking[
            tracking_display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    # Display independently calculated occupancy errors.

    print("\n" + "=" * 65)
    print("COMBINED COUNTING RESULTS")
    print("=" * 65)

    counting_display_columns = [
        "model",
        "detection_mae",
        "tracking_mae",
        "detection_rmse",
        "tracking_rmse",
        "tracking_mean_signed_error",
        "tracking_normalized_absolute_error_percent",
    ]

    print(
        combined_counting[
            counting_display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(
        f"\nModels evaluated: "
        f"{len(model_summaries)}/{len(selected_models)}"
    )

    print(
        f"Metric consistency checks: "
        f"{checks_passed}/{checks_total}"
    )

    print(
        f"Execution seconds: {elapsed_seconds:.2f}"
    )

    print(f"Results directory: {output_directory}")

    print("\nMOT20 TRACKEVAL EVALUATION COMPLETE.")


# ============================================================
# 11. Script entry point
# ============================================================

if __name__ == "__main__":
    main()


