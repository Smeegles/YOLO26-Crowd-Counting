# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 2026

@author: Kyle D Dattoo
"""

# ================================================================
# SCRIPT 29 - FINAL EXPERIMENT RESULTS CONSOLIDATION
# ================================================================

import hashlib
import json
import shutil

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ================================================================
# 1. PROJECT DIRECTORIES
# ================================================================

PROJECT_ROOT = Path(r"C:\Dev\Projects\YOLO26")
DATA_ROOT = Path(r"D:\YOLO26")

RUNS_ROOT = DATA_ROOT / "runs"
EVALUATION_ROOT = RUNS_ROOT / "evaluation"

TRAINING_DIRECTORY = (
    RUNS_ROOT
    / "training"
    / "full"
    / "20261214_132954"
)

DETECTION_DIRECTORY = (
    EVALUATION_ROOT
    / "detection_counting"
    / "20261216_001550"
)

TRACKING_DIRECTORY = (
    EVALUATION_ROOT
    / "mot20"
    / "trackeval_results"
    / "full"
)

BENCHMARK_DIRECTORY = (
    EVALUATION_ROOT
    / "hardware_benchmark"
    / "20261216_021155_full"
)

VERIFICATION_DIRECTORY = (
    EVALUATION_ROOT
    / "model_verification"
)

OUTPUT_ROOT = RUNS_ROOT / "final_analysis"

MODEL_NAMES = [
    "pretrained_nano",
    "custom_nano",
    "pretrained_small",
    "custom_small",
    "pretrained_medium",
    "custom_medium",
]

CUSTOM_MODELS = [
    "custom_nano",
    "custom_small",
    "custom_medium",
]


# ================================================================
# 2. SOURCE FILES
# ================================================================

SOURCE_FILES = {
    "training_summary": (
        TRAINING_DIRECTORY
        / "combined_training_summary.json"
    ),
    "training_configuration": (
        TRAINING_DIRECTORY
        / "experiment_configuration.json"
    ),
    "training_completion": (
        TRAINING_DIRECTORY
        / "final_sequence_summary.json"
    ),
    "model_verification": (
        VERIFICATION_DIRECTORY
        / "model_verification_summary.json"
    ),
    "detection_comparison": (
        DETECTION_DIRECTORY
        / "model_comparison.csv"
    ),
    "crowd_size_comparison": (
        DETECTION_DIRECTORY
        / "crowd_size_comparison.csv"
    ),
    "detection_configuration": (
        DETECTION_DIRECTORY
        / "experiment_configuration.json"
    ),
    "detection_completion": (
        DETECTION_DIRECTORY
        / "final_sequence_summary.json"
    ),
    "tracking_metrics": (
        TRACKING_DIRECTORY
        / "combined_tracking_metrics.csv"
    ),
    "tracking_counting_metrics": (
        TRACKING_DIRECTORY
        / "combined_counting_metrics.csv"
    ),
    "tracking_completion": (
        TRACKING_DIRECTORY
        / "final_summary.json"
    ),
    "hardware_comparison": (
        BENCHMARK_DIRECTORY
        / "benchmark_comparison.csv"
    ),
    "hardware_runs": (
        BENCHMARK_DIRECTORY
        / "benchmark_runs.csv"
    ),
    "precision_agreement": (
        BENCHMARK_DIRECTORY
        / "precision_agreement.csv"
    ),
    "hardware_configuration": (
        BENCHMARK_DIRECTORY
        / "experiment_configuration.json"
    ),
    "hardware_completion": (
        BENCHMARK_DIRECTORY
        / "final_summary.json"
    ),
}

for model_name in CUSTOM_MODELS:

    SOURCE_FILES[f"{model_name}_epochs"] = (
        TRAINING_DIRECTORY
        / model_name
        / "results.csv"
    )


# ================================================================
# 3. GENERAL UTILITIES
# ================================================================

def read_json(file_path):
    """Read a saved JSON file."""

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def save_json(file_path, data):
    """Write a structured JSON document."""

    with file_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )


def read_csv(file_path):
    """Read a CSV and remove surrounding header whitespace."""

    table = pd.read_csv(file_path)

    table.columns = table.columns.str.strip()

    return table


def save_csv(table, file_path):
    """Export a table without its pandas index."""

    table.to_csv(
        file_path,
        index=False,
    )


def calculate_sha256(file_path):
    """Calculate the SHA256 fingerprint of a source file."""

    file_hash = hashlib.sha256()

    with file_path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            file_hash.update(block)

    return file_hash.hexdigest()


def require(condition, message):
    """Stop consolidation when an important check fails."""

    if not condition:
        raise RuntimeError(message)


def normalize_name(value):
    """Normalize column names for schema matching."""

    return "".join(
        character.lower()
        for character in str(value)
        if character.isalnum()
    )


def find_column(table, candidates):
    """Find a column using explicitly supported aliases."""

    normalized_columns = {
        normalize_name(column): column
        for column in table.columns
    }

    for candidate in candidates:

        normalized_candidate = normalize_name(candidate)

        if normalized_candidate in normalized_columns:

            return normalized_columns[
                normalized_candidate
            ]

    raise KeyError(
        f"Required column not found.\n"
        f"Expected one of: {candidates}\n"
        f"Available columns: {list(table.columns)}"
    )


def standardize_model_column(table):
    """Standardize the model identifier column."""

    model_column = find_column(
        table,
        ["model", "model_name"],
    )

    table = table.rename(
        columns={model_column: "model"}
    )

    table["model"] = (
        table["model"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return table


def verify_model_table(table, expected_models, label):
    """Check that each expected model occurs exactly once."""

    require(
        len(table) == len(expected_models),
        f"{label}: incorrect number of rows",
    )

    require(
        table["model"].is_unique,
        f"{label}: duplicate model identifiers",
    )

    require(
        set(table["model"]) == set(expected_models),
        f"{label}: unexpected model identifiers",
    )


def select_metric_columns(table, metric_mapping):
    """Extract selected metrics with standardized names."""

    result = table[["model"]].copy()

    for output_name, candidates in metric_mapping.items():

        source_column = find_column(
            table,
            candidates,
        )

        result[output_name] = pd.to_numeric(
            table[source_column],
            errors="raise",
        )

        require(
            np.isfinite(result[output_name]).all(),
            f"Invalid values in {output_name}",
        )

    return result


# ================================================================
# 4. SOURCE FILE VERIFICATION
# ================================================================

def verify_source_files():
    """Confirm all source files exist and record fingerprints."""

    records = []

    for source_name, file_path in SOURCE_FILES.items():

        require(
            file_path.is_file(),
            f"Missing source file: {file_path}",
        )

        require(
            file_path.stat().st_size > 0,
            f"Empty source file: {file_path}",
        )

        records.append({
            "source": source_name,
            "path": str(file_path),
            "size_bytes": file_path.stat().st_size,
            "sha256": calculate_sha256(file_path),
            "modified_time": datetime.fromtimestamp(
                file_path.stat().st_mtime
            ).isoformat(),
        })

        print(f"FOUND: {source_name}")

    return pd.DataFrame(records)


def verify_completed_experiment(
    source_name,
    expected_values,
):
    """Verify experiment completion using its saved schema."""

    summary = read_json(
        SOURCE_FILES[source_name]
    )

    require(
        isinstance(summary, dict),
        f"{source_name}: expected a JSON object",
    )

    # Newer experiments use an explicit success flag.

    if "successful" in summary:

        require(
            summary["successful"] is True,
            f"{source_name}: experiment not marked successful",
        )

    # Earlier experiments use model completion counts.

    elif (
        "successful_models" in summary
        and "requested_models" in summary
    ):

        require(
            summary["requested_models"] > 0,
            f"{source_name}: invalid requested model count",
        )

        require(
            summary["successful_models"]
            == summary["requested_models"],
            f"{source_name}: not all models completed",
        )

    else:

        raise RuntimeError(
            f"{source_name}: unrecognized completion schema"
        )

    # Verify experiment-specific expected values.

    for field_name, expected_value in expected_values.items():

        actual_value = summary.get(field_name)

        require(
            actual_value == expected_value,
            f"{source_name}: {field_name} "
            f"expected {expected_value}, "
            f"found {actual_value}",
        )

    print(f"VERIFIED: {source_name}")

    return summary


# ================================================================
# 5. TRAINING RESULTS
# ================================================================

def consolidate_training():
    """Combine training curves and final epoch metrics."""

    training_summary = read_json(
        SOURCE_FILES["training_summary"]
    )

    require(
        isinstance(training_summary, list),
        "Expected a list of training summaries",
    )

    training_table = pd.json_normalize(
        training_summary,
        sep=".",
    )

    training_table = standardize_model_column(
        training_table
    )
    
    # Training summaries use short model-size identifiers.
    # Convert them to the evaluation model identifiers.

    training_model_mapping = {
        "nano": "custom_nano",
        "small": "custom_small",
        "medium": "custom_medium",
    }

    training_table["model"] = (
        training_table["model"]
        .replace(training_model_mapping)
    )
    
    verify_model_table(
        training_table,
        CUSTOM_MODELS,
        "Training summary",
    )
    
    # Verify individual training outcomes.

    require(
        training_table["training_successful"].eq(True).all(),
        "One or more training runs were unsuccessful",
    )

    require(
        training_table["requested_epochs"].eq(40).all(),
        "Unexpected requested training epoch count",
    )

    require(
        training_table["completed_epochs"].eq(40).all(),
        "One or more models did not complete 40 epochs",
    )

    require(
        training_table["process_return_code"].eq(0).all(),
        "A training subprocess returned an error",
    )

    print("VERIFIED: all three training runs completed")

    epoch_tables = []
    final_epoch_records = []

    metric_mapping = {
        "training_final_precision": [
            "metrics/precision(B)",
        ],
        "training_final_recall": [
            "metrics/recall(B)",
        ],
        "training_final_map50": [
            "metrics/mAP50(B)",
        ],
        "training_final_map50_95": [
            "metrics/mAP50-95(B)",
        ],
        "training_final_val_box_loss": [
            "val/box_loss",
        ],
        "training_final_val_cls_loss": [
            "val/cls_loss",
        ],
    }

    for model_name in CUSTOM_MODELS:

        epoch_table = read_csv(
            SOURCE_FILES[f"{model_name}_epochs"]
        )

        epoch_column = find_column(
            epoch_table,
            ["epoch"],
        )

        epoch_numbers = pd.to_numeric(
            epoch_table[epoch_column],
            errors="raise",
        ).to_numpy()

        require(
            len(epoch_table) == 40,
            f"{model_name}: expected 40 epochs",
        )

        require(
            np.array_equal(
                epoch_numbers,
                np.arange(1, 41),
            ),
            f"{model_name}: unexpected epoch sequence",
        )

        epoch_table.insert(
            0,
            "model",
            model_name,
        )

        epoch_tables.append(epoch_table)

        final_epoch = epoch_table.iloc[-1]

        record = {
            "model": model_name,
            "training_epochs": len(epoch_table),
        }

        for metric_name, candidates in metric_mapping.items():

            source_column = find_column(
                epoch_table,
                candidates,
            )

            metric_value = float(
                final_epoch[source_column]
            )

            require(
                np.isfinite(metric_value),
                f"{model_name}: invalid final epoch metric",
            )

            record[metric_name] = metric_value

        final_epoch_records.append(record)

        print(
            f"VERIFIED: {model_name} "
            f"training epochs 1-40"
        )

    all_epochs = pd.concat(
        epoch_tables,
        ignore_index=True,
    )

    final_epochs = pd.DataFrame(
        final_epoch_records
    )

    training_comparison = training_table.merge(
        final_epochs,
        on="model",
        how="inner",
        validate="one_to_one",
    )

     # Extract standardized training cost metrics.

    training_cost_mapping = {
        "training_elapsed_seconds": [
            "process_elapsed_seconds",
        ],
        "training_gpu_energy_wh": [
            "gpu_energy_wh_estimated",
        ],
        "training_energy_covered_seconds": [
            "gpu_energy_covered_seconds",
        ],
        "training_mean_cpu_utilization_percent": [
            "cpu_utilization_percent_average",
        ],
        "training_peak_ram_gib": [
            "ram_used_gib_peak",
        ],
        "training_mean_gpu_utilization_percent": [
            "gpu_utilization_percent_average",
        ],
        "training_peak_gpu_memory_mib": [
            "gpu_memory_used_mib_peak",
        ],
        "training_mean_gpu_power_w": [
            "gpu_power_w_average",
        ],
        "training_peak_gpu_temperature_c": [
            "gpu_temperature_c_peak",
        ],
    }

    training_cost_metrics = select_metric_columns(
        training_table,
        training_cost_mapping,
    )

    training_metrics = final_epochs.merge(
        training_cost_metrics,
        on="model",
        validate="one_to_one",
    )

    training_metrics["training_elapsed_minutes"] = (
        training_metrics["training_elapsed_seconds"]
        / 60
    )

    training_metrics["training_energy_coverage_percent"] = (
        training_metrics["training_energy_covered_seconds"]
        / training_metrics["training_elapsed_seconds"]
        * 100
    )

    return training_comparison, all_epochs, training_metrics


# ================================================================
# 6. DETECTION AND COUNTING RESULTS
# ================================================================

def consolidate_detection():
    """Read the six-model detection and counting evaluation."""

    detection_table = read_csv(
        SOURCE_FILES["detection_comparison"]
    )

    detection_table = standardize_model_column(
        detection_table
    )

    verify_model_table(
        detection_table,
        MODEL_NAMES,
        "Detection comparison",
    )
    
    require(
        detection_table["successful"].eq(True).all(),
        "One or more detection evaluations failed",
    )

    require(
        detection_table["images"].eq(1000).all(),
        "Unexpected detection evaluation image count",
    )

    require(
        detection_table["total_ground_truth"].eq(22512).all(),
        "Unexpected CrowdHuman ground-truth count",
    )

    print("VERIFIED: CrowdHuman evaluation coverage")

    metric_mapping = {
        "model_parameter_count": [
            "parameter_count",
        ],
        "model_size_bytes": [
            "model_size_bytes",
        ],
        "model_size_mib": [
            "model_size_mib",
        ],
        
        "crowdhuman_ap50": [
            "ap50",
        ],
        "crowdhuman_ap50_95": [
            "ap50_95",
        ],
        "crowdhuman_precision": [
            "precision_at_025",
        ],
        "crowdhuman_recall": [
            "recall_at_025",
        ],
        "crowdhuman_f1": [
            "f1_at_025",
        ],
        "crowdhuman_counting_mae": [
            "mae",
        ],
        "crowdhuman_counting_rmse": [
            "rmse",
        ],
        "crowdhuman_counting_bias": [
            "mean_signed_error",
        ],
        "crowdhuman_batch_throughput": [
            "prediction_images_per_second",
        ],
    }

    selected_metrics = select_metric_columns(
        detection_table,
        metric_mapping,
    )

    probability_columns = [
        "crowdhuman_ap50",
        "crowdhuman_ap50_95",
        "crowdhuman_precision",
        "crowdhuman_recall",
        "crowdhuman_f1",
    ]

    for column in probability_columns:

        require(
            selected_metrics[column].between(
                0,
                1,
            ).all(),
            f"Unexpected metric scale: {column}",
        )

    require(
        (
            selected_metrics["crowdhuman_counting_rmse"]
            >= selected_metrics["crowdhuman_counting_mae"]
            - 1e-9
        ).all(),
        "CrowdHuman RMSE is smaller than MAE",
    )

    crowd_table = read_csv(
        SOURCE_FILES["crowd_size_comparison"]
    )

    crowd_table = standardize_model_column(
        crowd_table
    )

    require(
        set(crowd_table["model"]) == set(MODEL_NAMES),
        "Unexpected crowd-size model identifiers",
    )

    require(
        len(crowd_table) == 30,
        "Expected six models and five crowd-size bins",
    )

    require(
        (crowd_table.groupby("model").size() == 5).all(),
        "Incorrect number of crowd-size bins",
    )

    print("VERIFIED: six detection models")
    print("VERIFIED: 30 crowd-size comparison rows")

    return detection_table, crowd_table, selected_metrics


# ================================================================
# 7. MOT20 TRACKING RESULTS
# ================================================================

def consolidate_tracking():
    """Combine TrackEval metrics and occupancy counting metrics."""

    tracking_table = read_csv(
        SOURCE_FILES["tracking_metrics"]
    )

    counting_table = read_csv(
        SOURCE_FILES["tracking_counting_metrics"]
    )

    tracking_table = standardize_model_column(
        tracking_table
    )

    counting_table = standardize_model_column(
        counting_table
    )

    verify_model_table(
        tracking_table,
        MODEL_NAMES,
        "MOT20 tracking metrics",
    )

    verify_model_table(
        counting_table,
        MODEL_NAMES,
        "MOT20 counting metrics",
    )
    
    # Confirm that the tables contain combined sequence results.

    require(
        tracking_table["sequence"].eq("COMBINED_SEQ").all(),
        "Unexpected tracking sequence identifier",
    )
    
    require(
        counting_table["sequence"].eq("COMBINED_SEQ").all(),
        "Unexpected counting sequence identifier",
    )
    
    require(
        counting_table["detection_frames"].eq(8931).all(),
        "Unexpected MOT20 detection frame count",
    )
    
    require(
        counting_table["tracking_frames"].eq(8931).all(),
        "Unexpected MOT20 tracking frame count",
    )
    
    require(
        counting_table["detection_total_ground_truth"]
        .eq(1134614).all(),
        "Unexpected MOT20 detection ground-truth count",
    )
    
    require(
        counting_table["tracking_total_ground_truth"]
        .eq(1134614).all(),
        "Unexpected MOT20 tracking ground-truth count",
    )
    
    print("VERIFIED: MOT20 evaluation coverage")

    tracking_mapping = {
        "mot20_hota_percent": ["HOTA"],
        "mot20_deta_percent": ["DetA"],
        "mot20_assa_percent": ["AssA"],
        "mot20_loca_percent": ["LocA"],
        "mot20_mota_percent": ["MOTA"],
        "mot20_motp_percent": ["MOTP"],
        "mot20_idf1_percent": ["IDF1"],
        "mot20_identity_switches": [
            "IDSW",
            "identity_switches",
        ],
        "mot20_fragmentations": [
            "Frag",
            "fragmentations",
        ],
    }

    counting_mapping = {
        "mot20_detection_mae": [
            "detection_mae",
        ],
        "mot20_tracking_mae": [
            "tracking_mae",
        ],
        "mot20_detection_rmse": [
            "detection_rmse",
        ],
        "mot20_tracking_rmse": [
            "tracking_rmse",
        ],
        "mot20_tracking_bias": [
            "tracking_mean_signed_error",
        ],
        "mot20_tracking_nae_percent": [
            "tracking_normalized_absolute_error_percent",
        ],
    }

    selected_tracking = select_metric_columns(
        tracking_table,
        tracking_mapping,
    )

    selected_counting = select_metric_columns(
        counting_table,
        counting_mapping,
    )

    selected_metrics = selected_tracking.merge(
        selected_counting,
        on="model",
        validate="one_to_one",
    )

    percentage_columns = [
        "mot20_hota_percent",
        "mot20_deta_percent",
        "mot20_assa_percent",
        "mot20_loca_percent",
        "mot20_motp_percent",
        "mot20_idf1_percent",
    ]

    for column in percentage_columns:

        require(
            selected_metrics[column].between(
                0,
                100.000001,
            ).all(),
            f"Unexpected tracking metric scale: {column}",
        )

    require(
        (
            selected_metrics["mot20_tracking_rmse"]
            >= selected_metrics["mot20_tracking_mae"]
            - 1e-9
        ).all(),
        "MOT20 tracking RMSE is smaller than MAE",
    )

    print("VERIFIED: six MOT20 tracking models")

    return (
        tracking_table,
        counting_table,
        selected_metrics,
    )


# ================================================================
# 8. HARDWARE BENCHMARK RESULTS
# ================================================================

def consolidate_hardware():
    """Verify and consolidate the repeated hardware benchmarks."""

    hardware_table = read_csv(
        SOURCE_FILES["hardware_comparison"]
    )

    run_table = read_csv(
        SOURCE_FILES["hardware_runs"]
    )

    agreement_table = read_csv(
        SOURCE_FILES["precision_agreement"]
    )

    hardware_table = standardize_model_column(
        hardware_table
    )

    run_table = standardize_model_column(
        run_table
    )

    require(
        len(hardware_table) == 10,
        "Expected ten hardware configurations",
    )

    require(
        hardware_table["configuration"].is_unique,
        "Duplicate hardware configurations",
    )

    require(
        len(run_table) == 30,
        "Expected 30 hardware benchmark runs",
    )

    require(
        (run_table["frames"] == 300).all(),
        "Unexpected hardware benchmark frame count",
    )

    require(
        int(run_table["frames"].sum()) == 9000,
        "Expected 9000 measured frame evaluations",
    )

    require(
        (run_table["checks_passed"] == 8).all(),
        "A hardware benchmark run failed verification",
    )

    require(
        (run_table["checks_total"] == 8).all(),
        "Unexpected hardware verification count",
    )

    require(
        not run_table.duplicated(
            ["configuration", "repetition"]
        ).any(),
        "Duplicate benchmark repetitions",
    )

    require(
        (run_table.groupby("configuration").size() == 3).all(),
        "Expected three repetitions per configuration",
    )

    expected_configurations = {
        f"{model_name}_gpu_fp32"
        for model_name in MODEL_NAMES
    }

    for model_name in [
        "pretrained_nano",
        "custom_nano",
    ]:

        expected_configurations.add(
            f"{model_name}_cpu_fp32"
        )

        expected_configurations.add(
            f"{model_name}_gpu_fp16"
        )

    require(
        set(run_table["configuration"])
        == expected_configurations,
        "Unexpected benchmark configurations",
    )

    require(
        set(hardware_table["configuration"])
        == expected_configurations,
        "Hardware comparison configuration mismatch",
    )

    require(
        len(agreement_table) == 6,
        "Expected six FP16 agreement comparisons",
    )

    require(
        (agreement_table["frames"] == 300).all(),
        "Unexpected precision comparison frame count",
    )

    # Recompute throughput means from individual runs.

    for configuration_name, group in run_table.groupby(
        "configuration"
    ):

        saved_row = hardware_table[
            hardware_table["configuration"]
            == configuration_name
        ].iloc[0]

        actual_mean = group["processing_fps"].mean()

        require(
            np.isclose(
                actual_mean,
                saved_row["processing_fps_mean"],
                rtol=1e-8,
                atol=1e-8,
            ),
            f"Throughput mean mismatch: {configuration_name}",
        )

    # Create resource statistics using clearly defined aggregation.

    resource_table = run_table.groupby(
        "configuration",
        as_index=False,
    ).agg(
        maximum_process_ram_gib=(
            "peak_process_ram_gib",
            "max",
        ),
        maximum_gpu_memory_used_mib=(
            "peak_gpu_memory_used_mib",
            "max",
        ),
        maximum_allocated_vram_mib=(
            "peak_allocated_vram_mib",
            "max",
        ),
        maximum_gpu_temperature_c=(
            "peak_gpu_temperature_c",
            "max",
        ),
        minimum_energy_coverage_percent=(
            "energy_coverage_percent",
            "min",
        ),
        maximum_energy_coverage_percent=(
            "energy_coverage_percent",
            "max",
        ),
        minimum_valid_power_samples=(
            "valid_gpu_power_samples",
            "min",
        ),
        maximum_valid_power_samples=(
            "valid_gpu_power_samples",
            "max",
        ),
        minimum_cpu_intraop_threads=(
            "cpu_intraop_threads",
            "min",
        ),
        maximum_cpu_intraop_threads=(
            "cpu_intraop_threads",
            "max",
        ),
    )

    hardware_table = hardware_table.merge(
        resource_table,
        on="configuration",
        validate="one_to_one",
    )

    baseline_names = [
        f"{model_name}_gpu_fp32"
        for model_name in MODEL_NAMES
    ]

    baseline_table = hardware_table[
        hardware_table["configuration"].isin(
            baseline_names
        )
    ].copy()

    verify_model_table(
        baseline_table,
        MODEL_NAMES,
        "GPU FP32 benchmark",
    )

    metric_mapping = {
        "gpu_fp32_fps": [
            "processing_fps_mean",
        ],
        "gpu_fp32_fps_std": [
            "processing_fps_std",
        ],
        "gpu_fp32_p95_latency_ms": [
            "p95_latency_ms_mean",
        ],
        "gpu_fp32_counting_mae": [
            "counting_mae_mean",
        ],
        "gpu_fp32_mean_power_w": [
            "mean_gpu_power_w_mean",
        ],
        "gpu_fp32_energy_joules_per_frame": [
            "estimated_gpu_joules_per_frame_mean",
        ],
        "gpu_fp32_mean_gpu_utilization_percent": [
            "mean_gpu_utilization_percent_mean",
        ],
        "gpu_fp32_maximum_allocated_vram_mib": [
            "maximum_allocated_vram_mib",
        ],
        "gpu_fp32_maximum_total_vram_mib": [
            "maximum_gpu_memory_used_mib",
        ],
        "gpu_fp32_maximum_process_ram_gib": [
            "maximum_process_ram_gib",
        ],
        "gpu_fp32_maximum_temperature_c": [
            "maximum_gpu_temperature_c",
        ],
        "gpu_fp32_minimum_energy_coverage_percent": [
            "minimum_energy_coverage_percent",
        ],
    }

    selected_metrics = select_metric_columns(
        baseline_table,
        metric_mapping,
    )

    print("VERIFIED: ten hardware configurations")
    print("VERIFIED: 30 benchmark runs")
    print("VERIFIED: 9000 measured frame evaluations")
    print("VERIFIED: six FP16 agreement comparisons")

    return (
        hardware_table,
        run_table,
        agreement_table,
        selected_metrics,
    )


# ================================================================
# 9. MASTER MODEL COMPARISON
# ================================================================

def create_master_comparison(
    detection_metrics,
    tracking_metrics,
    hardware_metrics,
    training_metrics,
):
    """Create one master comparison row per model."""

    master_table = pd.DataFrame({
        "model": MODEL_NAMES,
    })

    master_table["model_size"] = (
        master_table["model"]
        .str.split("_")
        .str[-1]
    )

    master_table["training_type"] = (
        master_table["model"]
        .str.split("_")
        .str[0]
    )

    for metric_table in [
        detection_metrics,
        tracking_metrics,
        hardware_metrics,
    ]:

        master_table = master_table.merge(
            metric_table,
            on="model",
            how="left",
            validate="one_to_one",
        )

    require(
        not master_table.isna().any().any(),
        "Missing required model comparison metrics",
    )

    # Pretrained models have no local training results.
    # Missing training values are intentionally left blank.

    master_table = master_table.merge(
        training_metrics,
        on="model",
        how="left",
        validate="one_to_one",
    )

    verify_model_table(
        master_table,
        MODEL_NAMES,
        "Master comparison",
    )

    return master_table


# ================================================================
# 10. CUSTOM TRAINING IMPROVEMENTS
# ================================================================

def calculate_improvements(master_table):
    """Compare matched pretrained and custom model sizes."""

    metrics = {
        "crowdhuman_ap50": "higher",
        "crowdhuman_ap50_95": "higher",
        "crowdhuman_recall": "higher",
        "crowdhuman_f1": "higher",
        "crowdhuman_counting_mae": "lower",
        "crowdhuman_counting_rmse": "lower",
        "mot20_hota_percent": "higher",
        "mot20_mota_percent": "higher",
        "mot20_idf1_percent": "higher",
        "mot20_detection_mae": "lower",
        "mot20_tracking_mae": "lower",
        "mot20_tracking_rmse": "lower",
        "gpu_fp32_fps": "higher",
        "gpu_fp32_p95_latency_ms": "lower",
        "gpu_fp32_energy_joules_per_frame": "lower",
    }

    indexed_table = master_table.set_index(
        "model"
    )

    records = []

    for model_size in [
        "nano",
        "small",
        "medium",
    ]:

        pretrained = indexed_table.loc[
            f"pretrained_{model_size}"
        ]

        custom = indexed_table.loc[
            f"custom_{model_size}"
        ]

        for metric_name, preferred_direction in metrics.items():

            baseline_value = float(
                pretrained[metric_name]
            )

            custom_value = float(
                custom[metric_name]
            )

            absolute_change = (
                custom_value - baseline_value
            )

            if baseline_value != 0:

                relative_change = (
                    absolute_change
                    / abs(baseline_value)
                    * 100
                )

                if preferred_direction == "higher":

                    improvement = relative_change

                else:

                    improvement = -relative_change

            else:

                relative_change = None
                improvement = None

            records.append({
                "model_size": model_size,
                "metric": metric_name,
                "preferred_direction": preferred_direction,
                "pretrained_value": baseline_value,
                "custom_value": custom_value,
                "absolute_change": absolute_change,
                "relative_change_percent": relative_change,
                "improvement_percent": improvement,
            })

    return pd.DataFrame(records)


# ================================================================
# 11. EXPERIMENT INDEX
# ================================================================

def create_experiment_index():
    """Record the locations of experiments and project assets."""

    experiment_index = {
        "project_root": str(PROJECT_ROOT),
        "data_root": str(DATA_ROOT),
        "scripts_directory": str(
            PROJECT_ROOT / "scripts"
        ),
        "earlier_outputs_directory": str(
            PROJECT_ROOT / "outputs"
        ),
        "datasets_directory": str(
            DATA_ROOT / "datasets"
        ),
        "models_directory": str(
            DATA_ROOT / "models"
        ),
        "experiments": {
            "training": str(TRAINING_DIRECTORY),
            "model_verification": str(
                VERIFICATION_DIRECTORY
            ),
            "detection_counting": str(
                DETECTION_DIRECTORY
            ),
            "mot20_tracking": str(
                EVALUATION_ROOT / "mot20"
            ),
            "trackeval": str(TRACKING_DIRECTORY),
            "hardware_benchmark": str(
                BENCHMARK_DIRECTORY
            ),
        },
        "source_files": {
            name: str(path)
            for name, path in SOURCE_FILES.items()
        },
        "pilot_results_excluded": True,
        "original_results_modified": False,
    }

    return experiment_index


# ================================================================
# 12. METHODOLOGY DOCUMENTATION
# ================================================================

def write_methodology(documentation_directory):
    """Preserve the principal experimental methodology."""

    methodology = """# Experimental Methodology

## Research objective

Evaluate pretrained and CrowdHuman-trained YOLO26 Nano,
Small and Medium models for pedestrian detection, occupancy
counting, tracking and computational efficiency.

## Computing environment

- Windows 11
- AMD Ryzen 9 7945HX
- 16 physical CPU cores and 32 logical processors
- 32 GB installed RAM
- NVIDIA GeForce RTX 4080 Laptop GPU
- Approximately 12 GB GPU memory
- Python 3.12.16
- PyTorch 2.11.0+cu128
- Ultralytics 8.4.220
- NVIDIA driver 592.00

## Dataset preparation

CrowdHuman was prepared using a fixed random seed of 42.

The selected dataset contained:

- 5,000 training images
- 1,000 validation images
- 117,190 retained training person annotations
- 22,512 retained validation person annotations

Full-body pedestrian boxes were converted to normalized
YOLO bounding-box annotations. Ignored and non-person
annotations were excluded. Boxes were clipped to image
boundaries where required.

## Model training

Three custom models were initialized from pretrained weights.

- 40 epochs per model
- Image size: 640
- Optimizer: AdamW
- Initial learning rate: 0.002
- Weight decay: 0.0005
- Momentum: 0.9
- Batch sizes: Nano 16, Small 16, Medium 8
- Nominal batch size: 64
- Warm-up: 3 epochs
- Mosaic disabled for the final 10 epochs
- Automatic mixed precision enabled
- Random seed: 42
- Deterministic training requested

Best checkpoints were retained for evaluation.

The saved training configuration is the authoritative
record of all training arguments.

## Detection and counting evaluation

All six models were evaluated on the same 1,000 prepared
CrowdHuman validation images.

- Image size: 640
- Batch size: 8
- Person class only
- FP32 backend
- Prediction confidence threshold: 0.001
- Operational counting confidence threshold: 0.25
- Requested maximum detections: 500

Detection AP was calculated using confidence-ordered
one-to-one matching and 101-point interpolated precision.

IoU thresholds ranged from 0.50 to 0.95 in steps of 0.05.

Counting evaluation included MAE, RMSE, signed error and
normalized absolute error.

## Crowd-size evaluation

Images were grouped according to ground-truth occupancy:

- 1-10 people
- 11-25 people
- 26-50 people
- 51-100 people
- 101 or more people

These groups represent crowd size, not physical density
measured in people per square metre.

## MOT20 tracking evaluation

Four annotated MOT20 sequences were used as a separate
evaluation dataset:

- MOT20-01
- MOT20-02
- MOT20-03
- MOT20-05

The evaluation covered 8,931 unique frames and
53,586 model-frame evaluations.

Valid occupancy annotations were marked class-1
pedestrians.

ByteTrack was used with the following principal settings:

- High confidence threshold: 0.25
- Low confidence threshold: 0.10
- New track threshold: 0.25
- Track buffer: 30 frames
- Matching threshold: 0.8
- Score fusion enabled

Tracking results were evaluated using TrackEval 1.3.0.

Metrics included HOTA, MOTA, IDF1, detection accuracy,
association accuracy, identity switches and fragmentation.

Combined occupancy metrics were calculated across the
individual frames rather than averaging sequence MAEs.

## Density and movement analysis

Earlier video experiments included:

- Frame occupancy
- Track continuity
- Image-space movement trajectories
- Pixel-based movement speeds
- Spatial occupancy grids
- Smoothed occupancy heatmaps
- Spatiotemporal occupancy analysis
- Synthetic perspective calibration

Physical speed and density require real camera calibration.
The synthetic calibration experiment does not establish
physical measurements for the original videos.

## Hardware benchmarking

Ten configurations were evaluated:

- Six GPU FP32 model configurations
- Two Nano CPU FP32 configurations
- Two Nano GPU FP16 configurations

Each full benchmark used:

- 300 preloaded MOT20-03 images
- Three repetitions
- 20 warm-up predictions per run
- Batch size: 1
- Image size: 640
- Confidence threshold: 0.25
- Requested maximum detections: 500
- 15-second cooldown between runs
- Rotated configuration ordering

There were 30 benchmark runs and 9,000 measured
frame evaluations.

The timing excludes image decoding, tracking,
visualization and video encoding.

GPU operations were synchronized for latency measurement.

Resource monitoring used psutil and NVIDIA-SMI.
GPU energy was estimated by integrating sampled power
and extrapolating over the measured interval.

The requested PyTorch intra-operation thread count was 16.
Ultralytics CPU device selection reduced this to eight.
Subsequent GPU runs inherited the reduced setting.

The effective inter-operation thread count remained 16.

## Source of truth

The original CSV and JSON files remain authoritative.
This document is a project methodology summary and should
be checked against the original configurations and scripts
before final academic submission.
"""

    output_path = (
        documentation_directory
        / "experimental_methodology.md"
    )

    output_path.write_text(
        methodology,
        encoding="utf-8",
    )


# ================================================================
# 13. LIMITATIONS DOCUMENTATION
# ================================================================

def write_limitations(documentation_directory):
    """Preserve limitations needed for accurate interpretation."""

    limitations = """# Experimental Limitations

## Dataset independence

The prepared CrowdHuman validation subset was used during
training and checkpoint selection. Its evaluation results
are not an independent held-out test-set estimate.

MOT20 provides a separate dataset evaluation, using its
annotated training sequences. These are not official
MOTChallenge test leaderboard results.

## Annotation handling

Ignored CrowdHuman annotations were excluded from the
converted YOLO labels. Standard YOLO training and the
custom detection evaluation do not necessarily reproduce
official ignore-region handling.

The requested maximum detection count may also influence
evaluation in extremely crowded scenes.

## Detection evaluation

The custom AP implementation is not claimed to be
identical to official CrowdHuman or COCO evaluation.

Training validation mAP and the separately implemented
detection evaluation AP should be reported distinctly.

## Crowd size and physical density

People per image is not equivalent to people per square
metre. Image-space movement speeds are not physical
speeds without camera calibration.

The largest CrowdHuman crowd-size group contains only
18 images, limiting confidence in comparisons for that
group.

## Tracking interpretation

A low identity-switch count does not necessarily indicate
better tracking. Models with poor detection recall have
fewer opportunities to produce identity switches.

TrackEval preprocessing and raw occupancy counting use
different evaluation procedures.

## Hardware generalizability

CPU-only inference was tested on a Ryzen 9 laptop.
Performance on Raspberry Pi or other edge devices
was not measured.

## Timing boundaries

Batch detection throughput, detection-only hardware
benchmark throughput and full tracking throughput are
different measurements and must not be treated as
interchangeable.

The hardware benchmark excludes decoding, tracking,
visualization and encoding.

## Thread configuration

The first six GPU FP32 runs used 16 intra-operation
threads. All subsequent runs used eight after CPU
device selection changed the PyTorch setting.

This is a potential execution-order confounding factor.

## Resource measurements

GPU memory reported by NVIDIA-SMI includes allocations
outside PyTorch and background system activity.

PyTorch allocated memory is not total GPU memory usage.

Process RAM includes Python, loaded models and
preloaded images. It is not model-only memory.

GPU power was sampled rather than measured continuously.
Short benchmark runs contain relatively few samples.

Estimated GPU energy excludes CPU, display and other
system energy consumption.

GPU background energy during CPU inference is not
CPU inference energy.

CPU temperature was not recorded during the benchmark.

## Statistical confidence

Hardware configurations were repeated three times.
The same 300 frames were used in each repetition.

These repetitions measure execution repeatability,
not independent sampling of crowd scenes.

Training was performed once per model size. No formal
statistical significance tests were performed.

The findings should therefore be described as observed
experimental results rather than universal guarantees.
"""

    output_path = (
        documentation_directory
        / "limitations.md"
    )

    output_path.write_text(
        limitations,
        encoding="utf-8",
    )


# ================================================================
# 14. RESEARCH FINDINGS
# ================================================================

def write_findings(
    master_table,
    documentation_directory,
):
    """Generate findings directly from consolidated results."""

    indexed_table = master_table.set_index(
        "model"
    )

    nano = indexed_table.loc["custom_nano"]
    small = indexed_table.loc["custom_small"]
    medium = indexed_table.loc["custom_medium"]

    lines = [
        "# Principal Research Findings",
        "",
        "## Effect of custom training",
        "",
    ]

    for model_size in [
        "nano",
        "small",
        "medium",
    ]:

        pretrained = indexed_table.loc[
            f"pretrained_{model_size}"
        ]

        custom = indexed_table.loc[
            f"custom_{model_size}"
        ]

        detection_mae_reduction = (
            1
            - custom["crowdhuman_counting_mae"]
            / pretrained["crowdhuman_counting_mae"]
        ) * 100

        tracking_mae_reduction = (
            1
            - custom["mot20_tracking_mae"]
            / pretrained["mot20_tracking_mae"]
        ) * 100

        lines.extend([
            f"### {model_size.title()}",
            "",
            (
                "- CrowdHuman AP50-95: "
                f"{pretrained['crowdhuman_ap50_95'] * 100:.2f}%"
                " to "
                f"{custom['crowdhuman_ap50_95'] * 100:.2f}%."
            ),
            (
                "- CrowdHuman counting MAE reduction: "
                f"{detection_mae_reduction:.2f}%."
            ),
            (
                "- MOT20 tracking MAE reduction: "
                f"{tracking_mae_reduction:.2f}%."
            ),
            (
                "- MOT20 HOTA: "
                f"{pretrained['mot20_hota_percent']:.3f}"
                " to "
                f"{custom['mot20_hota_percent']:.3f}."
            ),
            "",
        ])

    lines.extend([
        "## Model deployment trade-offs",
        "",
        "### Custom Nano",
        "",
        (
            "- GPU FP32 benchmark throughput: "
            f"{nano['gpu_fp32_fps']:.3f} FPS."
        ),
        (
            "- MOT20 tracking MAE: "
            f"{nano['mot20_tracking_mae']:.3f} people."
        ),
        "- Candidate for resource-constrained deployment.",
        "",
        "### Custom Small",
        "",
        (
            "- GPU FP32 benchmark throughput: "
            f"{small['gpu_fp32_fps']:.3f} FPS."
        ),
        (
            "- MOT20 tracking MAE: "
            f"{small['mot20_tracking_mae']:.3f} people."
        ),
        (
            "- MOT20 MOTA: "
            f"{small['mot20_mota_percent']:.3f}%."
        ),
        "- Candidate for balanced crowd monitoring.",
        "",
        "### Custom Medium",
        "",
        (
            "- CrowdHuman AP50-95: "
            f"{medium['crowdhuman_ap50_95'] * 100:.2f}%."
        ),
        (
            "- MOT20 HOTA: "
            f"{medium['mot20_hota_percent']:.3f}%."
        ),
        (
            "- MOT20 IDF1: "
            f"{medium['mot20_idf1_percent']:.3f}%."
        ),
        "- Candidate when detection and identity metrics "
        "are prioritized.",
        "",
        "## Interpretation",
        "",
        "These recommendations depend on the evaluated "
        "workloads and deployment objectives.",
        "",
        "Consult limitations.md before making broader "
        "performance or generalization claims.",
    ])

    output_path = (
        documentation_directory
        / "research_findings.md"
    )

    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# ================================================================
# 15. REPORT WRITER GUIDE
# ================================================================

def write_report_guide(documentation_directory):
    """Create a guide to the consolidated research evidence."""

    guide = """# Report Writer Guide

This directory contains supporting research evidence,
not a finished academic paper.

## Recommended report organization

1. Introduction and research questions
2. Related work
3. Dataset preparation and technical methodology
4. Training and experimental evaluation
5. Detection, counting and tracking comparisons
6. Hardware efficiency and deployment trade-offs
7. Limitations and conclusion
8. Member contributions and references

## Primary numerical sources

- master_model_comparison.csv
- training_comparison.csv
- crowd_size_comparison.csv
- tracking_comparison.csv
- hardware_comparison.csv
- custom_training_improvements.csv

## Supporting documentation

- experimental_methodology.md
- research_findings.md
- limitations.md
- experiment_index.json

## Reporting conventions

CrowdHuman AP, precision, recall and F1 are stored as
fractions in the master table. Multiply by 100 when
presenting them as percentages.

TrackEval percentage metrics are already expressed on
a 0-100 scale.

Counting MAE and RMSE are expressed in people per frame
or image.

A positive improvement_percent indicates a change in
the preferred direction for that metric.

Missing local training measurements for pretrained
models are not zero-cost training measurements.

Hardware throughput refers to the specific timing
boundaries described in the methodology.

## Academic preparation

Use the source configurations and original experiment
files to verify important methodological details.

Add appropriate references for YOLO26, CrowdHuman,
MOT20, ByteTrack, TrackEval and other third-party work.

Write the final paper in the authors' own words.

The consolidated documentation is an evidence package
and does not replace the assignment requirements.
"""

    output_path = (
        documentation_directory
        / "report_writer_guide.md"
    )

    output_path.write_text(
        guide,
        encoding="utf-8",
    )


# ================================================================
# 16. MAIN CONSOLIDATION PROCESS
# ================================================================

def main():

    print("=" * 70)
    print("FINAL EXPERIMENT RESULTS CONSOLIDATION")
    print("=" * 70)

    start_time = datetime.now()

    checks = {}

    # ------------------------------------------------------------
    # Verify source files before creating final outputs.
    # ------------------------------------------------------------

    source_manifest = verify_source_files()

    checks["source_files_present"] = True

    verify_completed_experiment(
        "hardware_completion",
        {
            "requested_runs": 30,
            "completed_runs": 30,
            "total_measured_frames": 9000,
            "checks_passed": 240,
            "checks_total": 240,
        },
    )

    checks["hardware_completion"] = True

    verify_completed_experiment(
        "tracking_completion",
        {
            "models_evaluated": 6,
            "sequences_per_model": 4,
            "checks_passed": 270,
            "checks_total": 270,
        },
    )

    checks["tracking_completion"] = True

    verify_completed_experiment(
        "detection_completion",
        {
            "run_id": "20261216_001550",
            "successful_models": 6,
            "requested_models": 6,
            "total_model_image_evaluations": 6000,
        },
    )

    checks["detection_completion"] = True

    verify_completed_experiment(
        "training_completion",
        {
            "run_id": "20261214_132954",
            "successful_models": 3,
            "requested_models": 3,
        },
    )

    checks["training_completion"] = True

    # ------------------------------------------------------------
    # Read and consolidate the source results.
    # ------------------------------------------------------------

    (
        training_table,
        epoch_table,
        training_metrics,
    ) = consolidate_training()

    checks["training_tables"] = True

    (
        detection_table,
        crowd_table,
        detection_metrics,
    ) = consolidate_detection()

    checks["detection_and_crowd_tables"] = True

    (
        tracking_table,
        counting_table,
        tracking_metrics,
    ) = consolidate_tracking()

    checks["tracking_and_counting_tables"] = True

    (
        hardware_table,
        hardware_runs,
        agreement_table,
        hardware_metrics,
    ) = consolidate_hardware()

    checks["hardware_tables"] = True

    master_table = create_master_comparison(
        detection_metrics,
        tracking_metrics,
        hardware_metrics,
        training_metrics,
    )

    checks["master_comparison"] = True

    improvements_table = calculate_improvements(
        master_table
    )

    require(
        len(improvements_table) == 45,
        "Unexpected number of improvement comparisons",
    )

    checks["custom_training_improvements"] = True

    # ------------------------------------------------------------
    # Create a new timestamped output directory.
    # ------------------------------------------------------------

    timestamp = start_time.strftime(
        "%Y%m%d_%H%M%S"
    )

    output_directory = OUTPUT_ROOT / timestamp

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    tables_directory = output_directory / "tables"

    figures_directory = output_directory / "figures"

    documentation_directory = (
        output_directory / "documentation"
    )

    verification_directory = (
        output_directory / "verification"
    )

    source_snapshot_directory = (
        verification_directory / "source_snapshots"
    )

    for directory in [
        tables_directory,
        figures_directory,
        documentation_directory,
        verification_directory,
        source_snapshot_directory,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=False,
        )

    # ------------------------------------------------------------
    # Export consolidated tables.
    # ------------------------------------------------------------

    output_tables = {
        "master_model_comparison.csv": master_table,
        "training_comparison.csv": training_table,
        "training_epoch_results.csv": epoch_table,
        "detection_comparison.csv": detection_table,
        "crowd_size_comparison.csv": crowd_table,
        "tracking_comparison.csv": tracking_metrics,
        "trackeval_combined_metrics.csv": tracking_table,
        "mot20_combined_counting_metrics.csv": counting_table,
        "hardware_comparison.csv": hardware_table,
        "hardware_runs.csv": hardware_runs,
        "precision_agreement.csv": agreement_table,
        "custom_training_improvements.csv": improvements_table,
    }

    for file_name, table in output_tables.items():

        output_path = tables_directory / file_name

        save_csv(
            table,
            output_path,
        )

        reloaded_table = read_csv(
            output_path
        )

        require(
            reloaded_table.shape == table.shape,
            f"Export shape mismatch: {file_name}",
        )

        print(
            f"SAVED: {file_name} "
            f"({len(table)} rows)"
        )

    checks["table_exports"] = True

    # ------------------------------------------------------------
    # Preserve exact copies of the primary source files.
    # ------------------------------------------------------------

    for source_name, source_path in SOURCE_FILES.items():

        snapshot_path = (
            source_snapshot_directory
            / f"{source_name}{source_path.suffix}"
        )

        shutil.copy2(
            source_path,
            snapshot_path,
        )

        expected_hash = source_manifest.loc[
            source_manifest["source"] == source_name,
            "sha256",
        ].iloc[0]

        require(
            calculate_sha256(snapshot_path) == expected_hash,
            f"Source snapshot mismatch: {source_name}",
        )

    checks["source_snapshots_verified"] = True

    save_csv(
        source_manifest,
        verification_directory
        / "source_file_manifest.csv",
    )

    # ------------------------------------------------------------
    # Generate supporting documentation.
    # ------------------------------------------------------------

    experiment_index = create_experiment_index()

    save_json(
        documentation_directory
        / "experiment_index.json",
        experiment_index,
    )

    write_methodology(
        documentation_directory
    )

    write_limitations(
        documentation_directory
    )

    write_findings(
        master_table,
        documentation_directory,
    )

    write_report_guide(
        documentation_directory
    )

    checks["documentation_created"] = True

    # ------------------------------------------------------------
    # Confirm that the original source files remain unchanged.
    # ------------------------------------------------------------

    for record in source_manifest.to_dict(
        orient="records"
    ):

        original_path = Path(
            record["path"]
        )

        require(
            calculate_sha256(original_path)
            == record["sha256"],
            f"Original source changed: {original_path}",
        )

    checks["original_sources_unchanged"] = True

    # ------------------------------------------------------------
    # Save the final verification summary.
    # ------------------------------------------------------------

    elapsed_seconds = (
        datetime.now() - start_time
    ).total_seconds()

    final_summary = {
        "created_at": start_time.isoformat(),
        "output_directory": str(output_directory),
        "source_files": len(source_manifest),
        "source_snapshots": len(SOURCE_FILES),
        "models": len(master_table),
        "training_epochs": len(epoch_table),
        "crowd_size_rows": len(crowd_table),
        "hardware_configurations": len(hardware_table),
        "hardware_runs": len(hardware_runs),
        "hardware_measured_frames": int(
            hardware_runs["frames"].sum()
        ),
        "improvement_comparisons": len(
            improvements_table
        ),
        "exported_tables": len(output_tables),
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "elapsed_seconds": elapsed_seconds,
        "successful": all(checks.values()),
    }

    save_json(
        verification_directory
        / "consolidation_summary.json",
        final_summary,
    )

    # ------------------------------------------------------------
    # Display the principal results.
    # ------------------------------------------------------------

    display_table = master_table[[
        "model",
        "crowdhuman_ap50_95",
        "crowdhuman_counting_mae",
        "mot20_hota_percent",
        "mot20_mota_percent",
        "mot20_idf1_percent",
        "mot20_tracking_mae",
        "gpu_fp32_fps",
    ]].copy()

    display_table["crowdhuman_ap50_95"] *= 100

    display_table = display_table.rename(
        columns={
            "crowdhuman_ap50_95": "AP50-95 (%)",
            "crowdhuman_counting_mae": "CH MAE",
            "mot20_hota_percent": "HOTA",
            "mot20_mota_percent": "MOTA",
            "mot20_idf1_percent": "IDF1",
            "mot20_tracking_mae": "MOT20 MAE",
            "gpu_fp32_fps": "GPU FPS",
        }
    )

    print("\n" + "=" * 70)
    print("MASTER MODEL COMPARISON")
    print("=" * 70)

    print(
        display_table.round(3).to_string(
            index=False
        )
    )

    print("\nFINAL VERIFICATION")

    print(
        json.dumps(
            final_summary,
            indent=4,
        )
    )

    print(f"\nResults directory: {output_directory}")

    print("\nRESULTS CONSOLIDATION COMPLETE.")


# ================================================================
# 17. SCRIPT ENTRY POINT
# ================================================================

if __name__ == "__main__":
    main()