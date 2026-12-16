# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 2026

@author: Kyle D Dattoo
"""

# ================================================================
# SCRIPT 30 - FINAL RESEARCH FIGURES
# ================================================================

import hashlib
import json

from datetime import datetime
from pathlib import Path

import matplotlib

# Use a non-interactive backend for reliable file export.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import Patch


# ================================================================
# 1. PROJECT DIRECTORIES
# ================================================================

ANALYSIS_DIRECTORY = Path(
    r"D:\YOLO26\runs\final_analysis\20261216_025243"
)

TABLES_DIRECTORY = ANALYSIS_DIRECTORY / "tables"

FIGURES_DIRECTORY = ANALYSIS_DIRECTORY / "figures"

DOCUMENTATION_DIRECTORY = (
    ANALYSIS_DIRECTORY / "documentation"
)

VERIFICATION_DIRECTORY = (
    ANALYSIS_DIRECTORY / "verification"
)

PNG_DIRECTORY = FIGURES_DIRECTORY / "png"

PDF_DIRECTORY = FIGURES_DIRECTORY / "pdf"

MODEL_SIZES = [
    "nano",
    "small",
    "medium",
]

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

MODEL_COLORS = {
    "nano": "#0072B2",
    "small": "#009E73",
    "medium": "#D55E00",
}

PRETRAINED_COLOR = "#B8B8B8"
CUSTOM_COLOR = "#0072B2"

SINGLE_COLUMN_WIDTH = 3.5
DOUBLE_COLUMN_WIDTH = 7.16

FIGURE_DPI = 300

FIGURE_RECORDS = []


# ================================================================
# 2. PUBLICATION FIGURE SETTINGS
# ================================================================

def configure_plot_style():
    """Configure consistent publication-oriented styling."""

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#D5D5D5",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": FIGURE_DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
    })


# ================================================================
# 3. GENERAL UTILITIES
# ================================================================

def require(condition, message):
    """Stop execution when an important check fails."""

    if not condition:

        raise RuntimeError(message)


def calculate_sha256(file_path):
    """Calculate a file fingerprint."""

    file_hash = hashlib.sha256()

    with file_path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            file_hash.update(block)

    return file_hash.hexdigest()


def read_table(file_name):
    """Load a consolidated CSV table."""

    file_path = TABLES_DIRECTORY / file_name

    require(
        file_path.is_file(),
        f"Missing source table: {file_path}",
    )

    table = pd.read_csv(file_path)

    table.columns = table.columns.str.strip()

    require(
        not table.empty,
        f"Empty source table: {file_name}",
    )

    return table


def save_json(file_path, data):
    """Save structured verification information."""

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


def create_figure(
    width=DOUBLE_COLUMN_WIDTH,
    height=3.0,
    rows=1,
    columns=1,
):
    """Create a consistently formatted figure."""

    figure, axes = plt.subplots(
        nrows=rows,
        ncols=columns,
        figsize=(width, height),
        layout="constrained",
        squeeze=False,
    )

    return figure, axes


def format_axis(axis, grid_axis="y"):
    """Apply consistent grid and axis formatting."""

    axis.grid(False)

    axis.grid(
        True,
        axis=grid_axis,
    )

    axis.set_axisbelow(True)


def add_panel_label(axis, label):
    """Add a panel identifier to a multi-panel figure."""

    axis.set_title(
        label,
        loc="left",
        fontweight="bold",
    )


def add_bar_labels(axis, bars, decimal_places=1):
    """Add numerical labels above bars."""

    axis.bar_label(
        bars,
        fmt=f"%.{decimal_places}f",
        padding=3,
        fontsize=7,
    )


def add_y_headroom(axis, fraction=0.18):
    """Provide space above bars for numerical labels."""

    lower_limit, upper_limit = axis.get_ylim()

    if upper_limit > 0:

        axis.set_ylim(
            lower_limit,
            upper_limit * (1 + fraction),
        )


def get_custom_models(master_table):
    """Return custom models in Nano, Small, Medium order."""

    return (
        master_table
        .set_index("model")
        .loc[CUSTOM_MODELS]
        .reset_index()
    )


def training_type_legend():
    """Create a shared pretrained/custom legend."""

    return [
        Patch(
            facecolor="white",
            edgecolor="#555555",
            hatch="///",
            label="Pretrained",
        ),
        Patch(
            facecolor="#555555",
            edgecolor="#555555",
            label="Custom",
        ),
    ]


# ================================================================
# 4. FIGURE EXPORT
# ================================================================

def save_figure(
    figure,
    figure_name,
    title,
    caption,
    source_tables,
    interpretation_note,
):
    """Export PNG and vector PDF versions of a figure."""

    png_path = PNG_DIRECTORY / f"{figure_name}.png"

    pdf_path = PDF_DIRECTORY / f"{figure_name}.pdf"

    figure.savefig(
        png_path,
        dpi=FIGURE_DPI,
    )

    figure.savefig(
        pdf_path,
        format="pdf",
        metadata={
            "Title": title,
            "Subject": caption,
        },
    )

    plt.close(figure)

    require(
        png_path.is_file(),
        f"PNG export failed: {figure_name}",
    )

    require(
        pdf_path.is_file(),
        f"PDF export failed: {figure_name}",
    )

    require(
        png_path.stat().st_size > 0,
        f"Empty PNG: {figure_name}",
    )

    require(
        pdf_path.stat().st_size > 0,
        f"Empty PDF: {figure_name}",
    )

    # Verify basic file format signatures.

    with png_path.open("rb") as file:

        require(
            file.read(8) == b"\x89PNG\r\n\x1a\n",
            f"Invalid PNG signature: {figure_name}",
        )

    with pdf_path.open("rb") as file:

        require(
            file.read(5) == b"%PDF-",
            f"Invalid PDF signature: {figure_name}",
        )

    FIGURE_RECORDS.append({
        "figure": figure_name,
        "title": title,
        "caption": caption,
        "source_tables": source_tables,
        "interpretation_note": interpretation_note,
        "png_path": str(
            png_path.relative_to(ANALYSIS_DIRECTORY)
        ),
        "pdf_path": str(
            pdf_path.relative_to(ANALYSIS_DIRECTORY)
        ),
        "png_size_bytes": png_path.stat().st_size,
        "pdf_size_bytes": pdf_path.stat().st_size,
        "png_sha256": calculate_sha256(png_path),
        "pdf_sha256": calculate_sha256(pdf_path),
    })

    print(f"SAVED: {figure_name} (PNG + PDF)")


# ================================================================
# 5. REUSABLE COMPARISON PLOTS
# ================================================================

def plot_paired_models(
    axis,
    master_table,
    metric,
    ylabel,
    scale=1.0,
    decimal_places=1,
    show_legend=True,
):
    """Plot matched pretrained and custom model comparisons."""

    indexed_table = master_table.set_index("model")

    positions = np.arange(len(MODEL_SIZES))

    bar_width = 0.34

    for index, model_size in enumerate(MODEL_SIZES):

        color = MODEL_COLORS[model_size]

        pretrained_value = (
            indexed_table.loc[
                f"pretrained_{model_size}",
                metric,
            ]
            * scale
        )

        custom_value = (
            indexed_table.loc[
                f"custom_{model_size}",
                metric,
            ]
            * scale
        )

        pretrained_bars = axis.bar(
            positions[index] - bar_width / 2,
            pretrained_value,
            width=bar_width,
            facecolor="white",
            edgecolor=color,
            hatch="///",
            linewidth=1.1,
        )

        custom_bars = axis.bar(
            positions[index] + bar_width / 2,
            custom_value,
            width=bar_width,
            color=color,
            edgecolor=color,
        )

        add_bar_labels(
            axis,
            pretrained_bars,
            decimal_places,
        )

        add_bar_labels(
            axis,
            custom_bars,
            decimal_places,
        )

    axis.set_xticks(
        positions,
        ["Nano", "Small", "Medium"],
    )

    axis.set_ylabel(ylabel)

    axis.set_ylim(bottom=0)

    add_y_headroom(axis)

    format_axis(axis)

    if show_legend:

        axis.legend(
            handles=training_type_legend(),
            loc="upper left",
        )


def plot_custom_models(
    axis,
    custom_table,
    metric,
    ylabel,
    decimal_places=1,
    scale=1.0,
):
    """Plot a metric for the three custom models."""

    values = custom_table[metric] * scale

    colors = [
        MODEL_COLORS[model_size]
        for model_size in MODEL_SIZES
    ]

    bars = axis.bar(
        ["Nano", "Small", "Medium"],
        values,
        color=colors,
        width=0.58,
    )

    add_bar_labels(
        axis,
        bars,
        decimal_places,
    )

    axis.set_ylabel(ylabel)

    axis.set_ylim(bottom=0)

    add_y_headroom(axis)

    format_axis(axis)


# ================================================================
# 6. FIGURE 01 - TRAINING VALIDATION MAP
# ================================================================

def figure_training_map(epoch_table):
    """Compare validation mAP across all training epochs."""

    figure, axes = create_figure(
        height=2.9,
        columns=2,
    )

    metrics = [
        (
            "metrics/mAP50(B)",
            "Validation mAP50 (%)",
            "(a) mAP50",
        ),
        (
            "metrics/mAP50-95(B)",
            "Validation mAP50-95 (%)",
            "(b) mAP50-95",
        ),
    ]

    for axis, metric_information in zip(
        axes.flat,
        metrics,
    ):

        metric, ylabel, panel_label = metric_information

        for model_size in MODEL_SIZES:

            model_name = f"custom_{model_size}"

            model_epochs = epoch_table[
                epoch_table["model"] == model_name
            ].sort_values("epoch")

            axis.plot(
                model_epochs["epoch"],
                model_epochs[metric] * 100,
                color=MODEL_COLORS[model_size],
                label=model_size.title(),
            )

        axis.axvline(
            30.5,
            color="#777777",
            linestyle=":",
            linewidth=1.0,
        )

        axis.set_xlabel("Training epoch")

        axis.set_ylabel(ylabel)

        axis.set_xlim(1, 40)

        axis.set_xticks(
            [1, 10, 20, 30, 40]
        )

        add_panel_label(
            axis,
            panel_label,
        )

        format_axis(axis)

        axis.legend(loc="lower right")

    save_figure(
        figure,
        "01_training_validation_map",
        "Training validation mAP",
        (
            "Validation mAP50 and mAP50-95 across 40 "
            "training epochs for YOLO26 Nano, Small "
            "and Medium. The vertical dotted line "
            "marks the transition to the final ten "
            "epochs without mosaic augmentation."
        ),
        ["training_epoch_results.csv"],
        (
            "The curves describe validation performance "
            "under a fixed training budget. They do not "
            "establish independent test-set performance "
            "or prove complete convergence."
        ),
    )


# ================================================================
# 7. FIGURE 02 - TRAINING AND VALIDATION LOSSES
# ================================================================

def figure_training_losses(epoch_table):
    """Compare training and validation box and class losses."""

    figure, axes = create_figure(
        height=5.1,
        rows=2,
        columns=2,
    )

    metrics = [
        (
            "train/box_loss",
            "Training box loss",
            "(a) Training box loss",
        ),
        (
            "val/box_loss",
            "Validation box loss",
            "(b) Validation box loss",
        ),
        (
            "train/cls_loss",
            "Training classification loss",
            "(c) Training class loss",
        ),
        (
            "val/cls_loss",
            "Validation classification loss",
            "(d) Validation class loss",
        ),
    ]

    for axis, metric_information in zip(
        axes.flat,
        metrics,
    ):

        metric, ylabel, panel_label = metric_information

        for model_size in MODEL_SIZES:

            model_epochs = epoch_table[
                epoch_table["model"]
                == f"custom_{model_size}"
            ].sort_values("epoch")

            axis.plot(
                model_epochs["epoch"],
                model_epochs[metric],
                color=MODEL_COLORS[model_size],
                label=model_size.title(),
            )

        axis.axvline(
            30.5,
            color="#777777",
            linestyle=":",
            linewidth=1.0,
        )

        axis.set_xlabel("Training epoch")

        axis.set_ylabel(ylabel)

        axis.set_xlim(1, 40)

        axis.set_xticks(
            [1, 10, 20, 30, 40]
        )

        add_panel_label(
            axis,
            panel_label,
        )

        format_axis(axis)

    axes[0, 0].legend()

    save_figure(
        figure,
        "02_training_validation_losses",
        "Training and validation losses",
        (
            "Training and validation bounding-box "
            "and classification losses across the "
            "40-epoch training budget."
        ),
        ["training_epoch_results.csv"],
        (
            "Changes near epoch 31 coincide with the "
            "mosaic schedule transition. This does not "
            "establish a causal relationship."
        ),
    )


# ================================================================
# 8. FIGURE 03 - DETECTION ACCURACY
# ================================================================

def figure_detection_accuracy(master_table):
    """Compare pretrained and custom detection AP."""

    figure, axes = create_figure(
        height=3.0,
        columns=2,
    )

    plot_paired_models(
        axes[0, 0],
        master_table,
        "crowdhuman_ap50",
        "AP50 (%)",
        scale=100,
    )

    plot_paired_models(
        axes[0, 1],
        master_table,
        "crowdhuman_ap50_95",
        "AP50-95 (%)",
        scale=100,
        show_legend=False,
    )

    add_panel_label(
        axes[0, 0],
        "(a) AP50",
    )

    add_panel_label(
        axes[0, 1],
        "(b) AP50-95",
    )

    for axis in axes.flat:

        axis.set_ylim(0, 110)

    save_figure(
        figure,
        "03_detection_accuracy",
        "Pretrained and custom detection accuracy",
        (
            "Detection AP50 and AP50-95 for six "
            "YOLO26 models evaluated on 1,000 "
            "prepared CrowdHuman validation images."
        ),
        ["master_model_comparison.csv"],
        (
            "AP is calculated by the project's custom "
            "evaluation implementation. The validation "
            "subset was also used for checkpoint selection."
        ),
    )


# ================================================================
# 9. FIGURE 04 - CROWDHUMAN COUNTING ERROR
# ================================================================

def figure_counting_error(master_table):
    """Compare counting MAE and RMSE on CrowdHuman."""

    figure, axes = create_figure(
        height=3.0,
        columns=2,
    )

    plot_paired_models(
        axes[0, 0],
        master_table,
        "crowdhuman_counting_mae",
        "MAE (people/image)",
        decimal_places=2,
    )

    plot_paired_models(
        axes[0, 1],
        master_table,
        "crowdhuman_counting_rmse",
        "RMSE (people/image)",
        decimal_places=2,
        show_legend=False,
    )

    add_panel_label(
        axes[0, 0],
        "(a) Mean absolute error",
    )

    add_panel_label(
        axes[0, 1],
        "(b) Root mean square error",
    )

    save_figure(
        figure,
        "04_crowdhuman_counting_error",
        "CrowdHuman counting errors",
        (
            "Occupancy counting MAE and RMSE for "
            "pretrained and custom models at a "
            "confidence threshold of 0.25."
        ),
        ["master_model_comparison.csv"],
        "Lower values indicate smaller counting errors.",
    )


# ================================================================
# 10. FIGURE 05 - CROWD-SIZE PERFORMANCE
# ================================================================

def figure_crowd_size(crowd_table):
    """Compare counting error across ground-truth crowd sizes."""

    figure, axes = create_figure(
        height=3.3,
        columns=2,
    )

    # Normalize only the known category labels.

    crowd_table = crowd_table.copy()

    crowd_table["crowd_category"] = (
        crowd_table["crowd_category"]
        .astype(str)
        .str.strip()
    )

    category_order = [
        "1-10",
        "11-25",
        "26-50",
        "51-100",
        "101+",
    ]

    require(
        set(crowd_table["crowd_category"])
        == set(category_order),
        (
            "Unexpected crowd category labels: "
            f"{crowd_table['crowd_category'].unique()}"
        ),
    )

    reference_rows = crowd_table[
        crowd_table["model"] == "pretrained_nano"
    ].set_index("crowd_category")

    image_counts = reference_rows.loc[
        category_order,
        "images",
    ].to_numpy()

    require(
        int(image_counts.sum()) == 1000,
        "Crowd-size image count mismatch",
    )

    category_labels = []

    for category, image_count in zip(
        category_order,
        image_counts,
    ):

        category_labels.append(
            f"{category}\n(n={int(image_count)})"
        )

    positions = np.arange(len(category_order))

    training_types = [
        "pretrained",
        "custom",
    ]

    for axis, training_type in zip(
        axes.flat,
        training_types,
    ):

        for model_size in MODEL_SIZES:

            model_name = (
                f"{training_type}_{model_size}"
            )

            model_rows = crowd_table[
                crowd_table["model"] == model_name
            ].set_index("crowd_category")

            require(
                model_rows.index.is_unique,
                f"Duplicate crowd categories: {model_name}",
            )

            model_rows = model_rows.loc[
                category_order
            ]

            require(
                np.array_equal(
                    model_rows["images"].to_numpy(),
                    image_counts,
                ),
                f"Crowd bin size mismatch: {model_name}",
            )

            axis.plot(
                positions,
                model_rows["mae"],
                color=MODEL_COLORS[model_size],
                marker="o",
                label=model_size.title(),
            )

        axis.set_xticks(
            positions,
            category_labels,
        )

        axis.set_xlabel(
            "Ground-truth people per image"
        )

        axis.set_ylabel(
            "Counting MAE (people/image)"
        )

        axis.set_ylim(bottom=0)

        axis.legend(loc="upper left")

        format_axis(axis)

    add_panel_label(
        axes[0, 0],
        "(a) Pretrained models",
    )

    add_panel_label(
        axes[0, 1],
        "(b) Custom models",
    )

    # Use a common scale for direct comparison.

    common_maximum = max(
        axis.get_ylim()[1]
        for axis in axes.flat
    )

    for axis in axes.flat:

        axis.set_ylim(
            0,
            common_maximum,
        )

    save_figure(
        figure,
        "05_counting_by_crowd_size",
        "Counting performance by crowd size",
        (
            "Counting MAE across five ground-truth "
            "occupancy categories. Sample counts "
            "are shown beneath each category."
        ),
        ["crowd_size_comparison.csv"],
        (
            "Crowd size is not physical density. "
            "The largest category contains only "
            "18 images. Both panels use the same "
            "vertical scale."
        ),
    )


# ================================================================
# 11. FIGURE 06 - MOT20 TRACKING METRICS
# ================================================================

def figure_tracking_metrics(master_table):
    """Compare HOTA, MOTA and IDF1 across all models."""

    figure, axes = create_figure(
        height=3.0,
        columns=3,
    )

    metrics = [
        (
            "mot20_hota_percent",
            "HOTA (%)",
            "(a) HOTA",
        ),
        (
            "mot20_mota_percent",
            "MOTA (%)",
            "(b) MOTA",
        ),
        (
            "mot20_idf1_percent",
            "IDF1 (%)",
            "(c) IDF1",
        ),
    ]

    for index, metric_information in enumerate(
        metrics
    ):

        metric, ylabel, panel_label = metric_information

        axis = axes[0, index]

        plot_paired_models(
            axis,
            master_table,
            metric,
            ylabel,
            decimal_places=1,
            show_legend=(index == 0),
        )

        add_panel_label(
            axis,
            panel_label,
        )

        axis.set_ylim(0, 110)

    save_figure(
        figure,
        "06_mot20_tracking_metrics",
        "MOT20 tracking accuracy",
        (
            "Combined HOTA, MOTA and IDF1 across "
            "four annotated MOT20 sequences for "
            "pretrained and custom YOLO26 models "
            "using ByteTrack."
        ),
        ["master_model_comparison.csv"],
        (
            "These are local TrackEval results on "
            "annotated MOT20 training sequences, "
            "not official test leaderboard scores."
        ),
    )


# ================================================================
# 12. FIGURE 07 - DETECTION VS TRACKING COUNTING
# ================================================================

def figure_tracking_counting(master_table):
    """Compare detection and tracking occupancy MAE."""

    figure, axes = create_figure(
        height=3.1,
        columns=2,
    )

    indexed_table = master_table.set_index("model")

    positions = np.arange(len(MODEL_SIZES))

    bar_width = 0.34

    for axis, training_type in zip(
        axes.flat,
        ["pretrained", "custom"],
    ):

        model_names = [
            f"{training_type}_{model_size}"
            for model_size in MODEL_SIZES
        ]

        selected_models = indexed_table.loc[
            model_names
        ]

        detection_bars = axis.bar(
            positions - bar_width / 2,
            selected_models["mot20_detection_mae"],
            width=bar_width,
            color="#A8A8A8",
            label="Detection",
        )

        tracking_bars = axis.bar(
            positions + bar_width / 2,
            selected_models["mot20_tracking_mae"],
            width=bar_width,
            color=CUSTOM_COLOR,
            label="Tracking",
        )

        add_bar_labels(
            axis,
            detection_bars,
            decimal_places=1,
        )

        add_bar_labels(
            axis,
            tracking_bars,
            decimal_places=1,
        )

        axis.set_xticks(
            positions,
            ["Nano", "Small", "Medium"],
        )

        axis.set_ylabel(
            "MAE (people/frame)"
        )

        axis.set_ylim(bottom=0)

        add_y_headroom(
            axis,
            fraction=0.35,
        )

        axis.legend(loc="upper left")

        format_axis(axis)

    add_panel_label(
        axes[0, 0],
        "(a) Pretrained models",
    )

    add_panel_label(
        axes[0, 1],
        "(b) Custom models",
    )

    save_figure(
        figure,
        "07_detection_vs_tracking_counting",
        "Detection and tracking occupancy errors",
        (
            "Combined MOT20 occupancy MAE using "
            "frame-level detections and ByteTrack "
            "tracking outputs."
        ),
        ["master_model_comparison.csv"],
        (
            "Panels use different vertical scales "
            "to expose within-group differences. "
            "Combined errors are calculated across "
            "all 8,931 frames."
        ),
    )


# ================================================================
# 13. FIGURE 08 - TRAINING COSTS
# ================================================================

def figure_training_costs(master_table):
    """Compare training duration and estimated GPU energy."""

    custom_table = get_custom_models(master_table)

    figure, axes = create_figure(
        height=3.0,
        columns=2,
    )

    plot_custom_models(
        axes[0, 0],
        custom_table,
        "training_elapsed_minutes",
        "Training duration (min)",
        decimal_places=2,
    )

    plot_custom_models(
        axes[0, 1],
        custom_table,
        "training_gpu_energy_wh",
        "Estimated GPU energy (Wh)",
        decimal_places=2,
    )

    add_panel_label(
        axes[0, 0],
        "(a) Training duration",
    )

    add_panel_label(
        axes[0, 1],
        "(b) Training GPU energy",
    )

    save_figure(
        figure,
        "08_training_costs",
        "Custom model training costs",
        (
            "Training subprocess duration and "
            "estimated GPU energy for the three "
            "40-epoch custom training runs."
        ),
        ["master_model_comparison.csv"],
        (
            "Energy estimates are based on sampled "
            "GPU power and exclude CPU and other "
            "system energy consumption."
        ),
    )


# ================================================================
# 14. FIGURE 09 - MODEL COMPLEXITY
# ================================================================

def figure_model_complexity(master_table):
    """Compare parameter counts and checkpoint sizes."""

    figure, axes = create_figure(
        height=3.0,
        columns=2,
    )

    plot_paired_models(
        axes[0, 0],
        master_table,
        "model_parameter_count",
        "Parameters (millions)",
        scale=1 / 1_000_000,
        decimal_places=2,
    )

    plot_paired_models(
        axes[0, 1],
        master_table,
        "model_size_mib",
        "Checkpoint size (MiB)",
        decimal_places=2,
        show_legend=False,
    )

    add_panel_label(
        axes[0, 0],
        "(a) Parameter count",
    )

    add_panel_label(
        axes[0, 1],
        "(b) Checkpoint storage",
    )

    save_figure(
        figure,
        "09_model_complexity",
        "Model parameter counts and checkpoint sizes",
        (
            "Parameter counts and saved checkpoint "
            "sizes for pretrained and custom "
            "YOLO26 models."
        ),
        ["master_model_comparison.csv"],
        (
            "Checkpoint storage is not equivalent "
            "to inference memory usage."
        ),
    )


# ================================================================
# 15. FIGURE 10 - GPU FP32 PERFORMANCE
# ================================================================

def figure_gpu_performance(master_table):
    """Compare GPU throughput and latency."""

    figure, axes = create_figure(
        height=3.1,
        columns=2,
    )

    plot_paired_models(
        axes[0, 0],
        master_table,
        "gpu_fp32_fps",
        "Throughput (frames/s)",
        decimal_places=1,
    )

    indexed_table = master_table.set_index("model")

    bar_width = 0.34

    # Add standard deviation across three repetitions.

    for index, model_size in enumerate(MODEL_SIZES):

        for training_type, offset in [
            ("pretrained", -bar_width / 2),
            ("custom", bar_width / 2),
        ]:

            model_name = (
                f"{training_type}_{model_size}"
            )

            model_row = indexed_table.loc[
                model_name
            ]

            axes[0, 0].errorbar(
                index + offset,
                model_row["gpu_fp32_fps"],
                yerr=model_row["gpu_fp32_fps_std"],
                fmt="none",
                ecolor="#333333",
                elinewidth=0.8,
                capsize=2,
            )

    axes[0, 0].axhline(
        25,
        color="#777777",
        linestyle="--",
        linewidth=0.9,
    )

    axes[0, 0].text(
        0.98,
        25,
        "25 FPS source rate",
        transform=axes[0, 0].get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=7,
    )

    axes[0, 0].set_ylim(0, 155)

    plot_paired_models(
        axes[0, 1],
        master_table,
        "gpu_fp32_p95_latency_ms",
        "Mean P95 latency (ms)",
        decimal_places=2,
        show_legend=False,
    )

    add_panel_label(
        axes[0, 0],
        "(a) Detection throughput",
    )

    add_panel_label(
        axes[0, 1],
        "(b) Detection latency",
    )

    save_figure(
        figure,
        "10_gpu_fp32_performance",
        "GPU FP32 detection performance",
        (
            "Mean detection-only throughput and "
            "mean per-run P95 latency across three "
            "300-frame benchmark repetitions. "
            "Throughput error bars indicate one "
            "sample standard deviation."
        ),
        ["master_model_comparison.csv"],
        (
            "Timing excludes image decoding, "
            "tracking, display and encoding. "
            "The 25 FPS line is the source frame "
            "rate, not a measured live pipeline rate."
        ),
    )


# ================================================================
# 16. FIGURE 11 - CPU, GPU AND PRECISION
# ================================================================

def figure_cpu_gpu_precision(hardware_table):
    """Compare Nano inference device and precision settings."""

    figure, axes = create_figure(
        height=3.2,
        columns=2,
    )

    indexed_table = hardware_table.set_index(
        "configuration"
    )

    configurations = [
        ("cpu_fp32", "CPU\nFP32"),
        ("gpu_fp32", "GPU\nFP32"),
        ("gpu_fp16", "GPU\nFP16"),
    ]

    positions = np.arange(len(configurations))

    bar_width = 0.34

    for axis, metric, ylabel in [
        (
            axes[0, 0],
            "processing_fps_mean",
            "Throughput (frames/s)",
        ),
        (
            axes[0, 1],
            "p95_latency_ms_mean",
            "Mean P95 latency (ms)",
        ),
    ]:

        for training_type, offset in [
            ("pretrained", -bar_width / 2),
            ("custom", bar_width / 2),
        ]:

            values = []

            deviations = []

            for configuration, _ in configurations:

                configuration_name = (
                    f"{training_type}_nano_"
                    f"{configuration}"
                )

                row = indexed_table.loc[
                    configuration_name
                ]

                values.append(
                    row[metric]
                )

                deviation_column = metric.replace(
                    "_mean",
                    "_std",
                )

                deviations.append(
                    row[deviation_column]
                )

            if training_type == "pretrained":

                color = PRETRAINED_COLOR

            else:

                color = CUSTOM_COLOR

            bars = axis.bar(
                positions + offset,
                values,
                width=bar_width,
                color=color,
                yerr=deviations,
                capsize=2,
                error_kw={
                    "elinewidth": 0.8,
                },
                label=training_type.title(),
            )

            # Position labels above the error bars.

            for bar, value, deviation in zip(
                bars,
                values,
                deviations,
            ):

                axis.annotate(
                    f"{value:.1f}",
                    xy=(
                        bar.get_x() + bar.get_width() / 2,
                        value + deviation,
                    ),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                )

        axis.set_xticks(
            positions,
            [
                label
                for _, label in configurations
            ],
        )

        axis.set_ylabel(ylabel)

        axis.set_ylim(bottom=0)

        add_y_headroom(
            axis,
            fraction=0.28,
        )

        format_axis(axis)

    axes[0, 0].legend(loc="upper left")

    add_panel_label(
        axes[0, 0],
        "(a) Throughput",
    )

    add_panel_label(
        axes[0, 1],
        "(b) P95 latency",
    )

    save_figure(
        figure,
        "11_cpu_gpu_precision_comparison",
        "Nano CPU, GPU and precision comparison",
        (
            "Pretrained and custom Nano inference "
            "performance using CPU FP32, GPU FP32 "
            "and GPU FP16. Error bars represent "
            "one sample standard deviation across "
            "three repetitions."
        ),
        ["hardware_comparison.csv"],
        (
            "CPU results apply to the tested Ryzen 9 "
            "workstation. Thread configuration changed "
            "during the experiment, limiting causal "
            "interpretation of precision differences."
        ),
    )


# ================================================================
# 17. FIGURE 12 - GPU RESOURCE REQUIREMENTS
# ================================================================

def figure_gpu_resources(master_table):
    """Compare memory, sampled power and estimated energy."""

    figure, axes = create_figure(
        height=5.2,
        rows=2,
        columns=2,
    )

    metrics = [
        (
            "gpu_fp32_maximum_allocated_vram_mib",
            "Peak allocated VRAM (MiB)",
            "(a) PyTorch allocated memory",
            1,
        ),
        (
            "gpu_fp32_maximum_total_vram_mib",
            "Peak total GPU memory (MiB)",
            "(b) NVIDIA-SMI memory",
            0,
        ),
        (
            "gpu_fp32_mean_power_w",
            "Mean sampled GPU power (W)",
            "(c) Sampled GPU power",
            1,
        ),
        (
            "gpu_fp32_energy_joules_per_frame",
            "Estimated GPU energy (J/frame)",
            "(d) Estimated energy per frame",
            3,
        ),
    ]

    for index, metric_information in enumerate(
        metrics
    ):

        (
            metric,
            ylabel,
            panel_label,
            decimal_places,
        ) = metric_information

        axis = axes.flat[index]

        plot_paired_models(
            axis,
            master_table,
            metric,
            ylabel,
            decimal_places=decimal_places,
            show_legend=(index == 0),
        )

        add_panel_label(
            axis,
            panel_label,
        )

    save_figure(
        figure,
        "12_gpu_resource_requirements",
        "GPU inference resource requirements",
        (
            "Peak allocated and total GPU memory, "
            "mean sampled GPU power and estimated "
            "GPU energy per frame during the "
            "FP32 detection benchmark."
        ),
        ["master_model_comparison.csv"],
        (
            "Memory peaks are maxima across repetitions. "
            "Total GPU memory includes background and "
            "non-PyTorch allocations. Energy estimates "
            "use sparse sampled power measurements."
        ),
    )


# ================================================================
# 18. FIGURE 13 - ACCURACY AND SPEED TRADE-OFFS
# ================================================================

def figure_accuracy_speed_tradeoffs(master_table):
    """Visualize accuracy and computational trade-offs."""

    figure, axes = create_figure(
        height=3.3,
        columns=2,
    )

    metrics = [
        (
            "crowdhuman_ap50_95",
            "CrowdHuman AP50-95 (%)",
            100,
            "(a) Detection accuracy",
        ),
        (
            "gpu_fp32_counting_mae",
            "Benchmark MAE (people/frame)",
            1,
            "(b) Counting accuracy",
        ),
    ]

    for axis, metric_information in zip(
        axes.flat,
        metrics,
    ):

        (
            metric,
            ylabel,
            scale,
            panel_label,
        ) = metric_information

        for _, model_row in master_table.iterrows():

            model_size = model_row["model_size"]

            training_type = model_row["training_type"]

            color = MODEL_COLORS[model_size]

            if training_type == "custom":

                facecolor = color

                marker = "o"

                short_type = "C"

            else:

                facecolor = "white"

                marker = "s"

                short_type = "P"

            x_value = model_row["gpu_fp32_fps"]

            y_value = model_row[metric] * scale

            axis.scatter(
                x_value,
                y_value,
                s=52,
                marker=marker,
                facecolor=facecolor,
                edgecolor=color,
                linewidth=1.3,
                zorder=3,
            )

            short_name = (
                f"{short_type}-"
                f"{model_size[0].upper()}"
            )

            # Separate labels for the nearby Nano and Small
            # benchmark points.

            if model_size == "nano":

                horizontal_offset = 5

            elif model_size == "small":

                horizontal_offset = -5

            else:

                horizontal_offset = 5

            if horizontal_offset < 0:

                horizontal_alignment = "right"

            else:

                horizontal_alignment = "left"

            axis.annotate(
                short_name,
                xy=(x_value, y_value),
                xytext=(horizontal_offset, 5),
                textcoords="offset points",
                ha=horizontal_alignment,
                fontsize=7,
            )

        axis.set_xlabel(
            "GPU FP32 throughput (frames/s)"
        )

        axis.set_ylabel(ylabel)

        axis.margins(
            x=0.18,
            y=0.18,
        )

        add_panel_label(
            axis,
            panel_label,
        )

        format_axis(
            axis,
            grid_axis="both",
        )

    save_figure(
        figure,
        "13_accuracy_speed_tradeoffs",
        "Accuracy and speed trade-offs",
        (
            "Model accuracy versus GPU FP32 detection "
            "throughput. Panel (a) combines CrowdHuman "
            "AP with MOT20-03 benchmark throughput. "
            "Panel (b) uses counting MAE and throughput "
            "from the same benchmark workload. "
            "P denotes pretrained and C denotes custom."
        ),
        ["master_model_comparison.csv"],
        (
            "Panel (a) is a cross-workload comparison. "
            "Panel (b) is a same-workload comparison. "
            "Neither represents complete live tracking "
            "pipeline performance."
        ),
    )


# ================================================================
# 19. FIGURE 14 - CUSTOM TRAINING IMPROVEMENTS
# ================================================================

def figure_custom_improvements(improvements_table):
    """Summarize relative accuracy improvements."""

    figure, axes = create_figure(
        height=3.6,
    )

    axis = axes[0, 0]

    metrics = [
        (
            "crowdhuman_ap50_95",
            "CrowdHuman AP50-95",
        ),
        (
            "crowdhuman_counting_mae",
            "CrowdHuman MAE",
        ),
        (
            "mot20_hota_percent",
            "MOT20 HOTA",
        ),
        (
            "mot20_tracking_mae",
            "MOT20 tracking MAE",
        ),
    ]

    positions = np.arange(len(metrics))

    bar_height = 0.23

    for index, model_size in enumerate(MODEL_SIZES):

        values = []

        for metric, _ in metrics:

            selected_row = improvements_table[
                (
                    improvements_table["model_size"]
                    == model_size
                )
                & (
                    improvements_table["metric"]
                    == metric
                )
            ]

            require(
                len(selected_row) == 1,
                f"Missing improvement: {model_size}, {metric}",
            )

            values.append(
                selected_row.iloc[0][
                    "improvement_percent"
                ]
            )

        offset = (
            index - 1
        ) * bar_height

        bars = axis.barh(
            positions + offset,
            values,
            height=bar_height,
            color=MODEL_COLORS[model_size],
            label=model_size.title(),
        )

        axis.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3,
            fontsize=7,
        )

    axis.set_yticks(
        positions,
        [
            label
            for _, label in metrics
        ],
    )

    axis.invert_yaxis()

    axis.set_xlabel(
        "Relative improvement over pretrained (%)"
    )

    axis.set_xlim(
        left=0,
        right=axis.get_xlim()[1] * 1.18,
    )

    axis.legend(
        loc="lower right",
    )

    format_axis(
        axis,
        grid_axis="x",
    )

    save_figure(
        figure,
        "14_custom_training_improvements",
        "Relative improvements from custom training",
        (
            "Relative improvements from custom "
            "training compared with matched "
            "pretrained model sizes. Positive "
            "values indicate increased accuracy "
            "or reduced counting error."
        ),
        ["custom_training_improvements.csv"],
        (
            "Relative percentages are not percentage "
            "point changes. Large relative HOTA gains "
            "partly reflect low pretrained baselines."
        ),
    )


# ================================================================
# 20. FIGURE 15 - FP16 COUNT AGREEMENT
# ================================================================

def figure_precision_agreement(agreement_table):
    """Summarize FP32 and FP16 count agreement."""

    figure, axes = create_figure(
        height=3.0,
        columns=2,
    )

    summary = agreement_table.groupby(
        "model",
        as_index=False,
    ).agg(
        agreement_percent=(
            "count_agreement_percent",
            "mean",
        ),
        mean_absolute_difference=(
            "mean_absolute_count_difference",
            "mean",
        ),
        maximum_difference=(
            "maximum_absolute_count_difference",
            "max",
        ),
    )

    summary = summary.set_index(
        "model"
    ).loc[
        [
            "pretrained_nano",
            "custom_nano",
        ]
    ]

    labels = [
        "Pretrained",
        "Custom",
    ]

    colors = [
        PRETRAINED_COLOR,
        CUSTOM_COLOR,
    ]

    agreement_bars = axes[0, 0].bar(
        labels,
        summary["agreement_percent"],
        color=colors,
        width=0.55,
    )

    add_bar_labels(
        axes[0, 0],
        agreement_bars,
        decimal_places=2,
    )

    axes[0, 0].set_ylabel(
        "Identical count frames (%)"
    )

    axes[0, 0].set_ylim(0, 110)

    difference_bars = axes[0, 1].bar(
        labels,
        summary["mean_absolute_difference"],
        color=colors,
        width=0.55,
    )

    add_bar_labels(
        axes[0, 1],
        difference_bars,
        decimal_places=3,
    )

    axes[0, 1].set_ylabel(
        "Mean absolute count difference"
    )

    axes[0, 1].set_ylim(bottom=0)

    add_y_headroom(
        axes[0, 1],
        fraction=0.2,
    )

    add_panel_label(
        axes[0, 0],
        "(a) Exact count agreement",
    )

    add_panel_label(
        axes[0, 1],
        "(b) Count difference",
    )

    for axis in axes.flat:

        format_axis(axis)

    save_figure(
        figure,
        "15_fp16_count_agreement",
        "FP32 and FP16 counting agreement",
        (
            "Frame-level count agreement and mean "
            "absolute count difference between GPU "
            "FP32 and GPU FP16 Nano inference, "
            "averaged across three paired repetitions."
        ),
        ["precision_agreement.csv"],
        (
            "Count agreement does not establish "
            "identical bounding boxes, confidence "
            "scores or detection identities. The same "
            "300 frames were reused in each repetition."
        ),
    )


# ================================================================
# 21. FIGURE INDEX AND CAPTIONS
# ================================================================

def write_figure_index():
    """Create a report-oriented figure index."""

    lines = [
        "# Final Research Figure Index",
        "",
        "All figures are available as 300 DPI PNG "
        "and vector PDF files.",
        "",
        "The suggested captions are supporting notes "
        "and should be adapted by the report authors.",
        "",
    ]

    for figure_record in FIGURE_RECORDS:

        lines.extend([
            f"## {figure_record['figure']}",
            "",
            f"**Title:** {figure_record['title']}",
            "",
            f"**Suggested caption:** "
            f"{figure_record['caption']}",
            "",
            f"**Interpretation note:** "
            f"{figure_record['interpretation_note']}",
            "",
            "**Source tables:**",
            "",
        ])

        for source_table in figure_record[
            "source_tables"
        ]:

            lines.append(
                f"- {source_table}"
            )

        lines.extend([
            "",
            f"- PNG: `{figure_record['png_path']}`",
            f"- PDF: `{figure_record['pdf_path']}`",
            "",
        ])

    lines.extend([
        "## Suggested report selection",
        "",
        "For a short IEEE conference report, prioritize:",
        "",
        "- Figure 01: Training validation mAP",
        "- Figure 03: Detection accuracy",
        "- Figure 05: Counting by crowd size",
        "- Figure 06: MOT20 tracking metrics",
        "- Figure 11: CPU/GPU precision comparison",
        "- Figure 13: Accuracy and speed trade-offs",
        "",
        "Use the remaining figures as supporting "
        "evidence or supplementary material.",
        "",
        "Do not include every figure merely because "
        "it was generated.",
    ])

    index_path = (
        DOCUMENTATION_DIRECTORY
        / "figure_index.md"
    )

    index_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    save_json(
        VERIFICATION_DIRECTORY
        / "figure_manifest.json",
        FIGURE_RECORDS,
    )

    print("SAVED: figure_index.md")
    print("SAVED: figure_manifest.json")


# ================================================================
# 22. SOURCE AND INPUT VERIFICATION
# ================================================================

def verify_inputs():
    """Verify the completed consolidation and input tables."""

    summary_path = (
        VERIFICATION_DIRECTORY
        / "consolidation_summary.json"
    )

    require(
        summary_path.is_file(),
        "Consolidation summary not found",
    )

    with summary_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        summary = json.load(file)

    require(
        summary.get("successful") is True,
        "Script 29 did not complete successfully",
    )

    require(
        summary["checks_passed"]
        == summary["checks_total"],
        "Consolidation verification was incomplete",
    )

    expected_counts = {
        "master_model_comparison.csv": 6,
        "training_epoch_results.csv": 120,
        "crowd_size_comparison.csv": 30,
        "hardware_comparison.csv": 10,
        "precision_agreement.csv": 6,
        "custom_training_improvements.csv": 45,
    }

    source_hashes = {}

    tables = {}

    for file_name, expected_count in (
        expected_counts.items()
    ):

        table = read_table(file_name)

        require(
            len(table) == expected_count,
            f"Unexpected row count: {file_name}",
        )

        tables[file_name] = table

        source_hashes[file_name] = calculate_sha256(
            TABLES_DIRECTORY / file_name
        )

        print(
            f"VERIFIED: {file_name} "
            f"({len(table)} rows)"
        )

    master_table = tables[
        "master_model_comparison.csv"
    ]

    require(
        master_table["model"].is_unique,
        "Duplicate master model identifiers",
    )

    require(
        set(master_table["model"])
        == set(MODEL_NAMES),
        "Unexpected master model identifiers",
    )

    epoch_table = tables[
        "training_epoch_results.csv"
    ]

    for model_name in CUSTOM_MODELS:

        model_epochs = epoch_table[
            epoch_table["model"] == model_name
        ].sort_values("epoch")

        require(
            np.array_equal(
                model_epochs["epoch"].to_numpy(),
                np.arange(1, 41),
            ),
            f"Invalid training epochs: {model_name}",
        )

    print("VERIFIED: model identities and training epochs")

    return tables, source_hashes


# ================================================================
# 23. MAIN FIGURE GENERATION PROCESS
# ================================================================

def main():

    print("=" * 70)
    print("FINAL RESEARCH FIGURE GENERATION")
    print("=" * 70)

    start_time = datetime.now()

    FIGURE_RECORDS.clear()

    configure_plot_style()

    checks = {}

    tables, source_hashes = verify_inputs()

    checks["consolidation_verified"] = True

    checks["input_tables_verified"] = True

    master_table = tables[
        "master_model_comparison.csv"
    ]

    epoch_table = tables[
        "training_epoch_results.csv"
    ]

    crowd_table = tables[
        "crowd_size_comparison.csv"
    ]

    hardware_table = tables[
        "hardware_comparison.csv"
    ]

    agreement_table = tables[
        "precision_agreement.csv"
    ]

    improvements_table = tables[
        "custom_training_improvements.csv"
    ]

    PNG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    PDF_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # Generate the final figures.
    # ------------------------------------------------------------

    figure_training_map(epoch_table)

    figure_training_losses(epoch_table)

    figure_detection_accuracy(master_table)

    figure_counting_error(master_table)

    figure_crowd_size(crowd_table)

    figure_tracking_metrics(master_table)

    figure_tracking_counting(master_table)

    figure_training_costs(master_table)

    figure_model_complexity(master_table)

    figure_gpu_performance(master_table)

    figure_cpu_gpu_precision(hardware_table)

    figure_gpu_resources(master_table)

    figure_accuracy_speed_tradeoffs(master_table)

    figure_custom_improvements(improvements_table)

    figure_precision_agreement(agreement_table)

    # ------------------------------------------------------------
    # Verify the complete figure set.
    # ------------------------------------------------------------

    require(
        len(FIGURE_RECORDS) == 15,
        "Expected 15 generated figures",
    )

    checks["all_figures_generated"] = True

    figure_names = {
        record["figure"]
        for record in FIGURE_RECORDS
    }

    require(
        len(figure_names) == 15,
        "Duplicate figure names",
    )

    checks["unique_figure_names"] = True

    png_files = list(
        PNG_DIRECTORY.glob("*.png")
    )

    pdf_files = list(
        PDF_DIRECTORY.glob("*.pdf")
    )

    require(
        len(png_files) == 15,
        "Unexpected PNG figure count",
    )

    require(
        len(pdf_files) == 15,
        "Unexpected PDF figure count",
    )

    checks["png_exports_verified"] = True

    checks["pdf_exports_verified"] = True

    # ------------------------------------------------------------
    # Verify that no input tables were modified.
    # ------------------------------------------------------------

    for file_name, expected_hash in source_hashes.items():

        current_hash = calculate_sha256(
            TABLES_DIRECTORY / file_name
        )

        require(
            current_hash == expected_hash,
            f"Input table changed: {file_name}",
        )

    checks["source_tables_unchanged"] = True

    # ------------------------------------------------------------
    # Generate the figure documentation.
    # ------------------------------------------------------------

    write_figure_index()

    checks["figure_documentation_created"] = True

    elapsed_seconds = (
        datetime.now() - start_time
    ).total_seconds()

    final_summary = {
        "created_at": start_time.isoformat(),
        "analysis_directory": str(
            ANALYSIS_DIRECTORY
        ),
        "png_directory": str(
            PNG_DIRECTORY
        ),
        "pdf_directory": str(
            PDF_DIRECTORY
        ),
        "matplotlib_version": matplotlib.__version__,
        "png_dpi": FIGURE_DPI,
        "figures_generated": len(FIGURE_RECORDS),
        "png_files": len(png_files),
        "pdf_files": len(pdf_files),
        "total_figure_files": (
            len(png_files) + len(pdf_files)
        ),
        "source_tables": source_hashes,
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "elapsed_seconds": elapsed_seconds,
        "successful": all(checks.values()),
    }

    save_json(
        VERIFICATION_DIRECTORY
        / "figure_generation_summary.json",
        final_summary,
    )

    print("\n" + "=" * 70)
    print("FINAL FIGURE VERIFICATION")
    print("=" * 70)

    print(
        json.dumps(
            final_summary,
            indent=4,
        )
    )

    print("\nFIGURE GENERATION COMPLETE.")

    print(
        f"\nFigures directory: {FIGURES_DIRECTORY}"
    )


# ================================================================
# 24. SCRIPT ENTRY POINT
# ================================================================

if __name__ == "__main__":
    main()