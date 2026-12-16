# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 2026

@author: Kyle D Dattoo

Script 12 - Spatial Crowd Occupancy Analysis

Analyse regional crowd occupancy using previously
exported tracking observations.

No YOLO inference or video decoding is required.
"""

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from time import perf_counter

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

VIDEO_NAME = "people"

TRACKING_RUN_ID = "20261208T185031_600185Z_77e657b0"

GRID_COLUMNS = 6
GRID_ROWS = 8

SHOW_FIGURES = True
FIGURE_DPI = 150

INPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "tracking"
    / VIDEO_NAME
    / TRACKING_RUN_ID
)

RUN_ID = (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    + "_"
    + uuid4().hex[:8]
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "crowd_density"
    / VIDEO_NAME
    / RUN_ID
)

FIGURES_DIR = OUTPUT_DIR / "figures"

start_time = perf_counter()


# ============================================================
# 2. LOAD SOURCE CONFIGURATION
# ============================================================

with open(
    INPUT_DIR / "run_configuration.json",
    encoding="utf-8"
) as file:
    source_config = json.load(file)

SOURCE_WIDTH = int(source_config["source_width"])
SOURCE_HEIGHT = int(source_config["source_height"])
SOURCE_FPS = float(source_config["source_fps"])

POSITION_METHOD = source_config["position_method"]

BOUNDARY_TOLERANCE = float(
    source_config.get("boundary_tolerance_px", 0)
)

if (
    SOURCE_WIDTH <= 0
    or SOURCE_HEIGHT <= 0
    or not np.isfinite(SOURCE_FPS)
    or SOURCE_FPS <= 0
    or GRID_COLUMNS <= 0
    or GRID_ROWS <= 0
):
    raise ValueError("Invalid source or grid configuration.")

if source_config["run_id"] != TRACKING_RUN_ID:
    raise ValueError("Tracking run ID mismatch.")

if Path(source_config["video"]).stem != VIDEO_NAME:
    raise ValueError("Source video name mismatch.")

if POSITION_METHOD != "bottom_center":
    raise ValueError("Unexpected tracking position method.")

REGION_COUNT = GRID_COLUMNS * GRID_ROWS

REGION_WIDTH = SOURCE_WIDTH / GRID_COLUMNS
REGION_HEIGHT = SOURCE_HEIGHT / GRID_ROWS

REGION_AREA = REGION_WIDTH * REGION_HEIGHT


# ============================================================
# 3. LOAD TRACKING DATA
# ============================================================

observations = pd.read_csv(
    INPUT_DIR / "track_observations.csv"
)

occupancy = pd.read_csv(
    INPUT_DIR / "frame_occupancy.csv"
)

required_observation_columns = [
    "frame_index",
    "timestamp_s",
    "track_id",
    "position_x",
    "position_y",
    "confidence",
    "boundary_clipped",
]

required_occupancy_columns = [
    "frame_index",
    "timestamp_s",
    "active_tracks",
    "cumulative_ids",
]

for name, data, required in [
    (
        "Observations",
        observations,
        required_observation_columns
    ),
    (
        "Occupancy",
        occupancy,
        required_occupancy_columns
    ),
]:
    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing columns {missing}"
        )

    if data.empty:
        raise ValueError(f"{name} dataset is empty.")

    numeric_columns = [
        column for column in required
        if column != "boundary_clipped"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    if not np.isfinite(
        data[numeric_columns].to_numpy()
    ).all():
        raise ValueError(
            f"{name}: invalid numerical values."
        )

if not pd.api.types.is_bool_dtype(
    observations["boundary_clipped"]
):
    raise ValueError("Invalid boundary flag data type.")

if observations["boundary_clipped"].isna().any():
    raise ValueError("Missing boundary flags.")

occupancy = occupancy.sort_values(
    "frame_index"
).reset_index(drop=True)

observations = observations.sort_values(
    ["frame_index", "track_id"]
).reset_index(drop=True)

frame_count = len(occupancy)
observation_count = len(observations)

analysed_duration = frame_count / SOURCE_FPS

frame_indices = occupancy["frame_index"].to_numpy()
global_counts = occupancy["active_tracks"].to_numpy()

x = observations["position_x"].to_numpy()
y = observations["position_y"].to_numpy()


# ============================================================
# 4. INPUT VALIDATION
# ============================================================

observations_per_frame = (
    observations.groupby("frame_index")
    .size()
    .reindex(frame_indices, fill_value=0)
    .to_numpy()
)

checks = {

    "Sequential frame indices": np.array_equal(
        frame_indices,
        np.arange(1, frame_count + 1)
    ),

    "Non-negative integer global occupancy": bool(
        (
            (global_counts >= 0)
            & (global_counts == np.floor(global_counts))
        ).all()
    ),

    "Valid observation frame indices": bool(
        observations["frame_index"]
        .isin(frame_indices)
        .all()
    ),

    "Unique frame-track combinations": not bool(
        observations.duplicated(
            ["frame_index", "track_id"]
        ).any()
    ),

    "Observation count matches global occupancy": (
        observation_count == global_counts.sum()
    ),

    "Per-frame observation count consistency": (
        np.array_equal(
            observations_per_frame,
            global_counts
        )
    ),

    "Horizontal position bounds": bool(
        (
            (x >= 0)
            & (x <= SOURCE_WIDTH)
        ).all()
    ),

    "Vertical position bounds": bool(
        (
            (y >= 0)
            & (y <= SOURCE_HEIGHT)
        ).all()
    ),

    "Global timestamps consistent with FPS": (
        np.allclose(
            occupancy["timestamp_s"].to_numpy(),
            (frame_indices - 1) / SOURCE_FPS,
            atol=0.001,
            rtol=0
        )
    ),

    "Observation timestamps consistent with FPS": (
        np.allclose(
            observations["timestamp_s"].to_numpy(),
            (
                observations["frame_index"].to_numpy()
                - 1
            ) / SOURCE_FPS,
            atol=0.001,
            rtol=0
        )
    ),

    "Distinct ID consistency": (
        observations["track_id"].nunique()
        == occupancy["cumulative_ids"].iloc[-1]
    ),

    "Boundary observation consistency": (
        int(observations["boundary_clipped"].sum())
        == source_config["boundary_observations"]
    ),
}

failed_checks = [
    name for name, passed in checks.items()
    if not passed
]

if failed_checks:
    raise ValueError(
        f"Input validation failed: {failed_checks}"
    )


# ============================================================
# 5. ASSIGN OBSERVATIONS TO GRID REGIONS
# ============================================================

grid_columns = np.floor(
    x / SOURCE_WIDTH * GRID_COLUMNS
).astype(int)

grid_rows = np.floor(
    y / SOURCE_HEIGHT * GRID_ROWS
).astype(int)

# Coordinates exactly on the right or bottom edge
# belong to the final column or row.

grid_columns = np.clip(
    grid_columns,
    0,
    GRID_COLUMNS - 1
)

grid_rows = np.clip(
    grid_rows,
    0,
    GRID_ROWS - 1
)

observations["grid_column"] = grid_columns
observations["grid_row"] = grid_rows

observations["region_id"] = (
    grid_rows * GRID_COLUMNS
    + grid_columns
    + 1
)

region_ids = np.arange(1, REGION_COUNT + 1)


# ============================================================
# 6. REGIONAL FRAME OCCUPANCY
# ============================================================

regional_counts = (
    observations.groupby(
        ["frame_index", "region_id"]
    )
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=frame_indices,
        columns=region_ids,
        fill_value=0
    )
    .astype(int)
)

regional_counts.index.name = "frame_index"

# Every frame contains every region,
# including regions with zero occupancy.

regional_frame_export = regional_counts.copy()

regional_frame_export.columns = [
    f"region_{region_id:03d}"
    for region_id in region_ids
]

regional_frame_export.insert(
    0,
    "timestamp_s",
    occupancy["timestamp_s"].to_numpy()
)

regional_frame_export = (
    regional_frame_export.reset_index()
)


# ============================================================
# 7. REGIONAL STATISTICS
# ============================================================

region_summary = pd.DataFrame({
    "region_id": region_ids
})

region_summary["grid_row"] = (
    (region_ids - 1) // GRID_COLUMNS
)

region_summary["grid_column"] = (
    (region_ids - 1) % GRID_COLUMNS
)

region_summary["x_min"] = (
    region_summary["grid_column"] * REGION_WIDTH
)

region_summary["x_max"] = (
    region_summary["x_min"] + REGION_WIDTH
)

region_summary["y_min"] = (
    region_summary["grid_row"] * REGION_HEIGHT
)

region_summary["y_max"] = (
    region_summary["y_min"] + REGION_HEIGHT
)

region_summary["area_px2"] = REGION_AREA

region_summary["total_observations"] = (
    regional_counts.sum(axis=0).to_numpy()
)

region_summary["person_seconds"] = (
    region_summary["total_observations"] / SOURCE_FPS
)

region_summary["mean_occupancy"] = (
    regional_counts.mean(axis=0).to_numpy()
)

region_summary["peak_occupancy"] = (
    regional_counts.max(axis=0).to_numpy()
)

region_summary["std_occupancy"] = (
    regional_counts.std(axis=0, ddof=0).to_numpy()
)

region_summary["occupied_frames"] = (
    (regional_counts > 0).sum(axis=0).to_numpy()
)

region_summary["occupied_duration_s"] = (
    region_summary["occupied_frames"] / SOURCE_FPS
)

region_summary["occupied_percentage"] = (
    100
    * region_summary["occupied_frames"]
    / frame_count
)

region_summary["occupancy_contribution_pct"] = (
    100
    * region_summary["total_observations"]
    / observation_count
)

distinct_ids = (
    observations.groupby("region_id")["track_id"]
    .nunique()
    .reindex(region_ids, fill_value=0)
)

region_summary["distinct_track_ids"] = (
    distinct_ids.to_numpy()
)

boundary_counts = (
    observations.groupby("region_id")["boundary_clipped"]
    .sum()
    .reindex(region_ids, fill_value=0)
)

region_summary["boundary_observations"] = (
    boundary_counts.to_numpy()
)

region_summary["boundary_percentage"] = np.divide(
    100 * region_summary["boundary_observations"].to_numpy(),
    region_summary["total_observations"].to_numpy(),
    out=np.full(REGION_COUNT, np.nan),
    where=(
        region_summary["total_observations"].to_numpy()
        > 0
    )
)

mean_confidence = (
    observations.groupby("region_id")["confidence"]
    .mean()
    .reindex(region_ids)
)

region_summary["mean_detection_confidence"] = (
    mean_confidence.to_numpy()
)


# ============================================================
# 8. GLOBAL SPATIAL STATISTICS
# ============================================================

total_person_seconds = (
    observation_count / SOURCE_FPS
)

global_mean_occupancy = float(
    global_counts.mean()
)

total_distinct_ids = int(
    observations["track_id"].nunique()
)

boundary_observations = int(
    observations["boundary_clipped"].sum()
)

boundary_percentage = (
    100 * boundary_observations / observation_count
)

visited_regions = int(
    (region_summary["total_observations"] > 0).sum()
)

unvisited_regions = REGION_COUNT - visited_regions

visited_percentage = (
    100 * visited_regions / REGION_COUNT
)

most_occupied_region = region_summary.loc[
    region_summary["person_seconds"].idxmax()
]

peak_region_occupancy = int(
    region_summary["peak_occupancy"].max()
)

peak_regions = region_summary.loc[
    region_summary["peak_occupancy"]
    == peak_region_occupancy,
    "region_id"
].tolist()

ranked_regions = region_summary.sort_values(
    ["person_seconds", "region_id"],
    ascending=[False, True]
)

top_five_contribution = float(
    ranked_regions.head(5)[
        "occupancy_contribution_pct"
    ].sum()
)


# ============================================================
# 9. SPATIAL CONSISTENCY CHECKS
# ============================================================

checks.update({

    "All observations assigned to valid regions": bool(
        observations["region_id"]
        .between(1, REGION_COUNT)
        .all()
    ),

    "Complete regional occupancy matrix": (
        regional_counts.shape
        == (frame_count, REGION_COUNT)
    ),

    "Regional occupancy conservation per frame": (
        np.array_equal(
            regional_counts.sum(axis=1).to_numpy(),
            global_counts
        )
    ),

    "Total regional observation conservation": (
        region_summary["total_observations"].sum()
        == observation_count
    ),

    "Regional person-seconds conservation": (
        np.isclose(
            region_summary["person_seconds"].sum(),
            total_person_seconds
        )
    ),

    "Regional mean occupancy conservation": (
        np.isclose(
            region_summary["mean_occupancy"].sum(),
            global_mean_occupancy
        )
    ),

    "Regional contribution totals 100 percent": (
        np.isclose(
            region_summary[
                "occupancy_contribution_pct"
            ].sum(),
            100.0
        )
    ),

    "Regional boundary observation conservation": (
        region_summary["boundary_observations"].sum()
        == boundary_observations
    ),

    "Regional mean within peak occupancy": bool(
        (
            region_summary["mean_occupancy"]
            <= region_summary["peak_occupancy"]
        ).all()
    ),

    "Regional occupied duration within video duration": (
        bool(
            region_summary["occupied_duration_s"]
            .between(0, analysed_duration + 1e-9)
            .all()
        )
    ),

    "Grid area conservation": np.isclose(
        region_summary["area_px2"].sum(),
        SOURCE_WIDTH * SOURCE_HEIGHT
    ),
})

passed_checks = sum(
    bool(value) for value in checks.values()
)

total_checks = len(checks)

if passed_checks != total_checks:

    failed_checks = [
        name for name, passed in checks.items()
        if not passed
    ]

    raise RuntimeError(
        f"Spatial consistency checks failed: {failed_checks}"
    )

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=False
)


# ============================================================
# 10. EXPORT SPATIAL DATA
# ============================================================

summary = {
    "video_name": VIDEO_NAME,
    "tracking_run_id": TRACKING_RUN_ID,
    "analysis_run_id": RUN_ID,
    "source_width": SOURCE_WIDTH,
    "source_height": SOURCE_HEIGHT,
    "source_fps": SOURCE_FPS,
    "processed_frames": frame_count,
    "analysed_duration_s": analysed_duration,
    "grid_columns": GRID_COLUMNS,
    "grid_rows": GRID_ROWS,
    "total_regions": REGION_COUNT,
    "region_width_px": REGION_WIDTH,
    "region_height_px": REGION_HEIGHT,
    "region_area_px2": REGION_AREA,
    "total_observations": observation_count,
    "total_distinct_ids": total_distinct_ids,
    "total_person_seconds": total_person_seconds,
    "global_mean_occupancy": global_mean_occupancy,
    "visited_regions": visited_regions,
    "unvisited_regions": unvisited_regions,
    "visited_percentage": visited_percentage,
    "boundary_observations": boundary_observations,
    "boundary_percentage": boundary_percentage,
    "most_occupied_region": int(
        most_occupied_region["region_id"]
    ),
    "most_occupied_region_person_seconds": float(
        most_occupied_region["person_seconds"]
    ),
    "most_occupied_region_mean_occupancy": float(
        most_occupied_region["mean_occupancy"]
    ),
    "peak_region_occupancy": peak_region_occupancy,
    "peak_region_ids": ",".join(
        map(str, peak_regions)
    ),
    "top_five_contribution_pct": top_five_contribution,
    "passed_checks": passed_checks,
    "total_checks": total_checks,
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "spatial_summary.csv",
    index=False
)

region_summary.to_csv(
    OUTPUT_DIR / "region_summary.csv",
    index=False
)

regional_frame_export.to_csv(
    OUTPUT_DIR / "region_frame_occupancy.csv",
    index=False
)

observations.to_csv(
    OUTPUT_DIR / "spatial_observations.csv",
    index=False
)

configuration = {
    "video_name": VIDEO_NAME,
    "tracking_run_id": TRACKING_RUN_ID,
    "analysis_run_id": RUN_ID,
    "source_tracking_directory": str(INPUT_DIR),
    "source_width": SOURCE_WIDTH,
    "source_height": SOURCE_HEIGHT,
    "source_fps": SOURCE_FPS,
    "source_video_sha256": source_config["video_sha256"],
    "source_model_sha256": source_config["model_sha256"],
    "position_method": POSITION_METHOD,
    "grid_columns": GRID_COLUMNS,
    "grid_rows": GRID_ROWS,
    "region_numbering": "Row-major, starting at 1",
    "grid_indexing": "Zero-based",
    "coordinate_origin": "Top-left",
    "boundary_tolerance_px": BOUNDARY_TOLERANCE,
    "boundary_observations_retained": True,
    "physical_calibration": False,
    "figure_dpi": FIGURE_DPI,
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "validation_checks": {
        name: bool(passed)
        for name, passed in checks.items()
    },
}

with open(
    OUTPUT_DIR / "run_configuration.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(configuration, file, indent=4)


# ============================================================
# 11. FIGURE 1 - SPATIAL OBSERVATION DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(7, 10))

ax.scatter(
    observations["position_x"],
    observations["position_y"],
    s=5,
    alpha=0.20,
    color="steelblue",
    edgecolors="none"
)

ax.set_xticks(
    np.linspace(
        0,
        SOURCE_WIDTH,
        GRID_COLUMNS + 1
    )
)

ax.set_yticks(
    np.linspace(
        0,
        SOURCE_HEIGHT,
        GRID_ROWS + 1
    )
)

ax.set_xlim(0, SOURCE_WIDTH)
ax.set_ylim(SOURCE_HEIGHT, 0)

ax.set_aspect("equal")
ax.grid(alpha=0.4)

ax.set_title(
    f"Spatial Observation Distribution - {VIDEO_NAME}\n"
    f"{observation_count:,} tracked positions"
)

ax.set_xlabel("Horizontal position (pixels)")
ax.set_ylabel("Vertical position (pixels)")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "spatial_observation_distribution.png",
    dpi=FIGURE_DPI
)


# ============================================================
# 12. REGIONAL GRID VISUALIZATION FUNCTION
# ============================================================

def plot_regional_grid(
    column,
    title,
    colorbar_label,
    filename,
    value_format=".2f",
    cmap="YlOrRd"
):

    matrix = (
        region_summary[column]
        .to_numpy()
        .reshape(GRID_ROWS, GRID_COLUMNS)
    )

    fig, ax = plt.subplots(figsize=(7, 10))

    image = ax.imshow(
        matrix,
        cmap=cmap,
        interpolation="nearest",
        origin="upper",
        extent=[
            0,
            SOURCE_WIDTH,
            SOURCE_HEIGHT,
            0
        ],
        vmin=0,
        aspect="equal"
    )

    maximum = float(matrix.max())

    for row in range(GRID_ROWS):

        for col in range(GRID_COLUMNS):

            value = matrix[row, col]

            center_x = (
                col + 0.5
            ) * REGION_WIDTH

            center_y = (
                row + 0.5
            ) * REGION_HEIGHT

            text_color = (
                "white"
                if maximum > 0 and value > maximum * 0.65
                else "black"
            )

            ax.text(
                center_x,
                center_y,
                format(value, value_format),
                ha="center",
                va="center",
                color=text_color,
                fontsize=9
            )

    ax.set_xticks(
        np.linspace(
            0,
            SOURCE_WIDTH,
            GRID_COLUMNS + 1
        )
    )

    ax.set_yticks(
        np.linspace(
            0,
            SOURCE_HEIGHT,
            GRID_ROWS + 1
        )
    )

    ax.grid(
        color="gray",
        alpha=0.35,
        linewidth=0.6
    )

    ax.set_xlabel("Horizontal position (pixels)")
    ax.set_ylabel("Vertical position (pixels)")

    ax.set_title(
        f"{title} - {VIDEO_NAME}\n"
        f"{GRID_COLUMNS} x {GRID_ROWS} spatial grid"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    colorbar.set_label(colorbar_label)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=FIGURE_DPI
    )


# ============================================================
# 13. FIGURES 2-4 - REGIONAL OCCUPANCY
# ============================================================

plot_regional_grid(
    column="mean_occupancy",
    title="Regional Mean Occupancy",
    colorbar_label="Mean tracked people per region",
    filename="regional_mean_occupancy.png",
    value_format=".2f",
    cmap="YlOrRd"
)

plot_regional_grid(
    column="peak_occupancy",
    title="Regional Peak Occupancy",
    colorbar_label="Maximum simultaneous tracked people",
    filename="regional_peak_occupancy.png",
    value_format=".0f",
    cmap="OrRd"
)

plot_regional_grid(
    column="person_seconds",
    title="Regional Accumulated Occupancy",
    colorbar_label="Person-seconds",
    filename="regional_person_seconds.png",
    value_format=".1f",
    cmap="YlOrRd"
)


# ============================================================
# 14. FINAL REPORT
# ============================================================

elapsed = perf_counter() - start_time

print("\n" + "=" * 70)
print("SPATIAL CROWD OCCUPANCY ANALYSIS")
print("=" * 70)

print(f"\nVideo: {VIDEO_NAME}")

print(
    f"Source resolution: "
    f"{SOURCE_WIDTH} x {SOURCE_HEIGHT}"
)

print(f"Source FPS: {SOURCE_FPS:.2f}")
print(f"Processed frames: {frame_count:,}")
print(f"Analysed duration: {analysed_duration:.2f} s")
print(f"Position method: {POSITION_METHOD}")

print("\nGRID CONFIGURATION")
print("-" * 70)

print(f"Grid columns: {GRID_COLUMNS}")
print(f"Grid rows: {GRID_ROWS}")
print(f"Total regions: {REGION_COUNT}")

print(
    f"Region dimensions: "
    f"{REGION_WIDTH:.2f} x {REGION_HEIGHT:.2f} px"
)

print(f"Region area: {REGION_AREA:,.2f} px²")

print("\nGLOBAL SPATIAL STATISTICS")
print("-" * 70)

print(f"Total observations: {observation_count:,}")
print(f"Distinct tracking IDs: {total_distinct_ids}")

print(
    f"Global mean occupancy: "
    f"{global_mean_occupancy:.2f}"
)

print(f"Total person-seconds: {total_person_seconds:.2f}")

print(f"Visited regions: {visited_regions}/{REGION_COUNT}")
print(f"Unvisited regions: {unvisited_regions}")
print(f"Visited percentage: {visited_percentage:.2f}%")

print(
    f"Boundary observations: "
    f"{boundary_observations:,} "
    f"({boundary_percentage:.2f}%)"
)

print("\nREGIONAL OCCUPANCY")
print("-" * 70)

print(
    f"Most occupied region: "
    f"{int(most_occupied_region['region_id'])}"
)

print(
    f"Most occupied region row: "
    f"{int(most_occupied_region['grid_row']) + 1}"
)

print(
    f"Most occupied region column: "
    f"{int(most_occupied_region['grid_column']) + 1}"
)

print(
    f"Most occupied region person-seconds: "
    f"{most_occupied_region['person_seconds']:.2f}"
)

print(
    f"Most occupied region mean occupancy: "
    f"{most_occupied_region['mean_occupancy']:.2f}"
)

print(f"Maximum regional peak: {peak_region_occupancy}")
print(f"Regions reaching maximum peak: {peak_regions}")

print(
    f"Top five regions' occupancy contribution: "
    f"{top_five_contribution:.2f}%"
)

print("\nTOP 10 REGIONS BY PERSON-SECONDS")
print("-" * 70)

display_columns = [
    "region_id",
    "total_observations",
    "person_seconds",
    "mean_occupancy",
    "peak_occupancy",
    "distinct_track_ids",
    "occupied_percentage",
    "boundary_percentage",
]

print(
    ranked_regions.head(10)[display_columns]
    .to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}"
    )
)

print("\nVALIDATION CHECKS")
print("-" * 70)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

print(f"\nChecks passed: {passed_checks}/{total_checks}")
print(f"Analysis time: {elapsed:.2f} seconds")
print("Figures saved: 4")

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\n" + "=" * 70)
print("SPATIAL ANALYSIS COMPLETE")
print("=" * 70)

if SHOW_FIGURES:
    plt.show()
else:
    plt.close("all")

