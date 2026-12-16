# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 2026

@author: Kyle D Dattoo

Script 13 - Crowd Heatmap Analysis

Generate spatial crowd activity heatmaps from
previously exported tracking observations.

Includes:
    - Raw occupancy heatmaps
    - Gaussian smoothing
    - Smoothing sensitivity analysis
    - Boundary sensitivity analysis
    - Reference video frame overlays
    - Numerical heatmap exports

No YOLO inference is required.
"""

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from time import perf_counter

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import scipy

from scipy.ndimage import gaussian_filter
from matplotlib.colors import Normalize


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

VIDEO_NAME = "people"

TRACKING_RUN_ID = "20261208T185031_600185Z_77e657b0"

HEATMAP_SCALE = 0.25

DEFAULT_SIGMA = 8.0

COMPARISON_SIGMAS = [0.0, 4.0, 8.0, 16.0]

GAUSSIAN_MODE = "reflect"
GAUSSIAN_TRUNCATE = 4.0

REFERENCE_FRAME_INDEX = 0
OVERLAY_ALPHA = 0.65

COLORMAP = "inferno"

FIGURE_DPI = 150
SHOW_FIGURES = True

INPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "tracking"
    / VIDEO_NAME
    / TRACKING_RUN_ID
)

RUN_ID = (
    datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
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
ARRAYS_DIR = OUTPUT_DIR / "arrays"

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

VIDEO_PATH = (
    PROJECT_DIR
    / "videos"
    / source_config["video"]
)

if source_config["run_id"] != TRACKING_RUN_ID:
    raise ValueError("Tracking run ID mismatch.")

if Path(source_config["video"]).stem != VIDEO_NAME:
    raise ValueError("Video name mismatch.")

if POSITION_METHOD != "bottom_center":
    raise ValueError("Unexpected position method.")

if (
    SOURCE_WIDTH <= 0
    or SOURCE_HEIGHT <= 0
    or not np.isfinite(SOURCE_FPS)
    or SOURCE_FPS <= 0
    or not 0 < HEATMAP_SCALE <= 1
    or not 0 <= OVERLAY_ALPHA <= 1
    or DEFAULT_SIGMA < 0
    or any(sigma < 0 for sigma in COMPARISON_SIGMAS)
):
    raise ValueError("Invalid heatmap configuration.")

HEATMAP_WIDTH = max(
    1,
    round(SOURCE_WIDTH * HEATMAP_SCALE)
)

HEATMAP_HEIGHT = max(
    1,
    round(SOURCE_HEIGHT * HEATMAP_SCALE)
)

HEATMAP_SHAPE = (
    HEATMAP_HEIGHT,
    HEATMAP_WIDTH
)

CELL_WIDTH = SOURCE_WIDTH / HEATMAP_WIDTH
CELL_HEIGHT = SOURCE_HEIGHT / HEATMAP_HEIGHT

CELL_AREA = CELL_WIDTH * CELL_HEIGHT

FRAME_DURATION = 1.0 / SOURCE_FPS

EXTENT = [
    0,
    SOURCE_WIDTH,
    SOURCE_HEIGHT,
    0
]


# ============================================================
# 3. LOAD TRACKING DATA
# ============================================================

observations = pd.read_csv(
    INPUT_DIR / "track_observations.csv"
)

occupancy = pd.read_csv(
    INPUT_DIR / "frame_occupancy.csv"
)

required_columns = [
    "frame_index",
    "track_id",
    "position_x",
    "position_y",
    "boundary_clipped",
]

missing = [
    column
    for column in required_columns
    if column not in observations.columns
]

if missing:
    raise ValueError(
        f"Missing observation columns: {missing}"
    )

if observations.empty or occupancy.empty:
    raise ValueError("Input dataset is empty.")

if not pd.api.types.is_bool_dtype(
    observations["boundary_clipped"]
):
    raise ValueError("Invalid boundary flag data type.")

if observations["boundary_clipped"].isna().any():
    raise ValueError("Missing boundary flags.")

occupancy = occupancy.sort_values(
    "frame_index"
).reset_index(drop=True)

frame_count = len(occupancy)
observation_count = len(observations)

analysed_duration = frame_count / SOURCE_FPS

x = observations["position_x"].to_numpy(
    dtype=np.float64
)

y = observations["position_y"].to_numpy(
    dtype=np.float64
)

boundary_mask = observations[
    "boundary_clipped"
].to_numpy(dtype=bool)

non_boundary_mask = ~boundary_mask

all_mask = np.ones(
    observation_count,
    dtype=bool
)

boundary_count = int(boundary_mask.sum())

non_boundary_count = int(
    non_boundary_mask.sum()
)

total_person_seconds = (
    observation_count * FRAME_DURATION
)

boundary_person_seconds = (
    boundary_count * FRAME_DURATION
)

non_boundary_person_seconds = (
    non_boundary_count * FRAME_DURATION
)


# ============================================================
# 4. INPUT VALIDATION
# ============================================================

frame_indices = occupancy[
    "frame_index"
].to_numpy()

global_counts = occupancy[
    "active_tracks"
].to_numpy()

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

    "Finite positions": bool(
        np.isfinite(x).all()
        and np.isfinite(y).all()
    ),

    "Horizontal position bounds": bool(
        ((x >= 0) & (x <= SOURCE_WIDTH)).all()
    ),

    "Vertical position bounds": bool(
        ((y >= 0) & (y <= SOURCE_HEIGHT)).all()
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

    "Per-frame observation conservation": (
        np.array_equal(
            observations_per_frame,
            global_counts
        )
    ),

    "Total observation conservation": (
        observation_count == global_counts.sum()
    ),

    "Boundary count consistency": (
        boundary_count
        == source_config["boundary_observations"]
    ),

    "Observation partition consistency": (
        boundary_count + non_boundary_count
        == observation_count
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
# 5. MAP POSITIONS TO HEATMAP CELLS
# ============================================================

heatmap_x = np.floor(
    x / SOURCE_WIDTH * HEATMAP_WIDTH
).astype(int)

heatmap_y = np.floor(
    y / SOURCE_HEIGHT * HEATMAP_HEIGHT
).astype(int)

# Handle observations exactly on the image edges.

heatmap_x = np.clip(
    heatmap_x,
    0,
    HEATMAP_WIDTH - 1
)

heatmap_y = np.clip(
    heatmap_y,
    0,
    HEATMAP_HEIGHT - 1
)


# ============================================================
# 6. RAW HEATMAP GENERATION
# ============================================================

def create_raw_heatmap(mask):

    heatmap = np.zeros(
        HEATMAP_SHAPE,
        dtype=np.float64
    )

    # np.add.at correctly accumulates repeated indices.
    # Each observation contributes one frame duration.

    np.add.at(
        heatmap,
        (
            heatmap_y[mask],
            heatmap_x[mask]
        ),
        FRAME_DURATION
    )

    return heatmap


raw_all = create_raw_heatmap(all_mask)

raw_non_boundary = create_raw_heatmap(
    non_boundary_mask
)

raw_boundary = create_raw_heatmap(
    boundary_mask
)


# ============================================================
# 7. GAUSSIAN SMOOTHING
# ============================================================

def smooth_heatmap(heatmap, sigma):

    if sigma == 0:
        return heatmap.copy()

    return gaussian_filter(
        heatmap,
        sigma=sigma,
        mode=GAUSSIAN_MODE,
        truncate=GAUSSIAN_TRUNCATE
    )


smooth_all = smooth_heatmap(
    raw_all,
    DEFAULT_SIGMA
)

smooth_non_boundary = smooth_heatmap(
    raw_non_boundary,
    DEFAULT_SIGMA
)

smooth_boundary = smooth_heatmap(
    raw_boundary,
    DEFAULT_SIGMA
)

smoothing_comparison = {
    sigma: smooth_heatmap(raw_all, sigma)
    for sigma in COMPARISON_SIGMAS
}

# Average occupancy contribution per heatmap cell.

mean_occupancy_all = (
    smooth_all / analysed_duration
)


# ============================================================
# 8. HEATMAP VALIDATION
# ============================================================

def mass_matches(heatmap, expected):

    return bool(
        np.isclose(
            heatmap.sum(),
            expected,
            atol=1e-9,
            rtol=1e-9
        )
    )


all_heatmaps = [
    raw_all,
    raw_non_boundary,
    raw_boundary,
    smooth_all,
    smooth_non_boundary,
    smooth_boundary,
    mean_occupancy_all,
    *smoothing_comparison.values()
]

checks.update({

    "Heatmap coordinate bounds": bool(
        (
            (heatmap_x >= 0)
            & (heatmap_x < HEATMAP_WIDTH)
            & (heatmap_y >= 0)
            & (heatmap_y < HEATMAP_HEIGHT)
        ).all()
    ),

    "Correct heatmap dimensions": all(
        heatmap.shape == HEATMAP_SHAPE
        for heatmap in all_heatmaps
    ),

    "Finite heatmap values": all(
        np.isfinite(heatmap).all()
        for heatmap in all_heatmaps
    ),

    "Non-negative heatmap values": all(
        (heatmap >= 0).all()
        for heatmap in all_heatmaps
    ),

    "Raw total person-seconds conservation": (
        mass_matches(
            raw_all,
            total_person_seconds
        )
    ),

    "Raw non-boundary conservation": (
        mass_matches(
            raw_non_boundary,
            non_boundary_person_seconds
        )
    ),

    "Raw boundary conservation": (
        mass_matches(
            raw_boundary,
            boundary_person_seconds
        )
    ),

    "Raw heatmap partition consistency": (
        np.allclose(
            raw_all,
            raw_non_boundary + raw_boundary,
            atol=1e-12,
            rtol=1e-9
        )
    ),

    "Smoothed total person-seconds conservation": (
        mass_matches(
            smooth_all,
            total_person_seconds
        )
    ),

    "Smoothed non-boundary conservation": (
        mass_matches(
            smooth_non_boundary,
            non_boundary_person_seconds
        )
    ),

    "Smoothed boundary conservation": (
        mass_matches(
            smooth_boundary,
            boundary_person_seconds
        )
    ),

    "Smoothed heatmap partition consistency": (
        np.allclose(
            smooth_all,
            smooth_non_boundary + smooth_boundary,
            atol=1e-12,
            rtol=1e-9
        )
    ),

    "All smoothing levels conserve occupancy": all(
        mass_matches(
            heatmap,
            total_person_seconds
        )
        for heatmap in smoothing_comparison.values()
    ),

    "Smoothed peak within raw peak": (
        smooth_all.max() <= raw_all.max() + 1e-12
    ),

    "Mean occupancy conservation": (
        mass_matches(
            mean_occupancy_all,
            global_counts.mean()
        )
    ),
})

failed_checks = [
    name for name, passed in checks.items()
    if not passed
]

if failed_checks:
    raise RuntimeError(
        f"Heatmap validation failed: {failed_checks}"
    )


# ============================================================
# 9. HEATMAP STATISTICS
# ============================================================

def describe_heatmap(
    name,
    heatmap,
    sigma,
    count
):

    peak_row, peak_col = np.unravel_index(
        np.argmax(heatmap),
        heatmap.shape
    )

    peak_value = float(heatmap.max())

    return {
        "heatmap": name,
        "sigma_cells": sigma,
        "sigma_source_x_px": sigma * CELL_WIDTH,
        "sigma_source_y_px": sigma * CELL_HEIGHT,
        "observation_count": count,
        "total_person_seconds": float(heatmap.sum()),
        "peak_cell_person_seconds": peak_value,
        "peak_source_x_px": (
            (peak_col + 0.5) * CELL_WIDTH
            if peak_value > 0 else np.nan
        ),
        "peak_source_y_px": (
            (peak_row + 0.5) * CELL_HEIGHT
            if peak_value > 0 else np.nan
        ),
        "nonzero_cells": int(
            np.count_nonzero(heatmap)
        ),
        "mean_cell_person_seconds": float(
            heatmap.mean()
        ),
        "std_cell_person_seconds": float(
            heatmap.std()
        ),
    }


heatmap_statistics = pd.DataFrame([

    describe_heatmap(
        "raw_all",
        raw_all,
        0,
        observation_count
    ),

    describe_heatmap(
        "raw_non_boundary",
        raw_non_boundary,
        0,
        non_boundary_count
    ),

    describe_heatmap(
        "raw_boundary",
        raw_boundary,
        0,
        boundary_count
    ),

    describe_heatmap(
        "smoothed_all",
        smooth_all,
        DEFAULT_SIGMA,
        observation_count
    ),

    describe_heatmap(
        "smoothed_non_boundary",
        smooth_non_boundary,
        DEFAULT_SIGMA,
        non_boundary_count
    ),

    describe_heatmap(
        "smoothed_boundary",
        smooth_boundary,
        DEFAULT_SIGMA,
        boundary_count
    ),
])

smoothing_statistics = pd.DataFrame([

    describe_heatmap(
        f"sigma_{sigma:g}",
        heatmap,
        sigma,
        observation_count
    )

    for sigma, heatmap
    in smoothing_comparison.items()
])

raw_nonzero_cells = int(
    np.count_nonzero(raw_all)
)

raw_coverage_pct = (
    100 * raw_nonzero_cells / raw_all.size
)

boundary_percentage = (
    100 * boundary_count / observation_count
)

peak_reduction_pct = (
    100
    * (1 - smooth_all.max() / raw_all.max())
)


# ============================================================
# 10. LOAD REFERENCE VIDEO FRAME
# ============================================================

capture = cv2.VideoCapture(str(VIDEO_PATH))

try:

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    if REFERENCE_FRAME_INDEX != 0:

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            REFERENCE_FRAME_INDEX
        )

    success, reference_frame = capture.read()

    if not success:
        raise RuntimeError(
            "Could not read reference frame."
        )

finally:

    capture.release()

reference_rgb = cv2.cvtColor(
    reference_frame,
    cv2.COLOR_BGR2RGB
)

checks["Reference frame dimensions"] = (
    reference_rgb.shape[:2]
    == (SOURCE_HEIGHT, SOURCE_WIDTH)
)

if not checks["Reference frame dimensions"]:
    raise ValueError(
        "Reference frame dimensions do not match "
        "the tracking configuration."
    )

passed_checks = sum(
    bool(value) for value in checks.values()
)

total_checks = len(checks)


# ============================================================
# 11. CREATE OUTPUT DIRECTORIES
# ============================================================

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=False
)

ARRAYS_DIR.mkdir(
    parents=True,
    exist_ok=False
)


# ============================================================
# 12. NUMERICAL EXPORTS
# ============================================================

np.savez_compressed(
    ARRAYS_DIR / "crowd_heatmaps.npz",

    raw_all=raw_all,
    raw_non_boundary=raw_non_boundary,
    raw_boundary=raw_boundary,

    smoothed_all=smooth_all,
    smoothed_non_boundary=smooth_non_boundary,
    smoothed_boundary=smooth_boundary,

    mean_occupancy_all=mean_occupancy_all,

    source_width=SOURCE_WIDTH,
    source_height=SOURCE_HEIGHT,
    source_fps=SOURCE_FPS,

    cell_width_px=CELL_WIDTH,
    cell_height_px=CELL_HEIGHT,

    analysed_duration_s=analysed_duration
)

np.savez_compressed(
    ARRAYS_DIR / "smoothing_comparison.npz",

    **{
        f"sigma_{sigma:g}": heatmap
        for sigma, heatmap
        in smoothing_comparison.items()
    }
)

heatmap_statistics.to_csv(
    OUTPUT_DIR / "heatmap_statistics.csv",
    index=False
)

smoothing_statistics.to_csv(
    OUTPUT_DIR / "smoothing_statistics.csv",
    index=False
)


# ============================================================
# 13. PLOTTING UTILITIES
# ============================================================

figure_count = 0


def configure_axis(ax, title):

    ax.set_title(title)
    ax.set_xlabel("Horizontal position (pixels)")
    ax.set_ylabel("Vertical position (pixels)")

    ax.set_xlim(0, SOURCE_WIDTH)
    ax.set_ylim(SOURCE_HEIGHT, 0)

    ax.set_aspect("equal")


def save_figure(fig, filename):

    global figure_count

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    figure_count += 1


def plot_single_heatmap(
    heatmap,
    title,
    filename,
    colorbar_label
):

    fig, ax = plt.subplots(
        figsize=(7, 10),
        layout="constrained"
    )

    image = ax.imshow(
        heatmap,
        cmap=COLORMAP,
        origin="upper",
        extent=EXTENT,
        interpolation="nearest",
        vmin=0
    )

    configure_axis(ax, title)

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    colorbar.set_label(colorbar_label)

    save_figure(fig, filename)


# ============================================================
# 14. FIGURE 1 - RAW HEATMAP
# ============================================================

plot_single_heatmap(
    raw_all,

    f"Raw Crowd Activity Heatmap - {VIDEO_NAME}\n"
    f"{HEATMAP_WIDTH} x {HEATMAP_HEIGHT} cells",

    "raw_crowd_heatmap.png",

    "Person-seconds per heatmap cell"
)


# ============================================================
# 15. FIGURE 2 - SMOOTHED HEATMAP
# ============================================================

plot_single_heatmap(
    smooth_all,

    f"Smoothed Crowd Activity Heatmap - {VIDEO_NAME}\n"
    f"Gaussian sigma = {DEFAULT_SIGMA:g} cells",

    "smoothed_crowd_heatmap.png",

    "Person-seconds per heatmap cell"
)


# ============================================================
# 16. FIGURE 3 - SMOOTHING COMPARISON
# ============================================================

# Independent scales reveal spatial patterns at each
# smoothing level. The individual maxima are displayed
# explicitly to avoid implying equal absolute intensity.

fig, axes = plt.subplots(
    1,
    len(COMPARISON_SIGMAS),
    figsize=(4 * len(COMPARISON_SIGMAS), 8),
    squeeze=False,
    layout="constrained"
)

for ax, sigma in zip(
    axes.ravel(),
    COMPARISON_SIGMAS
):

    heatmap = smoothing_comparison[sigma]

    image = ax.imshow(
        heatmap,
        cmap=COLORMAP,
        origin="upper",
        extent=EXTENT,
        interpolation="nearest",
        vmin=0
    )

    configure_axis(
        ax,
        f"Sigma = {sigma:g}\n"
        f"Peak = {heatmap.max():.5f}"
    )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

fig.suptitle(
    f"Gaussian Smoothing Comparison - {VIDEO_NAME}\n"
    "Independent colour scales | Person-seconds per cell"
)

save_figure(
    fig,
    "gaussian_smoothing_comparison.png"
)


# ============================================================
# 17. FIGURE 4 - BOUNDARY SENSITIVITY
# ============================================================

# All three heatmaps use the same colour scale.

shared_max = float(smooth_all.max())

shared_norm = Normalize(
    vmin=0,
    vmax=shared_max
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 9),
    layout="constrained"
)

boundary_comparison = [

    (
        smooth_all,
        "All observations",
        total_person_seconds
    ),

    (
        smooth_non_boundary,
        "Non-boundary observations",
        non_boundary_person_seconds
    ),

    (
        smooth_boundary,
        "Boundary-only observations",
        boundary_person_seconds
    ),
]

for ax, (heatmap, name, total) in zip(
    axes,
    boundary_comparison
):

    image = ax.imshow(
        heatmap,
        cmap=COLORMAP,
        norm=shared_norm,
        origin="upper",
        extent=EXTENT,
        interpolation="nearest"
    )

    configure_axis(
        ax,
        f"{name}\n{total:.2f} person-seconds"
    )

colorbar = fig.colorbar(
    image,
    ax=axes,
    fraction=0.025,
    pad=0.03
)

colorbar.set_label(
    "Person-seconds per heatmap cell"
)

fig.suptitle(
    f"Boundary Sensitivity Analysis - {VIDEO_NAME}\n"
    "Shared absolute colour scale"
)

save_figure(
    fig,
    "boundary_sensitivity_comparison.png"
)


# ============================================================
# 18. FIGURE 5 - VIDEO REFERENCE OVERLAY
# ============================================================

def draw_overlay(ax, heatmap, title):

    ax.imshow(
        reference_rgb,
        origin="upper",
        extent=EXTENT
    )

    normalized = np.clip(
        heatmap / shared_max,
        0,
        1
    )

    # Higher activity receives greater opacity.
    # Empty heatmap cells remain transparent.

    alpha_map = (
        OVERLAY_ALPHA * np.sqrt(normalized)
    )

    image = ax.imshow(
        heatmap,
        cmap=COLORMAP,
        norm=shared_norm,
        origin="upper",
        extent=EXTENT,
        interpolation="bilinear",
        alpha=alpha_map
    )

    configure_axis(ax, title)

    return image


fig, axes = plt.subplots(
    1,
    2,
    figsize=(11, 10),
    layout="constrained"
)

draw_overlay(
    axes[0],
    smooth_all,
    "All observations"
)

image = draw_overlay(
    axes[1],
    smooth_non_boundary,
    "Non-boundary observations"
)

# Independent colourbar mappable avoids inheriting
# the spatially varying overlay transparency.

mappable = plt.cm.ScalarMappable(
    norm=shared_norm,
    cmap=COLORMAP
)

colorbar = fig.colorbar(
    mappable,
    ax=axes,
    fraction=0.035,
    pad=0.03
)

colorbar.set_label(
    "Person-seconds per heatmap cell"
)

fig.suptitle(
    f"Crowd Activity Reference Overlay - {VIDEO_NAME}\n"
    f"Reference frame {REFERENCE_FRAME_INDEX + 1}"
)

save_figure(
    fig,
    "crowd_heatmap_reference_overlay.png"
)


# ============================================================
# 19. FIGURE 6 - AVERAGE OCCUPANCY HEATMAP
# ============================================================

plot_single_heatmap(
    mean_occupancy_all,

    f"Mean Spatial Occupancy - {VIDEO_NAME}\n"
    f"Analysed duration: {analysed_duration:.2f} s",

    "mean_spatial_occupancy_heatmap.png",

    "Mean tracked occupancy contribution per cell"
)


# ============================================================
# 20. SUMMARY AND CONFIGURATION EXPORTS
# ============================================================

elapsed = perf_counter() - start_time

summary = {

    "video_name": VIDEO_NAME,
    "tracking_run_id": TRACKING_RUN_ID,
    "analysis_run_id": RUN_ID,

    "source_width": SOURCE_WIDTH,
    "source_height": SOURCE_HEIGHT,
    "source_fps": SOURCE_FPS,

    "processed_frames": frame_count,
    "analysed_duration_s": analysed_duration,

    "heatmap_width": HEATMAP_WIDTH,
    "heatmap_height": HEATMAP_HEIGHT,
    "heatmap_cells": raw_all.size,

    "cell_width_px": CELL_WIDTH,
    "cell_height_px": CELL_HEIGHT,
    "cell_area_px2": CELL_AREA,

    "default_sigma_cells": DEFAULT_SIGMA,

    "total_observations": observation_count,
    "non_boundary_observations": non_boundary_count,
    "boundary_observations": boundary_count,
    "boundary_percentage": boundary_percentage,

    "total_person_seconds": total_person_seconds,
    "non_boundary_person_seconds": (
        non_boundary_person_seconds
    ),
    "boundary_person_seconds": boundary_person_seconds,

    "global_mean_occupancy": float(
        global_counts.mean()
    ),

    "raw_nonzero_cells": raw_nonzero_cells,
    "raw_coverage_pct": raw_coverage_pct,

    "raw_peak": float(raw_all.max()),
    "smoothed_peak": float(smooth_all.max()),
    "peak_reduction_pct": peak_reduction_pct,

    "passed_checks": passed_checks,
    "total_checks": total_checks,

    "figures_saved": figure_count,
    "analysis_time_s": elapsed,
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "heatmap_summary.csv",
    index=False
)

configuration = {

    "video_name": VIDEO_NAME,
    "tracking_run_id": TRACKING_RUN_ID,
    "analysis_run_id": RUN_ID,

    "source_tracking_directory": str(INPUT_DIR),
    "source_video": str(VIDEO_PATH),

    "source_video_sha256": (
        source_config["video_sha256"]
    ),

    "source_model_sha256": (
        source_config["model_sha256"]
    ),

    "position_method": POSITION_METHOD,

    "heatmap_scale": HEATMAP_SCALE,
    "heatmap_shape": list(HEATMAP_SHAPE),

    "default_sigma": DEFAULT_SIGMA,
    "comparison_sigmas": COMPARISON_SIGMAS,

    "gaussian_mode": GAUSSIAN_MODE,
    "gaussian_truncate": GAUSSIAN_TRUNCATE,

    "reference_frame_index": REFERENCE_FRAME_INDEX,
    "overlay_alpha": OVERLAY_ALPHA,

    "coordinate_origin": "Top-left",
    "heatmap_units": "Person-seconds per cell",

    "boundary_observations_retained": True,
    "boundary_sensitivity_analysis": True,

    "physical_calibration": False,
    "camera_motion_compensation": False,

    "colormap": COLORMAP,
    "figure_dpi": FIGURE_DPI,

    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "opencv": cv2.__version__,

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

    json.dump(
        configuration,
        file,
        indent=4
    )


# ============================================================
# 21. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("CROWD HEATMAP ANALYSIS")
print("=" * 70)

print(f"\nVideo: {VIDEO_NAME}")

print(
    f"Source resolution: "
    f"{SOURCE_WIDTH} x {SOURCE_HEIGHT}"
)

print(f"Source FPS: {SOURCE_FPS:.2f}")
print(f"Processed frames: {frame_count:,}")
print(f"Analysed duration: {analysed_duration:.2f} s")

print("\nHEATMAP CONFIGURATION")
print("-" * 70)

print(
    f"Heatmap resolution: "
    f"{HEATMAP_WIDTH} x {HEATMAP_HEIGHT}"
)

print(f"Heatmap cells: {raw_all.size:,}")

print(
    f"Cell dimensions: "
    f"{CELL_WIDTH:.2f} x {CELL_HEIGHT:.2f} px"
)

print(f"Cell area: {CELL_AREA:.2f} px²")
print(f"Default sigma: {DEFAULT_SIGMA:g} cells")

print(
    f"Equivalent source sigma: "
    f"{DEFAULT_SIGMA * CELL_WIDTH:.2f} x "
    f"{DEFAULT_SIGMA * CELL_HEIGHT:.2f} px"
)

print(f"Boundary handling: {GAUSSIAN_MODE}")

print("\nOBSERVATION STATISTICS")
print("-" * 70)

print(f"Total observations: {observation_count:,}")

print(
    f"Non-boundary observations: "
    f"{non_boundary_count:,}"
)

print(
    f"Boundary observations: "
    f"{boundary_count:,} "
    f"({boundary_percentage:.2f}%)"
)

print("\nOCCUPANCY CONSERVATION")
print("-" * 70)

print(
    f"Total person-seconds: "
    f"{total_person_seconds:.2f}"
)

print(
    f"Non-boundary person-seconds: "
    f"{non_boundary_person_seconds:.2f}"
)

print(
    f"Boundary person-seconds: "
    f"{boundary_person_seconds:.2f}"
)

print(f"Raw heatmap sum: {raw_all.sum():.6f}")

print(
    f"Smoothed heatmap sum: "
    f"{smooth_all.sum():.6f}"
)

print(
    f"Mean occupancy heatmap sum: "
    f"{mean_occupancy_all.sum():.6f}"
)

print("\nSPATIAL HEATMAP STATISTICS")
print("-" * 70)

print(
    f"Raw nonzero cells: "
    f"{raw_nonzero_cells:,}"
)

print(f"Raw cell coverage: {raw_coverage_pct:.2f}%")
print(f"Raw peak: {raw_all.max():.8f}")
print(f"Smoothed peak: {smooth_all.max():.8f}")
print(f"Peak reduction: {peak_reduction_pct:.2f}%")

print("\nHEATMAP COMPARISON")
print("-" * 70)

display_columns = [
    "heatmap",
    "total_person_seconds",
    "peak_cell_person_seconds",
    "peak_source_x_px",
    "peak_source_y_px",
    "nonzero_cells",
]

print(
    heatmap_statistics[display_columns]
    .to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nGAUSSIAN SMOOTHING COMPARISON")
print("-" * 70)

print(
    smoothing_statistics[display_columns]
    .to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nVALIDATION CHECKS")
print("-" * 70)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

print(f"\nChecks passed: {passed_checks}/{total_checks}")

print(f"Analysis time: {elapsed:.2f} seconds")
print(f"Figures saved: {figure_count}")

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\n" + "=" * 70)
print("HEATMAP ANALYSIS COMPLETE")
print("=" * 70)

if SHOW_FIGURES:
    plt.show()
else:
    plt.close("all")