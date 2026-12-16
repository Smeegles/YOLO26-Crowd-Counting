# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 2026

@author: Kyle D Dattoo

Script 11 - Temporal Crowd Occupancy Analysis

Analyse previously exported tracking data without
running YOLO or ByteTrack again.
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

ROLLING_WINDOWS_SECONDS = [1, 3, 5]

SHOW_FIGURES = True
FIGURE_DPI = 150

INPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "tracking"
    / VIDEO_NAME
    / TRACKING_RUN_ID
)

INPUT_CSV = INPUT_DIR / "frame_occupancy.csv"
INPUT_CONFIG = INPUT_DIR / "run_configuration.json"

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
# 2. LOAD TRACKING DATA
# ============================================================

# ============================================================
# 2. LOAD TRACKING DATA
# ============================================================

# Verify that both required input files exist.
if not INPUT_CSV.is_file():
    raise FileNotFoundError(INPUT_CSV)

if not INPUT_CONFIG.is_file():
    raise FileNotFoundError(INPUT_CONFIG)

# Load the original tracking configuration.
with open(INPUT_CONFIG, "r", encoding="utf-8") as file:
    tracking_configuration = json.load(file)

# Retrieve the exact source frame rate.
SOURCE_FPS = float(tracking_configuration["source_fps"])

# Validate the retrieved frame rate.
if not np.isfinite(SOURCE_FPS) or SOURCE_FPS <= 0:
    raise ValueError("Source FPS must be finite and positive.")

# Report the retrieved frame rate.
print(f"Source FPS from metadata: {SOURCE_FPS:.12f}")

# Load the exported frame occupancy data.
df = pd.read_csv(INPUT_CSV)

required_columns = [
    "frame_index",
    "timestamp_s",
    "active_tracks",
    "cumulative_ids",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df.empty:
    raise ValueError("The occupancy dataset is empty.")

for column in required_columns:
    df[column] = pd.to_numeric(df[column], errors="raise")

if not np.isfinite(df[required_columns].to_numpy()).all():
    raise ValueError("Invalid or missing numerical values.")

df = df.sort_values("frame_index").reset_index(drop=True)

frame_count = len(df)
frame_duration = 1.0 / SOURCE_FPS
analysed_duration = frame_count / SOURCE_FPS

counts = df["active_tracks"].to_numpy()
timestamps = df["timestamp_s"].to_numpy()


# ============================================================
# 3. INPUT VALIDATION
# ============================================================

checks = {
    "Sequential frame indices": np.array_equal(
        df["frame_index"].to_numpy(),
        np.arange(1, frame_count + 1)
    ),

    "Non-negative occupancy": bool(
        (df["active_tracks"] >= 0).all()
    ),

    "Integer occupancy": bool(
        np.equal(counts, np.floor(counts)).all()
    ),

    "Expected timestamps": np.allclose(
        timestamps,
        np.arange(frame_count) / SOURCE_FPS,
        atol=0.001,
        rtol=0
    ),

    "Non-decreasing cumulative IDs": bool(
        (df["cumulative_ids"].diff().dropna() >= 0).all()
    ),

    "Active tracks within cumulative IDs": bool(
        (df["active_tracks"] <= df["cumulative_ids"]).all()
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

FIGURES_DIR.mkdir(parents=True, exist_ok=False)


# ============================================================
# 4. OCCUPANCY STATISTICS
# ============================================================

mean_occupancy = float(np.mean(counts))
median_occupancy = float(np.median(counts))

min_occupancy = int(np.min(counts))
max_occupancy = int(np.max(counts))

std_occupancy = float(np.std(counts, ddof=0))

p25_occupancy = float(np.percentile(counts, 25))
p75_occupancy = float(np.percentile(counts, 75))
p95_occupancy = float(np.percentile(counts, 95))

peak_frames = df.loc[
    df["active_tracks"] == max_occupancy
]

first_peak_timestamp = float(
    peak_frames["timestamp_s"].iloc[0]
)

last_peak_timestamp = float(
    peak_frames["timestamp_s"].iloc[-1]
)

peak_duration = len(peak_frames) / SOURCE_FPS

total_distinct_ids = int(
    df["cumulative_ids"].iloc[-1]
)

empty_frames = int(
    (df["active_tracks"] == 0).sum()
)

empty_duration = empty_frames / SOURCE_FPS

occupied_percentage = (
    100 * (frame_count - empty_frames) / frame_count
)


# ============================================================
# 5. ROLLING OCCUPANCY
# ============================================================

rolling_columns = []

for seconds in ROLLING_WINDOWS_SECONDS:

    window_frames = max(
        1, round(seconds * SOURCE_FPS)
    )

    column_name = f"rolling_mean_{seconds}s"

    df[column_name] = (
        df["active_tracks"]
        .rolling(
            window=window_frames,
            min_periods=1
        )
        .mean()
    )

    rolling_columns.append(column_name)


# ============================================================
# 6. PERSON-SECONDS
# ============================================================

df["person_seconds"] = (
    df["active_tracks"] * frame_duration
)

df["cumulative_person_seconds"] = (
    df["person_seconds"].cumsum()
)

total_person_seconds = float(
    df["cumulative_person_seconds"].iloc[-1]
)

total_person_minutes = total_person_seconds / 60


# ============================================================
# 7. OCCUPANCY DISTRIBUTION
# ============================================================

distribution = (
    df["active_tracks"]
    .value_counts()
    .sort_index()
    .rename_axis("occupancy")
    .reset_index(name="frame_count")
)

distribution["duration_s"] = (
    distribution["frame_count"] / SOURCE_FPS
)

distribution["percentage"] = (
    100 * distribution["frame_count"] / frame_count
)

modal_occupancy = int(
    distribution.loc[
        distribution["frame_count"].idxmax(),
        "occupancy"
    ]
)


# ============================================================
# 8. OUTPUT VALIDATION
# ============================================================

checks.update({

    "Distribution frame count": (
        distribution["frame_count"].sum()
        == frame_count
    ),

    "Distribution duration": np.isclose(
        distribution["duration_s"].sum(),
        analysed_duration
    ),

    "Distribution percentage": np.isclose(
        distribution["percentage"].sum(),
        100.0
    ),

    "Person-seconds consistency": np.isclose(
        total_person_seconds,
        mean_occupancy * analysed_duration
    ),

    "Rolling averages within occupancy range": all(
        df[column].between(
            min_occupancy - 1e-9,
            max_occupancy + 1e-9
        ).all()
        for column in rolling_columns
    ),

    "Cumulative person-seconds non-decreasing": bool(
        (
            df["cumulative_person_seconds"]
            .diff()
            .dropna() >= 0
        ).all()
    ),
})

passed_checks = sum(
    bool(value) for value in checks.values()
)

total_checks = len(checks)

if passed_checks != total_checks:
    raise RuntimeError(
        "Temporal analysis consistency checks failed."
    )


# ============================================================
# 9. EXPORT DATA
# ============================================================

summary = {
    "video_name": VIDEO_NAME,
    "tracking_run_id": TRACKING_RUN_ID,
    "source_fps": SOURCE_FPS,
    "processed_frames": frame_count,
    "analysed_duration_s": analysed_duration,
    "mean_occupancy": mean_occupancy,
    "median_occupancy": median_occupancy,
    "modal_occupancy": modal_occupancy,
    "min_occupancy": min_occupancy,
    "max_occupancy": max_occupancy,
    "std_occupancy": std_occupancy,
    "p25_occupancy": p25_occupancy,
    "p75_occupancy": p75_occupancy,
    "p95_occupancy": p95_occupancy,
    "first_peak_timestamp_s": first_peak_timestamp,
    "last_peak_timestamp_s": last_peak_timestamp,
    "peak_frame_count": len(peak_frames),
    "peak_duration_s": peak_duration,
    "empty_duration_s": empty_duration,
    "occupied_percentage": occupied_percentage,
    "total_distinct_ids": total_distinct_ids,
    "total_person_seconds": total_person_seconds,
    "total_person_minutes": total_person_minutes,
    "passed_checks": passed_checks,
    "total_checks": total_checks,
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "temporal_summary.csv",
    index=False
)

df.to_csv(
    OUTPUT_DIR / "temporal_occupancy.csv",
    index=False
)

distribution.to_csv(
    OUTPUT_DIR / "occupancy_distribution.csv",
    index=False
)

configuration = {
    "video_name": VIDEO_NAME,
    "source_fps": SOURCE_FPS,
    "tracking_run_id": TRACKING_RUN_ID,
    "analysis_run_id": RUN_ID,
    "input_csv": str(INPUT_CSV),
    "rolling_windows_seconds": ROLLING_WINDOWS_SECONDS,
    "rolling_window_type": "trailing",
    "rolling_min_periods": 1,
    "figure_dpi": FIGURE_DPI,
    "occupancy_source": "active_tracks",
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
# 10. FIGURE 1 - OCCUPANCY OVER TIME
# ============================================================

fig, ax = plt.subplots(figsize=(12, 5))

ax.step(
    np.append(timestamps, analysed_duration),
    np.append(counts, counts[-1]),
    where="post",
    color="steelblue",
    linewidth=1.4,
    label="Tracked occupancy"
)

ax.axhline(
    mean_occupancy,
    color="darkorange",
    linestyle="--",
    label=f"Mean: {mean_occupancy:.2f}"
)

ax.scatter(
    first_peak_timestamp,
    max_occupancy,
    color="red",
    zorder=5,
    label=f"First peak: {max_occupancy}"
)

ax.set_title(f"Temporal Crowd Occupancy - {VIDEO_NAME}")
ax.set_xlabel("Video time (seconds)")
ax.set_ylabel("Active tracked people")
ax.set_xlim(0, analysed_duration)
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "occupancy_over_time.png",
    dpi=FIGURE_DPI
)


# ============================================================
# 11. FIGURE 2 - ROLLING OCCUPANCY
# ============================================================

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    timestamps,
    counts,
    color="gray",
    alpha=0.35,
    linewidth=1,
    label="Raw occupancy"
)

colors = ["steelblue", "darkorange", "seagreen"]

for i, seconds in enumerate(ROLLING_WINDOWS_SECONDS):

    ax.plot(
        timestamps,
        df[f"rolling_mean_{seconds}s"],
        color=colors[i % len(colors)],
        linewidth=2,
        label=f"{seconds}-second rolling mean"
    )

ax.set_title(f"Smoothed Crowd Occupancy - {VIDEO_NAME}")
ax.set_xlabel("Video time (seconds)")
ax.set_ylabel("Active tracked people")
ax.set_xlim(0, analysed_duration)
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "rolling_occupancy.png",
    dpi=FIGURE_DPI
)


# ============================================================
# 12. FIGURE 3 - OCCUPANCY DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    distribution["occupancy"],
    distribution["percentage"],
    color="steelblue",
    edgecolor="black",
    alpha=0.8
)

ax.axvline(
    mean_occupancy,
    color="darkorange",
    linestyle="--",
    linewidth=2,
    label=f"Mean: {mean_occupancy:.2f}"
)

ax.set_title(f"Crowd Occupancy Distribution - {VIDEO_NAME}")
ax.set_xlabel("Number of active tracked people")
ax.set_ylabel("Percentage of analysed time (%)")

ax.set_xticks(
    np.arange(min_occupancy, max_occupancy + 1)
)

ax.grid(axis="y", alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "occupancy_distribution.png",
    dpi=FIGURE_DPI
)


# ============================================================
# 13. FIGURE 4 - CUMULATIVE PERSON-SECONDS
# ============================================================

fig, ax = plt.subplots(figsize=(12, 5))

cumulative_times = np.arange(
    frame_count + 1
) / SOURCE_FPS

cumulative_values = np.insert(
    df["cumulative_person_seconds"].to_numpy(),
    0,
    0.0
)

ax.plot(
    cumulative_times,
    cumulative_values,
    color="seagreen",
    linewidth=2
)

ax.fill_between(
    cumulative_times,
    cumulative_values,
    color="seagreen",
    alpha=0.15
)

ax.set_title(f"Accumulated Crowd Occupancy - {VIDEO_NAME}")
ax.set_xlabel("Video time (seconds)")
ax.set_ylabel("Cumulative person-seconds")
ax.set_xlim(0, analysed_duration)
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "cumulative_person_seconds.png",
    dpi=FIGURE_DPI
)


# ============================================================
# 14. FINAL REPORT
# ============================================================

elapsed = perf_counter() - start_time

print("\n" + "=" * 65)
print("TEMPORAL CROWD OCCUPANCY ANALYSIS")
print("=" * 65)

print(f"\nVideo: {VIDEO_NAME}")
print(f"Source FPS: {SOURCE_FPS:.2f}")
print(f"Processed frames: {frame_count:,}")
print(f"Analysed duration: {analysed_duration:.2f} s")

print("\nOCCUPANCY STATISTICS")
print("-" * 65)

print(f"Mean occupancy: {mean_occupancy:.2f}")
print(f"Median occupancy: {median_occupancy:.2f}")
print(f"Modal occupancy: {modal_occupancy}")
print(f"Minimum occupancy: {min_occupancy}")
print(f"Maximum occupancy: {max_occupancy}")
print(f"Standard deviation: {std_occupancy:.2f}")
print(f"25th percentile: {p25_occupancy:.2f}")
print(f"75th percentile: {p75_occupancy:.2f}")
print(f"95th percentile: {p95_occupancy:.2f}")

print("\nPEAK OCCUPANCY")
print("-" * 65)

print(f"First peak timestamp: {first_peak_timestamp:.2f} s")
print(f"Last peak timestamp: {last_peak_timestamp:.2f} s")
print(f"Frames at peak: {len(peak_frames)}")
print(f"Total time at peak: {peak_duration:.2f} s")

print("\nACCUMULATED OCCUPANCY")
print("-" * 65)

print(f"Distinct tracking IDs: {total_distinct_ids}")
print(f"Total person-seconds: {total_person_seconds:.2f}")
print(f"Total person-minutes: {total_person_minutes:.2f}")
print(f"Empty duration: {empty_duration:.2f} s")
print(f"Occupied time: {occupied_percentage:.2f}%")

print("\nOCCUPANCY DISTRIBUTION")
print("-" * 65)

print(
    distribution.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}"
    )
)

print("\nVALIDATION CHECKS")
print("-" * 65)

for name, passed in checks.items():
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")

print(f"\nChecks passed: {passed_checks}/{total_checks}")
print(f"Analysis time: {elapsed:.2f} seconds")
print("Figures saved: 4")
print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\n" + "=" * 65)
print("TEMPORAL ANALYSIS COMPLETE")
print("=" * 65)

if SHOW_FIGURES:
    plt.show()
else:
    plt.close("all")