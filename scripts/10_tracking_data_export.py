# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 2026

@author: Kyle D Dattoo

YOLO26 Crowd Analysis Project

Script 10 - Tracking Data Export

Detector: YOLO26n
Tracker: ByteTrack

Records pedestrian positions, movement trajectories,
pixel displacement, speed and direction.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
import csv
import json
import hashlib
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from uuid import uuid4
import ultralytics
from time import perf_counter
from statistics import mean, median
from math import hypot, atan2, degrees, isclose

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ============================================================
# 2. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

MODEL_PATH = PROJECT_DIR / "yolo26n.pt"
VIDEO_PATH = PROJECT_DIR / "videos" / "people.mp4"

TRACKER = "bytetrack.yaml"

DEVICE = 0
CONFIDENCE = 0.10
IMAGE_SIZE = 640
PRECISION = 32

SHOW_VIDEO = True

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

TRAIL_DURATION_SECONDS = 2.0

# Options: "bottom_center" or "centroid"
POSITION_METHOD = "bottom_center"

WINDOW_NAME = "YOLO26 - Movement Trajectories"


# ============================================================
# 3. ENVIRONMENT AND FILE CHECKS
# ============================================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

if not VIDEO_PATH.is_file():
    raise FileNotFoundError(VIDEO_PATH)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

if POSITION_METHOD not in ("bottom_center", "centroid"):
    raise ValueError("Invalid position method.")

print("\n" + "=" * 70)
print("YOLO26 MOVEMENT TRAJECTORIES")
print("=" * 70)

print(f"Model:           {MODEL_PATH.name}")
print(f"Video:           {VIDEO_PATH.name}")
print(f"Tracker:         {TRACKER}")
print(f"GPU:             {torch.cuda.get_device_name(DEVICE)}")
print(f"Confidence:      {CONFIDENCE}")
print(f"Image size:      {IMAGE_SIZE}")
print(f"Precision:       FP{PRECISION}")
print(f"Position method: {POSITION_METHOD}")
print(f"Trail duration:  {TRAIL_DURATION_SECONDS:.2f} seconds")


# ============================================================
# 4. LOAD MODEL AND VIDEO
# ============================================================

run_started = datetime.now(timezone.utc)
run_id = run_started.strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8]
run_dir = PROJECT_DIR / "outputs" / "tracking" / VIDEO_PATH.stem / run_id
figure_dir = run_dir / "figures"
figure_dir.mkdir(parents=True, exist_ok=False)
model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Could not open video.")

source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
source_fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if source_fps <= 0 or source_width <= 0 or source_height <= 0:
    cap.release()
    raise RuntimeError("Invalid video metadata.")

trail_frames = max(
    1,
    round(TRAIL_DURATION_SECONDS * source_fps)
)

print("\nVIDEO INFORMATION")
print("-" * 70)

print(f"Resolution:      {source_width} x {source_height}")
print(f"Source FPS:      {source_fps:.2f}")
print(f"Frames:          {total_frames}")
print(f"Duration:        {total_frames / source_fps:.2f} seconds")
print(f"Trail intervals: {trail_frames}")


# ============================================================
# 5. PREVIEW DIMENSIONS
# ============================================================

display_scale = min(
    DISPLAY_MAX_WIDTH / source_width,
    DISPLAY_MAX_HEIGHT / source_height,
    1.0
)

display_width = max(1, int(source_width * display_scale))
display_height = max(1, int(source_height * display_scale))

scale_x = display_width / source_width
scale_y = display_height / source_height

print(f"Preview:         {display_width} x {display_height}")


# ============================================================
# 6. TRACKING DATA STRUCTURES
# ============================================================

frame_count = 0

active_ids = set()
all_track_ids = set()

# Complete position history for every tracking ID.
trajectory_history = {}

# Frame-level occupancy statistics.
frame_history = []

stopped_early = False

# Retain the first video frame for our final spatial plots.
background_frame = None


# ============================================================
# 7. CONSISTENT TRACK COLORS
# ============================================================

def get_track_color(track_id):

    # Generate a deterministic hue from the tracking ID.
    hue = (track_id * 47) % 180

    hsv = np.uint8([[[hue, 220, 255]]])

    bgr = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )[0, 0]

    return tuple(int(value) for value in bgr)


def get_plot_color(track_id):

    blue, green, red = get_track_color(track_id)

    return (
        red / 255,
        green / 255,
        blue / 255
    )


# ============================================================
# 8. COORDINATE FUNCTIONS
# ============================================================

def get_positions(bbox):

    x1, y1, x2, y2 = bbox

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    bottom_x = center_x
    bottom_y = y2

    if POSITION_METHOD == "bottom_center":

        position_x = bottom_x
        position_y = bottom_y

    else:

        position_x = center_x
        position_y = center_y

    return (
        center_x,
        center_y,
        bottom_x,
        bottom_y,
        position_x,
        position_y
    )


def preview_point(x, y):

    return (
        int(round(x * scale_x)),
        int(round(y * scale_y))
    )


# ============================================================
# 9. TRAJECTORY UPDATE FUNCTION
# ============================================================

def update_trajectory(
    track_id,
    bbox,
    confidence,
    frame_number,
    timestamp
):

    (
        center_x,
        center_y,
        bottom_x,
        bottom_y,
        position_x,
        position_y
    ) = get_positions(bbox)

    if track_id not in trajectory_history:

        trajectory_history[track_id] = []

    history = trajectory_history[track_id]

    displacement = None
    speed = None
    frame_interval = None
    missing_frames = 0

    if history:

        previous = history[-1]

        frame_interval = (
            frame_number - previous["frame"]
        )

        missing_frames = max(
            0,
            frame_interval - 1
        )

        # Only calculate movement between consecutive
        # video frames. Do not invent movement through gaps.
        if frame_interval == 1:

            displacement = hypot(
                position_x - previous["x"],
                position_y - previous["y"]
            )

            speed = displacement * source_fps

    observation = {
        "track_id": track_id,
        "frame": frame_number,
        "timestamp": timestamp,
        "confidence": confidence,
        "bbox": tuple(bbox),
        "center_x": center_x,
        "center_y": center_y,
        "bottom_x": bottom_x,
        "bottom_y": bottom_y,
        "x": position_x,
        "y": position_y,
        "frame_interval": frame_interval,
        "missing_frames": missing_frames,
        "displacement": displacement,
        "speed": speed
    }

    history.append(observation)

    return observation


# ============================================================
# 10. DRAW MOVEMENT TRAILS
# ============================================================

def draw_trajectory(preview, track_id, current_frame):

    history = trajectory_history[track_id]

    color = get_track_color(track_id)

    cutoff = current_frame - trail_frames

    # Search backwards through recent observations only.
    for index in range(len(history) - 1, 0, -1):

        current = history[index]
        previous = history[index - 1]

        if previous["frame"] < cutoff:
            break

        # Never connect points across missing frames.
        if current["frame"] - previous["frame"] != 1:
            continue

        point1 = preview_point(
            previous["x"],
            previous["y"]
        )

        point2 = preview_point(
            current["x"],
            current["y"]
        )

        cv2.line(
            preview,
            point1,
            point2,
            color,
            2,
            cv2.LINE_AA
        )


# ============================================================
# 11. START PROCESSING
# ============================================================

print("\nStarting movement trajectory analysis...")
print("Press Q in the preview window to stop.\n")

torch.cuda.synchronize()
start_time = perf_counter()

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_count += 1

        timestamp = (frame_count - 1) / source_fps

        if background_frame is None:

            background_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

        # ----------------------------------------------------
        # Detect and track people
        # ----------------------------------------------------

        result = model.track(
            source=frame,
            persist=True,
            tracker=TRACKER,
            classes=[0],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            quantize=PRECISION,
            verbose=False
        )[0]

        boxes = result.boxes

        active_ids = set()
        current_observations = []

        # ----------------------------------------------------
        # Extract positions and tracking IDs
        # ----------------------------------------------------

        if boxes is not None and boxes.id is not None:

            track_ids = boxes.id.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            coordinates = boxes.xyxy.cpu().tolist()

            for track_id, confidence, bbox in zip(
                track_ids,
                confidences,
                coordinates
            ):

                if track_id in active_ids:
                    continue

                active_ids.add(track_id)

                observation = update_trajectory(
                    track_id,
                    bbox,
                    confidence,
                    frame_count,
                    timestamp
                )

                current_observations.append(
                    observation
                )

        all_track_ids.update(active_ids)

        frame_history.append({
            "frame": frame_count,
            "timestamp": timestamp,
            "active_tracks": len(active_ids),
            "cumulative_ids": len(all_track_ids)
        })

        # ----------------------------------------------------
        # Display preview
        # ----------------------------------------------------

        if SHOW_VIDEO:

            # Resize before drawing annotations.
            preview = cv2.resize(
                frame,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA
            )

            for observation in current_observations:

                track_id = observation["track_id"]

                color = get_track_color(track_id)

                x1, y1, x2, y2 = observation["bbox"]

                top_left = preview_point(x1, y1)
                bottom_right = preview_point(x2, y2)

                draw_trajectory(
                    preview,
                    track_id,
                    frame_count
                )

                cv2.rectangle(
                    preview,
                    top_left,
                    bottom_right,
                    color,
                    2
                )

                position = preview_point(
                    observation["x"],
                    observation["y"]
                )

                cv2.circle(
                    preview,
                    position,
                    4,
                    color,
                    -1,
                    cv2.LINE_AA
                )

                # Short labels reduce visual clutter.
                label = f"ID {track_id}"

                label_x = max(0, top_left[0])
                label_y = max(15, top_left[1] - 5)

                cv2.putText(
                    preview,
                    label,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA
                )

            # Add a separate statistics panel above
            # the image instead of obscuring the video.
            panel = np.zeros(
                (85, display_width, 3),
                dtype=np.uint8
            )

            overlay_lines = [
                (
                    f"Active tracks: {len(active_ids)}",
                    (0, 255, 0)
                ),
                (
                    f"Distinct IDs: {len(all_track_ids)}",
                    (0, 255, 255)
                ),
                (
                    f"Frame: {frame_count}/{total_frames}",
                    (255, 255, 255)
                )
            ]

            for index, (label, color) in enumerate(
                overlay_lines
            ):

                cv2.putText(
                    panel,
                    label,
                    (10, 20 + index * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    1,
                    cv2.LINE_AA
                )

            combined_preview = np.vstack(
                (panel, preview)
            )

            cv2.imshow(
                WINDOW_NAME,
                combined_preview
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):

                stopped_early = True
                break

        # ----------------------------------------------------
        # Console progress
        # ----------------------------------------------------

        if frame_count % 50 == 0:

            print(
                f"Frame {frame_count:4d}/{total_frames} | "
                f"Active: {len(active_ids):3d} | "
                f"Distinct: {len(all_track_ids):3d}"
            )


# ============================================================
# 12. CLEANUP AND TIMING
# ============================================================

finally:

    cap.release()
    cv2.destroyAllWindows()

torch.cuda.synchronize()

elapsed_time = perf_counter() - start_time

if frame_count == 0:
    raise RuntimeError("No video frames processed.")

processing_fps = frame_count / elapsed_time


# ============================================================
# 13. CALCULATE MOVEMENT STATISTICS
# ============================================================

movement_summary = []

for track_id, history in sorted(
    trajectory_history.items()
):

    first = history[0]
    last = history[-1]

    displacements = [
        row["displacement"]
        for row in history
        if row["displacement"] is not None
    ]

    speeds = [
        row["speed"]
        for row in history
        if row["speed"] is not None
    ]

    missing_frames = sum(
        row["missing_frames"]
        for row in history
    )

    path_length = sum(displacements)

    net_dx = last["x"] - first["x"]
    net_dy = last["y"] - first["y"]

    net_displacement = hypot(net_dx, net_dy)

    # Direction in image coordinates:
    #   0 degrees = right
    #  90 degrees = down
    # 180 degrees = left
    # 270 degrees = up
    direction = (
        degrees(atan2(net_dy, net_dx)) % 360
        if net_displacement > 0
        else None
    )

    # Straightness is undefined for interrupted tracks
    # because the measured path excludes missing intervals.
    straightness = (
        min(1.0, net_displacement / path_length)
        if path_length > 0 and missing_frames == 0
        else None
    )

    movement_summary.append({
        "track_id": track_id,
        "observed_frames": len(history),
        "missing_frames": missing_frames,
        "movement_samples": len(speeds),
        "path_length": path_length,
        "net_displacement": net_displacement,
        "mean_speed": mean(speeds) if speeds else None,
        "median_speed": median(speeds) if speeds else None,
        "max_speed": max(speeds) if speeds else None,
        "direction": direction,
        "straightness": straightness
    })


# ============================================================
# 14. AGGREGATE STATISTICS
# ============================================================

all_speeds = [
    observation["speed"]
    for history in trajectory_history.values()
    for observation in history
    if observation["speed"] is not None
]

total_observations = sum(
    len(history)
    for history in trajectory_history.values()
)

total_path_length = sum(
    row["path_length"]
    for row in movement_summary
)

total_missing_frames = sum(
    row["missing_frames"]
    for row in movement_summary
)

active_counts = [
    row["active_tracks"]
    for row in frame_history
]


# ============================================================
# 15. PRINT PROCESSING SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PROCESSING SUMMARY")
print("=" * 70)

print(f"Frames processed:       {frame_count}")
print(f"Processing time:        {elapsed_time:.2f} seconds")
print(f"Processing FPS:         {processing_fps:.2f}")
print(f"Source FPS:             {source_fps:.2f}")

print(
    f"Real-time rate:         "
    f"{processing_fps / source_fps * 100:.2f}%"
)

print(f"Stopped early:          {stopped_early}")


# ============================================================
# 16. PRINT MOVEMENT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MOVEMENT SUMMARY")
print("=" * 70)

print(f"Distinct IDs:           {len(all_track_ids)}")
print(f"Position observations:  {total_observations}")
print(f"Valid movement samples: {len(all_speeds)}")
print(f"Missing track-frames:   {total_missing_frames}")
print(f"Average active tracks:  {mean(active_counts):.2f}")
print(f"Total path length:      {total_path_length:.2f} px")

if all_speeds:

    print(
        f"Mean pixel speed:       "
        f"{mean(all_speeds):.2f} px/s"
    )

    print(
        f"Median pixel speed:     "
        f"{median(all_speeds):.2f} px/s"
    )

    print(
        f"Maximum pixel speed:    "
        f"{max(all_speeds):.2f} px/s"
    )

    print(
        f"P95 pixel speed:        "
        f"{np.percentile(all_speeds, 95):.2f} px/s"
    )


# ============================================================
# 17. INDIVIDUAL MOVEMENT STATISTICS
# ============================================================

def format_value(value, decimals=2):

    if value is None:
        return "N/A"

    return f"{value:.{decimals}f}"


print("\n" + "=" * 115)
print("INDIVIDUAL MOVEMENT STATISTICS")
print("=" * 115)

print(
    f"{'ID':>4} "
    f"{'Seen':>6} "
    f"{'Missed':>7} "
    f"{'Samples':>8} "
    f"{'Path(px)':>11} "
    f"{'Net(px)':>11} "
    f"{'Mean(px/s)':>12} "
    f"{'Max(px/s)':>11} "
    f"{'Dir(deg)':>10} "
    f"{'Straight':>9}"
)

print("-" * 115)

for row in movement_summary:

    print(
        f"{row['track_id']:>4} "
        f"{row['observed_frames']:>6} "
        f"{row['missing_frames']:>7} "
        f"{row['movement_samples']:>8} "
        f"{row['path_length']:>11.2f} "
        f"{row['net_displacement']:>11.2f} "
        f"{format_value(row['mean_speed']):>12} "
        f"{format_value(row['max_speed']):>11} "
        f"{format_value(row['direction']):>10} "
        f"{format_value(row['straightness'], 3):>9}"
    )


# ============================================================
# 18. INTERNAL CONSISTENCY CHECKS
# ============================================================

expected_movement_samples = sum(
    sum(
        current["frame"] - previous["frame"] == 1
        for previous, current in zip(
            history,
            history[1:]
        )
    )
    for history in trajectory_history.values()
)

checks = {
    "Frame history length":
        len(frame_history) == frame_count,

    "Distinct ID consistency":
        len(trajectory_history) == len(all_track_ids),

    "Observation count consistency":
        total_observations == sum(active_counts),

    "Movement sample consistency":
        len(all_speeds) == expected_movement_samples,

    "Chronological trajectory order":
        all(
            current["frame"] > previous["frame"]
            for history in trajectory_history.values()
            for previous, current in zip(
                history,
                history[1:]
            )
        ),

    "Position bounds":
        all(
            0 <= row["x"] <= source_width
            and 0 <= row["y"] <= source_height
            for history in trajectory_history.values()
            for row in history
        ),

    "No movement across gaps":
        all(
            row["speed"] is None
            for history in trajectory_history.values()
            for row in history
            if row["missing_frames"] > 0
        ),

    "Non-negative speeds":
        all(speed >= 0 for speed in all_speeds),

    "Path length consistency":
        all(
            row["net_displacement"] <= row["path_length"]
            or isclose(
                row["net_displacement"],
                row["path_length"],
                rel_tol=1e-9,
                abs_tol=1e-6
            )
            for row in movement_summary
            if row["missing_frames"] == 0
        ),

    "Straightness range":
        all(
            0 <= row["straightness"] <= 1
            for row in movement_summary
            if row["straightness"] is not None
        )
}

print("\n" + "=" * 70)
print("DATA CONSISTENCY CHECKS")
print("=" * 70)

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name:<38} {status}")

print(
    f"\nChecks passed: "
    f"{sum(checks.values())}/{len(checks)}"
)


# ============================================================
# 19. SPLIT TRAJECTORIES AT OBSERVATION GAPS
# ============================================================

def split_trajectory(history):

    if not history:
        return []

    segments = [[history[0]]]

    for previous, current in zip(
        history,
        history[1:]
    ):

        if current["frame"] - previous["frame"] > 1:

            segments.append([current])

        else:

            segments[-1].append(current)

    return segments


# ============================================================
# 20. GRAPH 1 - SPATIAL MOVEMENT TRAJECTORIES
# ============================================================

if trajectory_history:

    plt.figure(figsize=(9, 12))

    plt.imshow(
        background_frame,
        alpha=0.35
    )

    for track_id, history in sorted(
        trajectory_history.items()
    ):

        color = get_plot_color(track_id)

        for segment in split_trajectory(history):

            xs = [row["x"] for row in segment]
            ys = [row["y"] for row in segment]

            plt.plot(
                xs,
                ys,
                color=color,
                linewidth=1.5
            )

        first = history[0]
        last = history[-1]

        # Circle marks first observed position.
        plt.scatter(
            first["x"],
            first["y"],
            color=color,
            marker="o",
            s=25
        )

        # X marks last observed position.
        plt.scatter(
            last["x"],
            last["y"],
            color=color,
            marker="x",
            s=40
        )

        plt.text(
            last["x"],
            last["y"],
            str(track_id),
            color=color,
            fontsize=8,
            fontweight="bold"
        )

    plt.xlim(0, source_width)
    plt.ylim(source_height, 0)

    plt.xlabel("X position (pixels)")
    plt.ylabel("Y position (pixels)")

    plt.title(
        "YOLO26n + ByteTrack - Movement Trajectories\n"
        "Circle = Start | X = End"
    )

    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.savefig(figure_dir / "movement_trajectories.png", dpi=150, bbox_inches="tight")


# ============================================================
# 21. GRAPH 2 - PATH LENGTH BY TRACK
# ============================================================

if movement_summary:

    ids = [
        str(row["track_id"])
        for row in movement_summary
    ]

    path_lengths = [
        row["path_length"]
        for row in movement_summary
    ]

    colors = [
        get_plot_color(row["track_id"])
        for row in movement_summary
    ]

    plt.figure(figsize=(12, 5))

    plt.bar(
        ids,
        path_lengths,
        color=colors
    )

    plt.xlabel("Tracking ID")
    plt.ylabel("Observed path length (pixels)")
    plt.title("Individual Track Path Lengths")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_dir / "track_path_lengths.png", dpi=150, bbox_inches="tight")


# ============================================================
# 22. GRAPH 3 - MEAN PIXEL SPEED BY TRACK
# ============================================================

valid_speed_tracks = [
    row
    for row in movement_summary
    if row["mean_speed"] is not None
]

if valid_speed_tracks:

    plt.figure(figsize=(12, 5))

    plt.bar(
        [
            str(row["track_id"])
            for row in valid_speed_tracks
        ],
        [
            row["mean_speed"]
            for row in valid_speed_tracks
        ],
        color=[
            get_plot_color(row["track_id"])
            for row in valid_speed_tracks
        ]
    )

    plt.xlabel("Tracking ID")
    plt.ylabel("Mean pixel speed (px/s)")
    plt.title("Individual Track Mean Pixel Speeds")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_dir / "track_mean_speeds.png", dpi=150, bbox_inches="tight")


# ============================================================
# 23. GRAPH 4 - PIXEL SPEED DISTRIBUTION
# ============================================================

if all_speeds:

    plt.figure(figsize=(10, 5))

    plt.hist(
        all_speeds,
        bins=40,
        edgecolor="black",
        alpha=0.75
    )

    plt.axvline(
        mean(all_speeds),
        color="red",
        linestyle="--",
        label=f"Mean: {mean(all_speeds):.2f} px/s"
    )

    plt.axvline(
        median(all_speeds),
        color="green",
        linestyle="--",
        label=f"Median: {median(all_speeds):.2f} px/s"
    )

    plt.xlabel("Pixel speed (px/s)")
    plt.ylabel("Movement samples")
    plt.title("Distribution of Consecutive-Frame Pixel Speeds")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_dir / "speed_distribution.png", dpi=150, bbox_inches="tight")


# ============================================================
# 24. EXPORT DATA AND RUN METADATA (outside processing timer)
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(name, fields, rows):
    path = run_dir / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


tracker_path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / TRACKER
config = {
    "run_id": run_id, "started_utc": run_started.isoformat(),
    "model": MODEL_PATH.name, "training_type": "pretrained",
    "model_sha256": sha256_file(MODEL_PATH),
    "video": VIDEO_PATH.name, "video_sha256": sha256_file(VIDEO_PATH),
    "tracker": TRACKER, "tracker_yaml": tracker_path.read_text(encoding="utf-8"),
    "device": f"cuda:{DEVICE}", "gpu": torch.cuda.get_device_name(DEVICE),
    "confidence": CONFIDENCE, "image_size": IMAGE_SIZE,
    "requested_precision_bits": PRECISION, "classes": [0],
    "position_method": POSITION_METHOD, "show_video": SHOW_VIDEO,
    "preview_width": display_width, "preview_height": display_height,
    "trail_duration_seconds": TRAIL_DURATION_SECONDS,
    "source_fps": source_fps, "source_width": source_width,
    "source_height": source_height, "source_frames": total_frames,
    "python": sys.version, "os": platform.platform(),
    "cpu": platform.processor(), "torch": str(torch.__version__),
    "cuda_runtime": torch.version.cuda, "ultralytics": ultralytics.__version__,
    "opencv": cv2.__version__, "numpy": np.__version__,
    "lap": version("lap"), "matplotlib": version("matplotlib"),
    "script_sha256": sha256_file(Path(__file__)),
    "checks": {name: bool(passed) for name, passed in checks.items()},
    "timing_scope": "Video processing loop and cleanup; excludes model construction, plots and exports; includes first inference and preview",
    "boundary_tolerance_px": 1.0,
}

processing = {
    "frames_processed": frame_count, "processing_time_s": elapsed_time,
    "processing_fps": processing_fps, "source_fps": source_fps,
    "real_time_rate_pct": processing_fps / source_fps * 100,
    "stopped_early": stopped_early,
    "matches_reported_frame_count": frame_count == total_frames,
    "average_active_tracks": mean(active_counts),
    "median_active_tracks": median(active_counts),
    "min_active_tracks": min(active_counts), "max_active_tracks": max(active_counts),
    "final_active_tracks": active_counts[-1], "distinct_ids": len(all_track_ids),
    "position_observations": total_observations, "movement_samples": len(all_speeds),
    "missing_track_frames": total_missing_frames, "total_path_length_px": total_path_length,
    "mean_speed_px_s": mean(all_speeds) if all_speeds else None,
    "median_speed_px_s": median(all_speeds) if all_speeds else None,
    "max_speed_px_s": max(all_speeds) if all_speeds else None,
    "p95_speed_px_s": float(np.percentile(all_speeds, 95)) if all_speeds else None,
}

frames = [{"frame_index": r["frame"], "timestamp_s": r["timestamp"],
           "active_tracks": r["active_tracks"], "cumulative_ids": r["cumulative_ids"]}
          for r in frame_history]
obs_fields = ["frame_index", "timestamp_s", "track_id", "confidence", "x1", "y1", "x2", "y2",
              "center_x", "center_y", "bottom_x", "bottom_y", "position_x", "position_y",
              "boundary_clipped", "frame_interval", "missing_frames", "displacement_px", "speed_px_s"]
observations = []
track_rows = []
for track_id, history in sorted(trajectory_history.items()):
    first, last = history[0], history[-1]
    span = last["frame"] - first["frame"] + 1
    gaps = [r["missing_frames"] for r in history if r["missing_frames"] > 0]
    boundary_count = 0
    for r in history:
        x1, y1, x2, y2 = r["bbox"]
        boundary = x1 <= 1 or y1 <= 1 or x2 >= source_width - 1 or y2 >= source_height - 1
        boundary_count += int(boundary)
        observations.append(dict(zip(obs_fields, [r["frame"], r["timestamp"], track_id,
            r["confidence"], x1, y1, x2, y2, r["center_x"], r["center_y"], r["bottom_x"],
            r["bottom_y"], r["x"], r["y"], boundary, r["frame_interval"], r["missing_frames"],
            r["displacement"], r["speed"]])))
    track_rows.append({"track_id": track_id, "first_frame": first["frame"], "last_frame": last["frame"],
        "observed_frames": len(history), "missing_frames": sum(gaps), "gap_count": len(gaps),
        "max_gap_frames": max(gaps, default=0), "lifespan_s": span / source_fps,
        "continuity_pct": 100 * len(history) / span,
        "mean_confidence": mean(r["confidence"] for r in history),
        "boundary_observations": boundary_count})
observations.sort(key=lambda r: (r["frame_index"], r["track_id"]))
track_fields = ["track_id", "first_frame", "last_frame", "observed_frames", "missing_frames",
                "gap_count", "max_gap_frames", "lifespan_s", "continuity_pct", "mean_confidence", "boundary_observations"]
movement_names = {"path_length": "path_length_px", "net_displacement": "net_displacement_px",
                  "mean_speed": "mean_speed_px_s", "median_speed": "median_speed_px_s",
                  "max_speed": "max_speed_px_s", "direction": "direction_deg"}
movement_rows = [{movement_names.get(k, k): v for k, v in r.items()} for r in movement_summary]
movement_fields = ["track_id", "observed_frames", "missing_frames", "movement_samples", "path_length_px",
                   "net_displacement_px", "mean_speed_px_s", "median_speed_px_s", "max_speed_px_s", "direction_deg", "straightness"]
exports = [
    ("processing_summary.csv", list(processing), [processing]),
    ("frame_occupancy.csv", ["frame_index", "timestamp_s", "active_tracks", "cumulative_ids"], frames),
    ("track_observations.csv", obs_fields, observations),
    ("track_summary.csv", track_fields, track_rows),
    ("movement_summary.csv", movement_fields, movement_rows),
]
print("\nDATA EXPORT")
print("-" * 70)
export_checks = {}
for name, fields, rows in exports:
    path = write_csv(name, fields, rows)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        passed = reader.fieldnames == fields and sum(1 for _ in reader) == len(rows)
    export_checks[name] = passed
    print(f"{name:<28} {len(rows):>6} rows | {'PASS' if passed else 'FAIL'}")
config["export_checks"] = export_checks
config["boundary_observations"] = sum(r["boundary_observations"] for r in track_rows)
config["completed_utc"] = datetime.now(timezone.utc).isoformat()
with (run_dir / "run_configuration.json").open("w", encoding="utf-8") as handle:
    json.dump(config, handle, indent=4, allow_nan=False)
print(f"Boundary-touching observations: {config['boundary_observations']}")
print(f"Figures saved: {len(list(figure_dir.glob('*.png')))}")
print(f"Output directory: {run_dir}")
if not all(checks.values()) or not all(export_checks.values()):
    print("WARNING: One or more consistency checks failed; inspect before using results.")

# ============================================================
# 25. FINISH
# ============================================================

print("\n" + "=" * 70)
print("TRACKING DATA EXPORT COMPLETED")
print("=" * 70)

plt.show()

