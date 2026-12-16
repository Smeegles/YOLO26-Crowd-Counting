# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 2026

@author: Kyle D Dattoo
YOLO26 Crowd Analysis Project

Script 08 - Detailed Tracking Diagnostics

Detector: YOLO26n
Tracker: ByteTrack

Records frame-level occupancy and individual track statistics.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from time import perf_counter
from statistics import mean, median

import cv2
import torch
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ============================================================
# 2. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

MODEL_PATH = PROJECT_DIR / "yolo26n.pt"
VIDEO_PATH = PROJECT_DIR / "videos" / "people2.mp4"

TRACKER = "bytetrack.yaml"

DEVICE = 0
CONFIDENCE = 0.10
IMAGE_SIZE = 640
PRECISION = 32

SHOW_VIDEO = True

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

SHORT_TRACK_THRESHOLD = 5

WINDOW_NAME = "YOLO26 - Tracking Diagnostics"


# ============================================================
# 3. ENVIRONMENT AND FILE CHECKS
# ============================================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not VIDEO_PATH.is_file():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("\n" + "=" * 70)
print("YOLO26 TRACKING DIAGNOSTICS")
print("=" * 70)

print(f"Model:       {MODEL_PATH.name}")
print(f"Video:       {VIDEO_PATH.name}")
print(f"Tracker:     {TRACKER}")
print(f"GPU:         {torch.cuda.get_device_name(DEVICE)}")
print(f"Confidence:  {CONFIDENCE}")
print(f"Image size:  {IMAGE_SIZE}")
print(f"Precision:   FP{PRECISION}")


# ============================================================
# 4. LOAD MODEL AND VIDEO
# ============================================================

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

print("\nVIDEO INFORMATION")
print("-" * 70)

print(f"Resolution:  {source_width} x {source_height}")
print(f"Source FPS:  {source_fps:.2f}")
print(f"Frames:      {total_frames}")
print(f"Duration:    {total_frames / source_fps:.2f} seconds")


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

print(f"Preview:     {display_width} x {display_height}")


# ============================================================
# 6. TRACKING DATA STRUCTURES
# ============================================================

frame_count = 0

active_ids = set()
all_track_ids = set()

# Individual track statistics, indexed by tracking ID.
track_history = {}

# Frame-by-frame occupancy statistics.
frame_history = []

stopped_early = False


# ============================================================
# 7. TRACK HISTORY UPDATE FUNCTION
# ============================================================

def update_track_history(track_id, confidence, frame_number):

    # First observation of this tracking ID.
    if track_id not in track_history:

        track_history[track_id] = {
            "first_frame": frame_number,
            "last_frame": frame_number,
            "observed_frames": 1,
            "missing_frames": 0,
            "gap_events": 0,
            "longest_gap": 0,
            "confidence_sum": confidence,
            "min_confidence": confidence,
            "max_confidence": confidence
        }

        return

    # Retrieve the existing tracking history.
    history = track_history[track_id]

    # Number of missing frames since the last observation.
    gap = frame_number - history["last_frame"] - 1

    # Record an interruption followed by recovery.
    if gap > 0:

        history["missing_frames"] += gap
        history["gap_events"] += 1

        history["longest_gap"] = max(
            history["longest_gap"],
            gap
        )

    # Update observation statistics.
    history["last_frame"] = frame_number
    history["observed_frames"] += 1

    # Update confidence statistics.
    history["confidence_sum"] += confidence

    history["min_confidence"] = min(
        history["min_confidence"],
        confidence
    )

    history["max_confidence"] = max(
        history["max_confidence"],
        confidence
    )


# ============================================================
# 8. START PROCESSING
# ============================================================

print("\nStarting tracking diagnostics...")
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

        new_ids_this_frame = 0
        recovered_ids_this_frame = 0

        # ----------------------------------------------------
        # Extract tracking IDs and confidence scores
        # ----------------------------------------------------

        if boxes is not None and boxes.id is not None:

            track_ids = boxes.id.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()

            for track_id, confidence in zip(
                track_ids,
                confidences
            ):

                # Prevent duplicate observations of the same
                # tracking ID within one frame.
                if track_id in active_ids:
                    continue

                active_ids.add(track_id)

                # Check whether this is a new tracking ID.
                if track_id not in track_history:

                    new_ids_this_frame += 1

                else:

                    previous_frame = track_history[
                        track_id
                    ]["last_frame"]

                    if frame_count - previous_frame > 1:

                        recovered_ids_this_frame += 1

                update_track_history(
                    track_id,
                    confidence,
                    frame_count
                )

        all_track_ids.update(active_ids)

        active_count = len(active_ids)
        cumulative_count = len(all_track_ids)

        # ----------------------------------------------------
        # Record frame-level statistics
        # ----------------------------------------------------

        frame_history.append({
            "frame": frame_count,
            "timestamp": timestamp,
            "active_tracks": active_count,
            "cumulative_ids": cumulative_count,
            "new_ids": new_ids_this_frame,
            "recovered_ids": recovered_ids_this_frame
        })

        # ----------------------------------------------------
        # Display tracking preview
        # ----------------------------------------------------

        if SHOW_VIDEO:

            annotated_frame = result.plot()

            preview = cv2.resize(
                annotated_frame,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA
            )

            cv2.rectangle(
                preview,
                (0, 0),
                (display_width, 115),
                (0, 0, 0),
                -1
            )

            overlay_lines = [
                (
                    f"Active tracks: {active_count}",
                    (0, 255, 0)
                ),
                (
                    f"Distinct IDs: {cumulative_count}",
                    (0, 255, 255)
                ),
                (
                    f"New: {new_ids_this_frame} | "
                    f"Recovered: {recovered_ids_this_frame}",
                    (255, 255, 255)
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
                    preview,
                    label,
                    (10, 23 + index * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    1,
                    cv2.LINE_AA
                )

            cv2.imshow(WINDOW_NAME, preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):

                stopped_early = True
                break

        # ----------------------------------------------------
        # Console progress
        # ----------------------------------------------------

        if frame_count % 50 == 0:

            print(
                f"Frame {frame_count:4d}/{total_frames} | "
                f"Active: {active_count:3d} | "
                f"Distinct: {cumulative_count:3d} | "
                f"New: {new_ids_this_frame:2d} | "
                f"Recovered: {recovered_ids_this_frame:2d}"
            )


# ============================================================
# 9. CLEANUP AND PROCESSING TIME
# ============================================================

finally:

    cap.release()
    cv2.destroyAllWindows()

torch.cuda.synchronize()

elapsed_time = perf_counter() - start_time

processing_fps = (
    frame_count / elapsed_time
    if elapsed_time > 0 else 0
)

if frame_count == 0:
    raise RuntimeError("No video frames were processed.")


# ============================================================
# 10. CALCULATE INDIVIDUAL TRACK STATISTICS
# ============================================================

track_summary = []

for track_id, history in sorted(track_history.items()):

    first_frame = history["first_frame"]
    last_frame = history["last_frame"]

    observed_frames = history["observed_frames"]

    lifespan_frames = last_frame - first_frame + 1

    lifespan_seconds = lifespan_frames / source_fps

    observed_seconds = observed_frames / source_fps

    continuity = (
        observed_frames / lifespan_frames * 100
    )

    mean_confidence = (
        history["confidence_sum"] / observed_frames
    )

    track_summary.append({
        "track_id": track_id,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "lifespan_frames": lifespan_frames,
        "lifespan_seconds": lifespan_seconds,
        "observed_frames": observed_frames,
        "observed_seconds": observed_seconds,
        "missing_frames": history["missing_frames"],
        "gap_events": history["gap_events"],
        "longest_gap": history["longest_gap"],
        "continuity": continuity,
        "mean_confidence": mean_confidence,
        "min_confidence": history["min_confidence"],
        "max_confidence": history["max_confidence"]
    })


# ============================================================
# 11. AGGREGATE TRACKING STATISTICS
# ============================================================

active_counts = [
    row["active_tracks"]
    for row in frame_history
]

total_gap_events = sum(
    row["gap_events"]
    for row in track_summary
)

total_missing_frames = sum(
    row["missing_frames"]
    for row in track_summary
)

tracks_with_gaps = sum(
    row["gap_events"] > 0
    for row in track_summary
)

short_lived_tracks = sum(
    row["observed_frames"] < SHORT_TRACK_THRESHOLD
    for row in track_summary
)

continuous_tracks = sum(
    row["missing_frames"] == 0
    for row in track_summary
)

total_observed_frames = sum(
    row["observed_frames"]
    for row in track_summary
)

total_lifespan_frames = sum(
    row["lifespan_frames"]
    for row in track_summary
)

average_continuity = (
    mean(row["continuity"] for row in track_summary)
    if track_summary else 0
)

weighted_continuity = (
    total_observed_frames / total_lifespan_frames * 100
    if total_lifespan_frames else 0
)

average_lifespan = (
    mean(row["lifespan_seconds"] for row in track_summary)
    if track_summary else 0
)

median_lifespan = (
    median(row["lifespan_seconds"] for row in track_summary)
    if track_summary else 0
)

longest_lifespan = max(
    (row["lifespan_seconds"] for row in track_summary),
    default=0
)

longest_gap = max(
    (row["longest_gap"] for row in track_summary),
    default=0
)


# ============================================================
# 12. PRINT PROCESSING SUMMARY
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
# 13. PRINT OCCUPANCY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("OCCUPANCY SUMMARY")
print("=" * 70)

print(f"Average active tracks:  {mean(active_counts):.2f}")
print(f"Median active tracks:   {median(active_counts):.2f}")
print(f"Minimum active tracks:  {min(active_counts)}")
print(f"Maximum active tracks:  {max(active_counts)}")
print(f"Final active tracks:    {len(active_ids)}")
print(f"Total distinct IDs:     {len(all_track_ids)}")


# ============================================================
# 14. PRINT TRACKING DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("TRACKING DIAGNOSTICS")
print("=" * 70)

print(f"Continuous tracks:      {continuous_tracks}")
print(f"Tracks with gaps:       {tracks_with_gaps}")
print(f"Total recovery events:  {total_gap_events}")
print(f"Total missing frames:   {total_missing_frames}")
print(f"Longest gap:            {longest_gap} frames")

print(
    f"Longest gap duration:   "
    f"{longest_gap / source_fps:.2f} seconds"
)

print(f"Short-lived tracks:     {short_lived_tracks}")
print(f"Average track lifespan: {average_lifespan:.2f} seconds")
print(f"Median track lifespan:  {median_lifespan:.2f} seconds")
print(f"Longest track lifespan: {longest_lifespan:.2f} seconds")
print(f"Mean track continuity:  {average_continuity:.2f}%")
print(f"Weighted continuity:    {weighted_continuity:.2f}%")


# ============================================================
# 15. PRINT INDIVIDUAL TRACK STATISTICS
# ============================================================

print("\n" + "=" * 100)
print("INDIVIDUAL TRACK STATISTICS")
print("=" * 100)

print(
    f"{'ID':>4} "
    f"{'First':>6} "
    f"{'Last':>6} "
    f"{'Seen':>6} "
    f"{'Missed':>7} "
    f"{'Gaps':>5} "
    f"{'MaxGap':>7} "
    f"{'Life(s)':>8} "
    f"{'Cont(%)':>8} "
    f"{'MeanConf':>9}"
)

print("-" * 100)

for row in track_summary:

    print(
        f"{row['track_id']:>4} "
        f"{row['first_frame']:>6} "
        f"{row['last_frame']:>6} "
        f"{row['observed_frames']:>6} "
        f"{row['missing_frames']:>7} "
        f"{row['gap_events']:>5} "
        f"{row['longest_gap']:>7} "
        f"{row['lifespan_seconds']:>8.2f} "
        f"{row['continuity']:>8.2f} "
        f"{row['mean_confidence']:>9.3f}"
    )


# ============================================================
# 16. VERIFY INTERNAL DATA CONSISTENCY
# ============================================================

print("\n" + "=" * 70)
print("DATA CONSISTENCY CHECKS")
print("=" * 70)

checks = {
    "Frame history length":
        len(frame_history) == frame_count,

    "Distinct ID consistency":
        len(track_history) == len(all_track_ids),

    "Track lifespan consistency":
        all(
            row["observed_frames"] + row["missing_frames"]
            == row["lifespan_frames"]
            for row in track_summary
        ),

    "Total observation consistency":
        total_observed_frames == sum(active_counts),

    "Recovery event consistency":
        total_gap_events == sum(
            row["recovered_ids"]
            for row in frame_history
        ),

    "New ID consistency":
        len(all_track_ids) == sum(
            row["new_ids"]
            for row in frame_history
        ),

    "Cumulative count monotonicity":
        all(
            frame_history[i]["cumulative_ids"]
            >= frame_history[i - 1]["cumulative_ids"]
            for i in range(1, len(frame_history))
        ),

    "Continuity range":
        all(
            0 < row["continuity"] <= 100
            for row in track_summary
        )
}

for check_name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{check_name:<35} {status}")

print(
    f"\nChecks passed: "
    f"{sum(checks.values())}/{len(checks)}"
)


# ============================================================
# 17. GRAPH: OCCUPANCY OVER TIME
# ============================================================

timestamps = [
    row["timestamp"]
    for row in frame_history
]

cumulative_counts = [
    row["cumulative_ids"]
    for row in frame_history
]

plt.figure(figsize=(12, 5))

plt.plot(
    timestamps,
    active_counts,
    label="Active tracks",
    linewidth=1.5
)

plt.plot(
    timestamps,
    cumulative_counts,
    label="Cumulative distinct IDs",
    linewidth=1.5
)

plt.xlabel("Video time (seconds)")
plt.ylabel("Tracking count")
plt.title("YOLO26n + ByteTrack - Occupancy Over Time")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


# ============================================================
# 18. GRAPH: INDIVIDUAL TRACK CONTINUITY
# ============================================================

if track_summary:

    ids = [
        str(row["track_id"])
        for row in track_summary
    ]

    continuity_values = [
        row["continuity"]
        for row in track_summary
    ]

    colors = [
        "seagreen" if value == 100 else "darkorange"
        for value in continuity_values
    ]

    plt.figure(figsize=(12, 5))

    plt.bar(
        ids,
        continuity_values,
        color=colors
    )

    plt.xlabel("Tracking ID")
    plt.ylabel("Track continuity (%)")
    plt.title("Individual Track Continuity")

    plt.ylim(0, 105)
    plt.axhline(100, linestyle="--", color="gray")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()


# ============================================================
# 19. GRAPH: TRACK LIFESPANS
# ============================================================

if track_summary:

    plt.figure(
        figsize=(12, max(5, len(track_summary) * 0.28))
    )

    for index, row in enumerate(track_summary):

        start_seconds = (
            row["first_frame"] - 1
        ) / source_fps

        plt.barh(
            index,
            row["lifespan_seconds"],
            left=start_seconds,
            color=(
                "seagreen"
                if row["missing_frames"] == 0
                else "darkorange"
            )
        )

    plt.yticks(
        range(len(track_summary)),
        [str(row["track_id"]) for row in track_summary]
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Video time (seconds)")
    plt.ylabel("Tracking ID")
    plt.title("Tracking ID Lifespans")

    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()


# ============================================================
# 20. FINISH
# ============================================================

print("\n" + "=" * 70)
print("TRACKING DIAGNOSTICS COMPLETED")
print("=" * 70)

plt.show()
