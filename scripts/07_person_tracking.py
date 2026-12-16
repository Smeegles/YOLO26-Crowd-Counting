# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 2026

@author: Kyle D Dattoo

YOLO26 Crowd Analysis Project

Script 07 - Initial Multi-Object People Tracking

Detector: YOLO26n
Tracker: ByteTrack
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from time import perf_counter

import cv2
import torch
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

WINDOW_NAME = "YOLO26 - ByteTrack People Tracking"


# ============================================================
# 3. ENVIRONMENT AND FILE CHECKS
# ============================================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not VIDEO_PATH.is_file():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("\n" + "=" * 60)
print("YOLO26 PEOPLE TRACKING")
print("=" * 60)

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

if source_fps <= 0:
    cap.release()
    raise RuntimeError("Invalid source FPS.")

print("\nVIDEO INFORMATION")
print("-" * 60)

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
# 6. TRACKING VARIABLES
# ============================================================

frame_count = 0

active_ids = set()
all_track_ids = set()

stopped_early = False

print("\nStarting people tracking...")
print("Press Q in the preview window to stop.\n")

torch.cuda.synchronize()
start_time = perf_counter()


# ============================================================
# 7. PROCESS VIDEO
# ============================================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_count += 1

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

        # Only count detections with assigned tracking IDs.

        if boxes is not None and boxes.id is not None:

            track_ids = boxes.id.int().cpu().tolist()

            active_ids.update(track_ids)
            all_track_ids.update(track_ids)

        active_count = len(active_ids)
        cumulative_count = len(all_track_ids)

        # ----------------------------------------------------
        # Display tracking results
        # ----------------------------------------------------

        if SHOW_VIDEO:

            annotated_frame = result.plot()

            preview = cv2.resize(
                annotated_frame,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA
            )

            # Background for statistics

            cv2.rectangle(
                preview,
                (0, 0),
                (display_width, 90),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                preview,
                f"Active tracks: {active_count}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                preview,
                f"Distinct IDs: {cumulative_count}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.putText(
                preview,
                f"Frame: {frame_count}/{total_frames}",
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.imshow(WINDOW_NAME, preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):

                stopped_early = True
                break

        # ----------------------------------------------------
        # Periodic console progress
        # ----------------------------------------------------

        if frame_count % 50 == 0:

            print(
                f"Frame {frame_count:4d}/{total_frames} | "
                f"Active tracks: {active_count:3d} | "
                f"Distinct IDs: {cumulative_count:3d}"
            )


# ============================================================
# 8. CLEANUP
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


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("TRACKING SUMMARY")
print("=" * 60)

print(f"Frames processed:       {frame_count}")
print(f"Processing time:        {elapsed_time:.2f} seconds")
print(f"Processing FPS:         {processing_fps:.2f}")
print(f"Source FPS:             {source_fps:.2f}")
print(f"Final active tracks:    {len(active_ids)}")
print(f"Total distinct IDs:     {len(all_track_ids)}")
print(f"Stopped early:          {stopped_early}")

print("\nTracking IDs observed:")
print(sorted(all_track_ids))

print("\nTracking completed.")
print("=" * 60)
