# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 2026

@author: Kyle D Dattoo
"""

from pathlib import Path
from ultralytics import YOLO
import cv2
import torch
import csv
import time
import statistics
import matplotlib.pyplot as plt

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

MODEL_PATH = PROJECT_DIR / "yolo26n.pt"
VIDEO_PATH = PROJECT_DIR / "videos" / "people2.mp4"

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "video_counting"
    / VIDEO_PATH.stem
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "people_detected.mp4"
OUTPUT_CSV = OUTPUT_DIR / "people_counts.csv"
OUTPUT_PLOT = OUTPUT_DIR / "people_counts.png"

CONFIDENCE = 0.25
IMAGE_SIZE = 640
PRECISION = 32

SHOW_VIDEO = True

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

# ==================================================
# 2. VERIFY INPUT AND LOAD MODEL
# ==================================================

if not VIDEO_PATH.is_file():
    raise FileNotFoundError(VIDEO_PATH)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

model = YOLO(str(MODEL_PATH))

print("GPU:", torch.cuda.get_device_name(0))

# ==================================================
# 3. OPEN INPUT VIDEO
# ==================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

source_fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if source_fps <= 0 or width <= 0 or height <= 0:
    cap.release()
    raise RuntimeError("Invalid video metadata.")

duration = total_frames / source_fps

print("\n" + "=" * 50)
print("INPUT VIDEO INFORMATION")
print("=" * 50)

print(f"Resolution: {width} x {height}")
print(f"Source FPS: {source_fps:.2f}")
print(f"Total frames: {total_frames}")
print(f"Duration: {duration:.2f} seconds")

# ==================================================
# 4. CREATE OUTPUT VIDEO WRITER
# ==================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    fourcc,
    source_fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    writer.release()
    raise RuntimeError("Could not create output video.")

# ==================================================
# 5. INITIALIZE DATA COLLECTION
# ==================================================

frame_number = 0
timestamps = []
person_counts = []
processing_times = []

start_time = time.perf_counter()

# ==================================================
# 6. PROCESS VIDEO FRAME BY FRAME
# ==================================================

try:

    while True:

        frame_start = time.perf_counter()

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        timestamp = (frame_number - 1) / source_fps

        # Perform person detection
        result = model.predict(
            source=frame,
            device=0,
            classes=[0],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            quantize=PRECISION,
            verbose=False
        )[0]

        # Count people
        person_count = len(result.boxes)

        timestamps.append(timestamp)
        person_counts.append(person_count)

        # Draw bounding boxes
        annotated_frame = result.plot()

        # Add information overlay
        cv2.rectangle(
            annotated_frame,
            (10, 10),
            (350, 110),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            annotated_frame,
            f"People: {person_count}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Time: {timestamp:.2f} s",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Save annotated frame
        writer.write(annotated_frame)

        # Display live video
        if SHOW_VIDEO:
        
            frame_height, frame_width = annotated_frame.shape[:2]
        
            # Calculate scaling while preserving aspect ratio
            scale = min(
                DISPLAY_MAX_WIDTH / frame_width,
                DISPLAY_MAX_HEIGHT / frame_height,
                1.0
            )
        
            display_width = max(1, int(frame_width * scale))
            display_height = max(1, int(frame_height * scale))
        
            # Resize only the preview
            display_frame = cv2.resize(
                annotated_frame,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA
            )
        
            cv2.imshow(
                "YOLO26 - People Counting",
                display_frame
            )
        
            key = cv2.waitKey(1) & 0xFF
        
        else:
            key = -1

        # Measure complete frame processing time
        torch.cuda.synchronize()

        frame_time = time.perf_counter() - frame_start

        processing_times.append(frame_time)

        # Print progress once per approximately 1 second
        if frame_number % max(1, round(source_fps)) == 0:

            print(
                f"Frame {frame_number}/{total_frames} | "
                f"Time: {timestamp:.2f}s | "
                f"People: {person_count}"
            )

        # Press Q to stop processing
        if key == ord("q"):
            print("\nProcessing stopped by user.")
            break

finally:

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

elapsed_time = time.perf_counter() - start_time

if not person_counts:
    raise RuntimeError("No video frames were processed.")

# ==================================================
# 7. CALCULATE SUMMARY STATISTICS
# ==================================================

average_count = statistics.mean(person_counts)

minimum_count = min(person_counts)
maximum_count = max(person_counts)

actual_fps = frame_number / elapsed_time

average_frame_ms = (
    statistics.mean(processing_times) * 1000
)

# ==================================================
# 8. SAVE FRAME-BY-FRAME DATA
# ==================================================

with open(OUTPUT_CSV, "w", newline="") as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "frame",
        "timestamp_seconds",
        "people_count",
        "processing_time_ms"
    ])

    for i in range(frame_number):

        csv_writer.writerow([
            i + 1,
            round(timestamps[i], 4),
            person_counts[i],
            round(processing_times[i] * 1000, 3)
        ])

# ==================================================
# 9. PRINT FINAL RESULTS
# ==================================================

print("\n" + "=" * 50)
print("VIDEO PEOPLE COUNTING RESULTS")
print("=" * 50)

print(f"Frames processed: {frame_number}")
print(f"Processing duration: {elapsed_time:.2f} s")

print(f"Average people count: {average_count:.2f}")
print(f"Minimum people count: {minimum_count}")
print(f"Maximum people count: {maximum_count}")

print(f"Average frame time: {average_frame_ms:.2f} ms")
print(f"Actual processing FPS: {actual_fps:.2f}")

print(f"\nVideo saved to: {OUTPUT_VIDEO}")
print(f"CSV saved to: {OUTPUT_CSV}")

# ==================================================
# 10. PLOT PEOPLE COUNT OVER TIME
# ==================================================

plt.figure(figsize=(12, 5))

plt.plot(
    timestamps,
    person_counts,
    label="Detected people"
)

plt.axhline(
    average_count,
    linestyle="--",
    label=f"Average: {average_count:.2f}"
)

plt.title("YOLO26 - People Count Over Time")
plt.xlabel("Video Time (seconds)")
plt.ylabel("People Detected")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_PLOT, dpi=150)

print(f"Plot saved to: {OUTPUT_PLOT}")

plt.show()

print("\nVIDEO PROCESSING COMPLETE")