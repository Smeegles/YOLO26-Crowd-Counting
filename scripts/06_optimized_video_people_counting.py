# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 2026

@author: Kyle D Dattoo
"""

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import csv
import time
import statistics

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

MODEL_PATH = PROJECT_DIR / "yolo26n.pt"

VIDEO_PATH = PROJECT_DIR / "videos" / "people.mp4"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "optimized_counting"
    / VIDEO_PATH.stem
    / RUN_ID
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. DETECTION SETTINGS
# ==================================================

CONFIDENCE = 0.25
IMAGE_SIZE = 640
PRECISION = 32

# ==================================================
# 3. VISUALIZATION SETTINGS
# ==================================================

SHOW_VIDEO = True
SAVE_VIDEO = False

PREVIEW_FPS = 10

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

OUTPUT_MAX_WIDTH = 1920
OUTPUT_MAX_HEIGHT = 1080

USE_POLL_KEY = True

WINDOW_NAME = "YOLO26 - Optimized People Counting"

# ==================================================
# 4. VERIFY ENVIRONMENT
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

if not VIDEO_PATH.is_file():
    raise FileNotFoundError(VIDEO_PATH)

if PREVIEW_FPS <= 0:
    raise ValueError("PREVIEW_FPS must be positive.")

print("=" * 65)
print("YOLO26 OPTIMIZED VIDEO PEOPLE COUNTING")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL_PATH.name)
print("Video:", VIDEO_PATH.name)

model = YOLO(str(MODEL_PATH))

# ==================================================
# 5. HELPER FUNCTIONS
# ==================================================

def calculate_size(
    width,
    height,
    max_width,
    max_height,
    even=False
):

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    if even:

        new_width = max(
            2, new_width - new_width % 2
        )

        new_height = max(
            2, new_height - new_height % 2
        )

    return new_width, new_height


def annotate_frame(
    frame,
    boxes,
    output_size,
    person_count,
    timestamp
):

    original_height, original_width = frame.shape[:2]

    output_width, output_height = output_size

    # Resize before drawing bounding boxes.

    if output_size == (original_width, original_height):

        annotated = frame.copy()

    else:

        annotated = cv2.resize(
            frame,
            output_size,
            interpolation=cv2.INTER_AREA
        )

    scale_x = output_width / original_width
    scale_y = output_height / original_height

    # Draw scaled detection coordinates.

    for x1, y1, x2, y2, confidence in boxes:

        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)

        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)

        color = (255, 100, 0)

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            annotated,
            f"person {confidence:.2f}",
            (max(0, x1), max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA
        )

    # Draw occupancy and timestamp overlay.

    cv2.rectangle(
        annotated,
        (10, 10),
        (260, 85),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated,
        f"People: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated,
        f"Time: {timestamp:.2f} s",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    return annotated


# ==================================================
# 6. OPEN INPUT VIDEO
# ==================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():

    cap.release()

    raise RuntimeError("Cannot open input video.")

source_fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

if source_fps <= 0 or width <= 0 or height <= 0:

    cap.release()

    raise RuntimeError("Invalid video metadata.")

duration = total_frames / source_fps

preview_size = calculate_size(
    width,
    height,
    DISPLAY_MAX_WIDTH,
    DISPLAY_MAX_HEIGHT
)

output_size = calculate_size(
    width,
    height,
    OUTPUT_MAX_WIDTH,
    OUTPUT_MAX_HEIGHT,
    even=True
)

effective_preview_fps = min(
    PREVIEW_FPS,
    source_fps
)

preview_interval = 1 / effective_preview_fps

next_preview_time = 0.0

use_poll_key = (
    USE_POLL_KEY
    and hasattr(cv2, "pollKey")
)

print("\nINPUT VIDEO INFORMATION")
print("-" * 65)

print(f"Resolution: {width} x {height}")
print(f"Source FPS: {source_fps:.2f}")
print(f"Total frames: {total_frames}")
print(f"Duration: {duration:.2f} seconds")

print("\nPROCESSING CONFIGURATION")
print("-" * 65)

print(f"Precision: FP{PRECISION}")
print(f"Inference resolution: {IMAGE_SIZE}")
print(f"Confidence threshold: {CONFIDENCE}")

print(f"Live preview: {SHOW_VIDEO}")
print(f"Video recording: {SAVE_VIDEO}")

if SHOW_VIDEO:

    print(f"Preview size: {preview_size}")
    print(f"Preview FPS target: {effective_preview_fps:.2f}")

    print(
        "Window event method:",
        "pollKey" if use_poll_key else "waitKey"
    )

if SAVE_VIDEO:

    print(f"Output resolution: {output_size}")

# ==================================================
# 7. INITIALIZE PROCESSING
# ==================================================

writer = None

records = []

frame_number = 0
preview_updates = 0
encoded_frames = 0

stopped_early = False

output_video_path = (
    OUTPUT_DIR / "people_detected.mp4"
)

progress_interval = max(
    1, round(source_fps)
)

try:

    if SAVE_VIDEO:

        writer = cv2.VideoWriter(
            str(output_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps,
            output_size
        )

        if not writer.isOpened():
            raise RuntimeError(
                "Cannot create output video."
            )

    if SHOW_VIDEO:

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_AUTOSIZE
        )

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(0)

    processing_start = time.perf_counter()

    # ==============================================
    # 8. MAIN PROCESSING LOOP
    # ==============================================

    while True:

        frame_start = time.perf_counter()

        success, frame = cap.read()

        if not success:
            break

        timestamp = frame_number / source_fps

        frame_number += 1

        # ------------------------------------------
        # A. Detect people in every frame
        # ------------------------------------------

        result = model.predict(
            source=frame,
            device=0,
            classes=[0],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            quantize=PRECISION,
            verbose=False
        )[0]

        person_count = len(result.boxes)

        inference_ms = result.speed["inference"]

        # ------------------------------------------
        # B. Determine whether preview is due
        # ------------------------------------------

        preview_due = (
            SHOW_VIDEO
            and timestamp + 1e-9 >= next_preview_time
        )

        annotation_required = (
            SAVE_VIDEO or preview_due
        )

        # ------------------------------------------
        # C. Transfer coordinates only when needed
        # ------------------------------------------

        if annotation_required:

            boxes = torch.cat(
                (
                    result.boxes.xyxy,
                    result.boxes.conf.unsqueeze(1)
                ),
                dim=1
            ).cpu().numpy()

        # ------------------------------------------
        # D. Optional video recording
        # ------------------------------------------

        recorded_frame = None

        if SAVE_VIDEO:

            recorded_frame = annotate_frame(
                frame,
                boxes,
                output_size,
                person_count,
                timestamp
            )

            writer.write(recorded_frame)

            encoded_frames += 1

        # ------------------------------------------
        # E. Optional limited-frequency preview
        # ------------------------------------------

        key = -1

        if preview_due:

            # Reuse the recorded frame if its
            # dimensions match the preview.

            if (
                recorded_frame is not None
                and output_size == preview_size
            ):

                preview_frame = recorded_frame

            else:

                preview_frame = annotate_frame(
                    frame,
                    boxes,
                    preview_size,
                    person_count,
                    timestamp
                )

            cv2.imshow(
                WINDOW_NAME,
                preview_frame
            )

            preview_updates += 1

            while next_preview_time <= timestamp + 1e-9:

                next_preview_time += preview_interval

            # Process window events only when
            # updating the preview.

            if use_poll_key:

                key = cv2.pollKey() & 0xFF

            else:

                key = cv2.waitKey(1) & 0xFF

        # ------------------------------------------
        # F. Record analytical measurements
        # ------------------------------------------

        torch.cuda.synchronize()

        frame_ms = (
            time.perf_counter() - frame_start
        ) * 1000

        records.append({
            "frame": frame_number,
            "timestamp_seconds": timestamp,
            "people_count": person_count,
            "inference_ms": inference_ms,
            "frame_processing_ms": frame_ms,
            "preview_updated": preview_due
        })

        # ------------------------------------------
        # G. Console progress
        # ------------------------------------------

        if frame_number % progress_interval == 0:

            elapsed = (
                time.perf_counter()
                - processing_start
            )

            current_fps = frame_number / elapsed

            print(
                f"Frame {frame_number}/{total_frames}"
                f" | Time: {timestamp:.2f}s"
                f" | People: {person_count}"
                f" | Processing: {current_fps:.2f} FPS"
            )

        if key == ord("q"):

            stopped_early = True

            print("Processing stopped by user.")

            break

    torch.cuda.synchronize()

    processing_duration = (
        time.perf_counter() - processing_start
    )

    peak_memory = (
        torch.cuda.max_memory_allocated(0)
        / 1024**2
    )

finally:

    cap.release()

    if writer is not None:
        writer.release()

    if SHOW_VIDEO:
        cv2.destroyAllWindows()

# ==================================================
# 9. CALCULATE STATISTICS
# ==================================================

if not records:
    raise RuntimeError("No frames were processed.")

counts = [
    row["people_count"]
    for row in records
]

timestamps = [
    row["timestamp_seconds"]
    for row in records
]

frame_times = [
    row["frame_processing_ms"]
    for row in records
]

inference_times = [
    row["inference_ms"]
    for row in records
]

actual_fps = (
    frame_number / processing_duration
)

average_count = statistics.mean(counts)

average_frame_ms = statistics.mean(frame_times)

average_inference_ms = statistics.mean(
    inference_times
)

p95_frame_ms = float(
    np.percentile(frame_times, 95)
)

processed_video_duration = (
    frame_number / source_fps
)

realtime_percent = (
    actual_fps / source_fps * 100
)

# ==================================================
# 10. SAVE CSV DATA
# ==================================================

csv_path = OUTPUT_DIR / "people_counts.csv"

with open(csv_path, "w", newline="") as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=records[0].keys()
    )

    csv_writer.writeheader()
    csv_writer.writerows(records)

# ==================================================
# 11. GENERATE OCCUPANCY GRAPH
# ==================================================

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(
    timestamps,
    counts,
    label="Detected people",
    linewidth=1.2
)

ax.axhline(
    average_count,
    linestyle="--",
    label=f"Average: {average_count:.2f}"
)

ax.set_title(
    "YOLO26 - People Count Over Time"
)

ax.set_xlabel("Video Time (seconds)")
ax.set_ylabel("People Detected")

ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

plot_path = OUTPUT_DIR / "people_counts.png"

fig.savefig(plot_path, dpi=150)

# ==================================================
# 12. PRINT FINAL RESULTS
# ==================================================

print("\n" + "=" * 65)
print("OPTIMIZED VIDEO COUNTING RESULTS")
print("=" * 65)

print(f"Frames processed: {frame_number}")
print(f"Video duration processed: {processed_video_duration:.2f} s")
print(f"Processing duration: {processing_duration:.2f} s")

print(f"Average people count: {average_count:.2f}")
print(f"Minimum people count: {min(counts)}")
print(f"Maximum people count: {max(counts)}")

print(f"Average frame time: {average_frame_ms:.2f} ms")
print(f"P95 frame time: {p95_frame_ms:.2f} ms")
print(f"Average inference: {average_inference_ms:.2f} ms")

print(f"Actual processing FPS: {actual_fps:.2f}")
print(f"Relative to real time: {realtime_percent:.2f}%")

print(f"Peak allocated VRAM: {peak_memory:.2f} MiB")

print(f"Preview updates: {preview_updates}")
print(f"Encoded frames: {encoded_frames}")

if SHOW_VIDEO:

    print(
        f"Preview updates per video second: "
        f"{preview_updates / processed_video_duration:.2f}"
    )

    print(
        f"Preview updates per processing second: "
        f"{preview_updates / processing_duration:.2f}"
    )

print(f"Stopped early: {stopped_early}")

if not stopped_early and total_frames > 0:

    if frame_number != total_frames:

        print(
            "WARNING: Processed frame count differs "
            "from reported source frame count."
        )

print(f"\nCSV saved to: {csv_path}")
print(f"Plot saved to: {plot_path}")

if SAVE_VIDEO:
    print(f"Video saved to: {output_video_path}")

print(f"\nOutput directory: {OUTPUT_DIR}")

print("\nVIDEO PROCESSING COMPLETE")

plt.show()
