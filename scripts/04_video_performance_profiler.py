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

VIDEO_PATHS = [
    PROJECT_DIR / "videos" / "people.mp4",
    PROJECT_DIR / "videos" / "people2.mp4"
]

OUTPUT_DIR = PROJECT_DIR / "outputs" / "profiling"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE = 0.25
IMAGE_SIZE = 640
PRECISION = 32

WARMUP_FRAMES = 20
PROFILE_FRAMES = 300

SHOW_VIDEO = True
SAVE_VIDEO = True

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

WINDOW_NAME = "YOLO26 - Performance Profiler"

STAGES = [
    "Decoding",
    "Preprocessing",
    "Inference",
    "Postprocessing",
    "Prediction overhead",
    "Annotation",
    "Encoding",
    "Preview resizing",
    "Display",
    "Other overhead"
]

# ==================================================
# 2. VERIFY GPU AND LOAD MODEL
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

for video_path in VIDEO_PATHS:
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

print("GPU:", torch.cuda.get_device_name(0))

model = YOLO(str(MODEL_PATH))

# ==================================================
# 3. PROFILE A SINGLE VIDEO
# ==================================================

def profile_video(video_path):

    print("\n" + "=" * 60)
    print("PROFILING:", video_path.name)
    print("=" * 60)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None

    output_video = (
        OUTPUT_DIR / f"{video_path.stem}_profile.mp4"
    )

    records = []
    counts = []

    try:

        if source_fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError("Invalid video metadata.")

        print(f"Resolution: {width} x {height}")
        print(f"Source FPS: {source_fps:.2f}")
        print(f"Precision: {PRECISION}")
        print(f"Preview enabled: {SHOW_VIDEO}")
        print(f"Encoding enabled: {SAVE_VIDEO}")

        if SAVE_VIDEO:

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(output_video),
                fourcc,
                source_fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Cannot create output video.")

        # ==========================================
        # 4. WARM-UP AND MEASUREMENT LOOP
        # ==========================================

        for i in range(WARMUP_FRAMES + PROFILE_FRAMES):

            frame_start = time.perf_counter()

            # --------------------------------------
            # A. Video decoding
            # --------------------------------------

            t = time.perf_counter()

            success, frame = cap.read()

            decoding_ms = (time.perf_counter() - t) * 1000

            if not success:
                break

            # --------------------------------------
            # B. YOLO prediction
            # --------------------------------------

            t = time.perf_counter()

            result = model.predict(
                source=frame,
                device=0,
                classes=[0],
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                quantize=PRECISION,
                verbose=False
            )[0]

            torch.cuda.synchronize()

            prediction_ms = (time.perf_counter() - t) * 1000

            preprocess_ms = result.speed["preprocess"]
            inference_ms = result.speed["inference"]
            postprocess_ms = result.speed["postprocess"]

            prediction_overhead_ms = (
                prediction_ms
                - preprocess_ms
                - inference_ms
                - postprocess_ms
            )

            # --------------------------------------
            # C. Annotation
            # --------------------------------------

            t = time.perf_counter()

            person_count = len(result.boxes)

            annotated_frame = result.plot()

            timestamp = i / source_fps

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

            annotation_ms = (time.perf_counter() - t) * 1000

            # --------------------------------------
            # D. Video encoding
            # --------------------------------------

            encoding_ms = 0.0

            if SAVE_VIDEO:

                t = time.perf_counter()

                writer.write(annotated_frame)

                encoding_ms = (
                    time.perf_counter() - t
                ) * 1000

            # --------------------------------------
            # E. Preview resizing and display
            # --------------------------------------

            resize_ms = 0.0
            display_ms = 0.0
            key = -1

            if SHOW_VIDEO:

                t = time.perf_counter()

                scale = min(
                    DISPLAY_MAX_WIDTH / width,
                    DISPLAY_MAX_HEIGHT / height,
                    1.0
                )

                display_frame = cv2.resize(
                    annotated_frame,
                    (
                        max(1, int(width * scale)),
                        max(1, int(height * scale))
                    ),
                    interpolation=cv2.INTER_AREA
                )

                resize_ms = (
                    time.perf_counter() - t
                ) * 1000

                t = time.perf_counter()

                cv2.imshow(WINDOW_NAME, display_frame)

                key = cv2.waitKey(1) & 0xFF

                display_ms = (
                    time.perf_counter() - t
                ) * 1000

            # --------------------------------------
            # F. Total processing time
            # --------------------------------------

            total_ms = (
                time.perf_counter() - frame_start
            ) * 1000

            measured_ms = (
                decoding_ms
                + prediction_ms
                + annotation_ms
                + encoding_ms
                + resize_ms
                + display_ms
            )

            other_ms = total_ms - measured_ms

            # --------------------------------------
            # G. Record measured frames only
            # --------------------------------------

            if i >= WARMUP_FRAMES:

                records.append({
                    "frame": i + 1,
                    "timestamp_seconds": timestamp,
                    "people_count": person_count,
                    "Decoding": decoding_ms,
                    "Preprocessing": preprocess_ms,
                    "Inference": inference_ms,
                    "Postprocessing": postprocess_ms,
                    "Prediction overhead": prediction_overhead_ms,
                    "Annotation": annotation_ms,
                    "Encoding": encoding_ms,
                    "Preview resizing": resize_ms,
                    "Display": display_ms,
                    "Other overhead": other_ms,
                    "Total": total_ms
                })

                counts.append(person_count)

                if len(records) % 100 == 0:

                    print(
                        f"Profiled {len(records)}"
                        f"/{PROFILE_FRAMES} frames"
                    )

            elif i == WARMUP_FRAMES - 1:

                print("Warm-up complete.")

            if key == ord("q"):
                print("Profiling stopped by user.")
                break

    finally:

        cap.release()

        if writer is not None:
            writer.release()

        if SHOW_VIDEO:
            cv2.destroyAllWindows()

    if not records:
        raise RuntimeError("No measured frames.")

    # ==============================================
    # 5. CALCULATE AVERAGE STAGE TIMES
    # ==============================================

    averages = {
        stage: statistics.mean(
            row[stage] for row in records
        )
        for stage in STAGES
    }

    total_average = statistics.mean(
        row["Total"] for row in records
    )

    estimated_fps = 1000 / total_average

    # ==============================================
    # 6. PRINT PERFORMANCE BREAKDOWN
    # ==============================================

    print("\nPERFORMANCE BREAKDOWN")
    print("-" * 60)

    print(f"{'Stage':25s} {'ms/frame':>12s} {'Share':>10s}")
    print("-" * 60)

    sorted_stages = sorted(
        averages.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for stage, average_ms in sorted_stages:

        percentage = average_ms / total_average * 100

        print(
            f"{stage:25s} "
            f"{average_ms:12.3f} "
            f"{percentage:9.2f}%"
        )

    print("-" * 60)
    print(f"Measured frames: {len(records)}")
    print(f"Average frame time: {total_average:.2f} ms")
    print(f"Profiled FPS: {estimated_fps:.2f}")
    print(f"Real-time target: {source_fps:.2f} FPS")

    print(
        f"Relative to real time: "
        f"{estimated_fps / source_fps * 100:.2f}%"
    )

    print(f"Average people count: {statistics.mean(counts):.2f}")

    # ==============================================
    # 7. SAVE FRAME-BY-FRAME PROFILING DATA
    # ==============================================

    csv_path = OUTPUT_DIR / f"{video_path.stem}_profile.csv"

    with open(csv_path, "w", newline="") as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        csv_writer.writeheader()
        csv_writer.writerows(records)

    print(f"Profiling CSV saved to: {csv_path}")

    return {
        "video": video_path.name,
        "source_fps": source_fps,
        "profiled_fps": estimated_fps,
        "total_ms": total_average,
        "stages": averages
    }


# ==================================================
# 8. PROFILE BOTH VIDEOS
# ==================================================

results = []

for video_path in VIDEO_PATHS:

    results.append(
        profile_video(video_path)
    )


# ==================================================
# 9. VISUALIZE PERFORMANCE BREAKDOWN
# ==================================================

fig, axes = plt.subplots(
    1,
    len(results),
    figsize=(15, 6),
    sharex=True,
    squeeze=False
)

for ax, result in zip(axes.flat, results):

    stages = result["stages"]

    sorted_stages = sorted(
        stages,
        key=stages.get
    )

    values = [
        stages[stage]
        for stage in sorted_stages
    ]

    bars = ax.barh(sorted_stages, values)

    ax.bar_label(
        bars,
        fmt="%.2f ms",
        padding=3,
        fontsize=9
    )

    ax.set_title(
        f"{result['video']}\n"
        f"{result['profiled_fps']:.2f} FPS | "
        f"{result['total_ms']:.2f} ms/frame"
    )

    ax.set_xlabel("Average processing time (ms)")

    ax.grid(
        True,
        axis="x",
        alpha=0.3
    )

    ax.margins(x=0.25)

fig.suptitle(
    "YOLO26 - Video Performance Breakdown",
    fontsize=16
)

plt.tight_layout()

plot_path = OUTPUT_DIR / "performance_breakdown.png"

fig.savefig(plot_path, dpi=150)

print(f"\nPlot saved to: {plot_path}")

plt.show()

print("\nPERFORMANCE PROFILING COMPLETE")
