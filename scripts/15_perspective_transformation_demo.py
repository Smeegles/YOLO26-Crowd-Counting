"""Synthetic demonstration of planar perspective correction."""

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. Configuration
PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")
IMAGE_WIDTH = 1080
IMAGE_HEIGHT = 1920
GROUND_WIDTH = 6.0
GROUND_LENGTH = 12.0
SPEED = 1.2
DURATION = 2.5
FPS = 25
TOLERANCE = 1e-4


def transform_points(points, matrix):
    """Apply a homography to an array of two-dimensional points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


def path_length(points):
    """Sum distances between consecutive positions."""
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


def polygon_area(points):
    """Calculate the area of a simple polygon using the shoelace formula."""
    x, y = np.asarray(points).T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def main():
    # 2. Define corresponding corners, clockwise from the far left.
    # Ground Y increases towards the simulated camera.
    ground_corners = np.array([
        [0, 0], [GROUND_WIDTH, 0],
        [GROUND_WIDTH, GROUND_LENGTH], [0, GROUND_LENGTH]
    ], dtype=np.float32)

    image_corners = np.array([
        [390, 200], [690, 200], [1000, 1750], [80, 1750]
    ], dtype=np.float32)

    ground_to_image = cv2.getPerspectiveTransform(
        ground_corners, image_corners
    )
    image_to_ground = cv2.getPerspectiveTransform(
        image_corners, ground_corners
    )

    # 3. Simulate equal-speed horizontal paths at two ground depths.
    # At 25 FPS, 2.5 seconds is not an integer number of frame intervals.
    # Include the exact endpoint as an extra half-frame interval.
    timestamps = np.arange(0, DURATION, 1 / FPS)
    timestamps = np.append(timestamps, DURATION)
    ground_x = 1.5 + SPEED * timestamps

    results = []
    trajectories = []
    for name, depth in [("Far", 2.0), ("Near", 10.0)]:
        ground_points = np.column_stack([
            ground_x, np.full_like(ground_x, depth)
        ])
        image_points = transform_points(ground_points, ground_to_image)
        recovered_points = transform_points(image_points, image_to_ground)

        pixel_distance = path_length(image_points)
        recovered_distance = path_length(recovered_points)
        maximum_error = np.linalg.norm(
            recovered_points - ground_points, axis=1
        ).max()

        results.append({
            "pedestrian": name,
            "pixel_distance": pixel_distance,
            "pixel_speed": pixel_distance / DURATION,
            "recovered_distance_m": recovered_distance,
            "recovered_speed_m_s": recovered_distance / DURATION,
            "max_position_error_m": maximum_error,
        })
        trajectories.append((name, ground_points, image_points))

    movement_summary = pd.DataFrame(results)

    # 4. Compare equal-sized image regions inside the projected ground.
    # Both regions contain four hypothetical people.
    image_regions = {
        "Far": np.array([[440, 350], [640, 350], [640, 550], [440, 550]]),
        "Near": np.array([[440, 1300], [640, 1300], [640, 1500], [440, 1500]]),
    }
    density_results = []
    ground_regions = {}

    for name, image_region in image_regions.items():
        ground_region = transform_points(image_region, image_to_ground)
        ground_regions[name] = ground_region
        area = polygon_area(ground_region)
        density_results.append({
            "region": name,
            "image_area_px2": polygon_area(image_region),
            "ground_area_m2": area,
            "hypothetical_people": 4,
            "density_people_m2": 4 / area,
        })

    density_summary = pd.DataFrame(density_results)

    # 5. Verify the synthetic ground truth.
    checks = {
        "Corner recovery": np.allclose(
            transform_points(image_corners, image_to_ground),
            ground_corners, atol=TOLERANCE
        ),
        "Ground area": np.isclose(polygon_area(ground_corners), 72),
        "Equal physical distances": np.allclose(
            movement_summary.recovered_distance_m, SPEED * DURATION,
            atol=TOLERANCE
        ),
        "Equal physical speeds": np.allclose(
            movement_summary.recovered_speed_m_s, SPEED, atol=TOLERANCE
        ),
        "Position recovery": (
            movement_summary.max_position_error_m < TOLERANCE
        ).all(),
        "Near pixel speed exceeds far pixel speed": (
            movement_summary.pixel_speed.iloc[1]
            > movement_summary.pixel_speed.iloc[0]
        ),
        "Equal image region areas": np.allclose(
            density_summary.image_area_px2, 40000
        ),
        "Regions inside ground plane": all(
            ((region >= 0) & (region <= [GROUND_WIDTH, GROUND_LENGTH])).all()
            for region in ground_regions.values()
        ),
        "Near physical area is smaller": (
            density_summary.ground_area_m2.iloc[1]
            < density_summary.ground_area_m2.iloc[0]
        ),
    }

    print("SYNTHETIC PERSPECTIVE TRANSFORMATION")
    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise RuntimeError("Synthetic validation failed.")

    # 6. Create a unique output directory.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = (
        PROJECT_DIR / "outputs" / "crowd_density" / "synthetic_perspective"
        / (run_id + "_" + uuid4().hex[:8])
    )
    output_dir.mkdir(parents=True)

    # 7. Visualize the projected and recovered ground geometry.
    figure, axes = plt.subplots(1, 2, figsize=(10, 8), layout="constrained")
    image_axis, ground_axis = axes

    for x in np.linspace(0, GROUND_WIDTH, 7):
        line = np.array([[x, 0], [x, GROUND_LENGTH]])
        projected = transform_points(line, ground_to_image)
        image_axis.plot(*projected.T, color="0.7")
        ground_axis.plot(*line.T, color="0.7")

    for y in np.linspace(0, GROUND_LENGTH, 13):
        line = np.array([[0, y], [GROUND_WIDTH, y]])
        projected = transform_points(line, ground_to_image)
        image_axis.plot(*projected.T, color="0.7")
        ground_axis.plot(*line.T, color="0.7")

    for name, ground_points, image_points in trajectories:
        image_axis.plot(*image_points.T, linewidth=3, label=name)
        ground_axis.plot(*ground_points.T, linewidth=3, label=name)

    image_axis.set(title="Synthetic camera view", xlim=(0, IMAGE_WIDTH),
                   ylim=(IMAGE_HEIGHT, 0), xlabel="X (px)", ylabel="Y (px)")
    ground_axis.set(title="Physical ground plane", xlim=(-0.5, 6.5),
                    ylim=(12.5, -0.5), xlabel="X (m)", ylabel="Y (m)")
    for axis in axes:
        axis.set_aspect("equal")
        axis.legend()
    figure.savefig(output_dir / "perspective_paths.png", dpi=150)
    plt.close(figure)

    # 8. Visualize equal pixel areas and unequal physical areas.
    figure, axes = plt.subplots(1, 2, figsize=(10, 8), layout="constrained")
    for name, region in image_regions.items():
        closed = np.vstack([region, region[0]])
        axes[0].fill(*closed.T, alpha=0.4, label=name)
        region = ground_regions[name]
        closed = np.vstack([region, region[0]])
        axes[1].fill(*closed.T, alpha=0.4, label=name)
    axes[0].set(title="Equal image areas", xlim=(0, IMAGE_WIDTH),
                ylim=(IMAGE_HEIGHT, 0), xlabel="X (px)", ylabel="Y (px)")
    axes[1].set(title="Unequal physical areas", xlim=(0, GROUND_WIDTH),
                ylim=(GROUND_LENGTH, 0), xlabel="X (m)", ylabel="Y (m)")
    for axis in axes:
        axis.set_aspect("equal")
        axis.legend()
    figure.savefig(output_dir / "perspective_density.png", dpi=150)
    plt.close(figure)

    # 9. Export results and print the verification summary.
    movement_summary.to_csv(output_dir / "movement_summary.csv", index=False)
    density_summary.to_csv(output_dir / "density_summary.csv", index=False)
    print("\nMOVEMENT SUMMARY")
    print(movement_summary.round(6).to_string(index=False))
    print("\nDENSITY SUMMARY")
    print(density_summary.round(6).to_string(index=False))
    print(f"\nChecks passed: {sum(checks.values())}/{len(checks)}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
