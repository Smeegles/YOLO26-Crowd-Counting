"""Analyse how tracked crowd occupancy changes across time and image regions.

Uses existing tracking CSVs; no model inference is performed.
All spatial measurements are in image coordinates, not physical area.
"""

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
PROJECT_DIR = Path('C:\\Dev\\Projects\\YOLO26')
RUN_DIR = (
    PROJECT_DIR
    / "outputs"
    / "tracking"
    / "people"
    / "20261208T185031_600185Z_77e657b0"
)
WINDOW_SECONDS = 5.0
COLS, ROWS = (6, 8)
HEATMAP_DOWNSAMPLE = 4
SIGMA = 8

def main():

    # 1. Load tracking data and metadata
    started = perf_counter()
    occupancy = pd.read_csv(RUN_DIR / 'frame_occupancy.csv')
    observations = pd.read_csv(RUN_DIR / 'track_observations.csv')
    configuration = json.loads((RUN_DIR / 'run_configuration.json').read_text(encoding='utf-8'))
    fps = float(configuration['source_fps'])
    width, height = (configuration['source_width'], configuration['source_height'])
    video = Path(configuration['video']).stem
    frame_count = len(occupancy)

    # 2. Validate source data
    assert frame_count > 0 and fps > 0 and (WINDOW_SECONDS > 0)
    assert np.array_equal(occupancy.frame_index, np.arange(1, frame_count + 1))
    assert observations.frame_index.between(1, frame_count).all()
    assert not observations.duplicated(['frame_index', 'track_id']).any()
    assert np.array_equal(
        observations.groupby('frame_index').size().reindex(
            occupancy.frame_index,
            fill_value=0,
        ),
        occupancy.active_tracks,
    )
    assert observations.position_x.between(
        0,
        width,
    ).all() and observations.position_y.between(0, height).all()
    assert observations.boundary_clipped.isin([True, False]).all()

    # 3. Assign frames to time windows
    # Assign by frame start time; each frame contributes 1 / fps seconds.
    frame_windows = np.floor(np.arange(frame_count) / fps / WINDOW_SECONDS + 1e-10).astype(int)
    window_ids = np.unique(frame_windows)
    observation_frame_indices = observations.frame_index.to_numpy(dtype=int) - 1
    observation_windows = frame_windows[observation_frame_indices]
    boundary_flags = observations.boundary_clipped.to_numpy(dtype=bool)
    positions_x, positions_y = (observations.position_x.to_numpy(), observations.position_y.to_numpy())

    # 4. Convert image coordinates to grid indices
    heatmap_width, heatmap_height = (int(np.ceil(width / HEATMAP_DOWNSAMPLE)), int(np.ceil(height / HEATMAP_DOWNSAMPLE)))
    heatmap_x = np.clip(
        (positions_x / width * heatmap_width).astype(int),
        0,
        heatmap_width - 1,
    )
    heatmap_y = np.clip(
        (positions_y / height * heatmap_height).astype(int),
        0,
        heatmap_height - 1,
    )
    region_x = np.clip((positions_x / width * COLS).astype(int), 0, COLS - 1)
    region_y = np.clip((positions_y / height * ROWS).astype(int), 0, ROWS - 1)
    regional_counts = np.zeros((frame_count, ROWS, COLS), dtype=int)
    np.add.at(regional_counts, (observation_frame_indices, region_y, region_x), 1)

    # 5. Calculate window statistics and heatmaps
    window_records, region_records, mean_heatmaps, non_boundary_heatmaps, boundary_heatmaps, raw_heatmaps = ([], [], [], [], [], [])
    for window_index in window_ids:
        window_frames = np.flatnonzero(frame_windows == window_index)
        window_mask = observation_windows == window_index
        duration = len(window_frames) / fps
        raw_heatmap = np.zeros((heatmap_height, heatmap_width))
        boundary_raw = np.zeros_like(raw_heatmap)
        np.add.at(
            raw_heatmap,
            (heatmap_y[window_mask], heatmap_x[window_mask]),
            1 / fps,
        )
        boundary_mask = window_mask & boundary_flags
        np.add.at(
            boundary_raw,
            (heatmap_y[boundary_mask], heatmap_x[boundary_mask]),
            1 / fps,
        )
        non_boundary_raw = np.maximum(raw_heatmap - boundary_raw, 0)
        # Normalize by the actual window duration for fair comparisons.
        mean_heatmap = gaussian_filter(raw_heatmap, SIGMA, mode='reflect') / duration
        non_boundary_mean = gaussian_filter(
            non_boundary_raw,
            SIGMA,
            mode='reflect',
        ) / duration
        boundary_mean = gaussian_filter(boundary_raw, SIGMA, mode='reflect') / duration
        mean_heatmaps.append(mean_heatmap)
        non_boundary_heatmaps.append(non_boundary_mean)
        boundary_heatmaps.append(boundary_mean)
        raw_heatmaps.append(raw_heatmap)
        window_counts = occupancy.active_tracks.to_numpy()[window_frames]
        peak_row, peak_column = np.unravel_index(
            mean_heatmap.argmax(),
            mean_heatmap.shape,
        )
        clean_peak_row, clean_peak_column = np.unravel_index(
            non_boundary_mean.argmax(),
            non_boundary_mean.shape,
        )
        window_records.append(dict(
            window_id=int(window_index + 1),
            start_s=window_frames[0] / fps,
            end_s=(window_frames[-1] + 1) / fps,
            duration_s=duration,
            frame_count=len(window_frames),
            observations=int(window_mask.sum()),
            mean_occupancy=window_counts.mean(),
            peak_occupancy=window_counts.max(),
            min_occupancy=window_counts.min(),
            person_seconds=window_mask.sum() / fps,
            boundary_observations=int(boundary_mask.sum()),
            boundary_percentage=100 * boundary_mask.sum() / window_mask.sum() if window_mask.any() else 0,
            peak_x=(peak_column + 0.5) * width / heatmap_width if window_mask.any() else np.nan,
            peak_y=(peak_row + 0.5) * height / heatmap_height if window_mask.any() else np.nan,
            peak_value=mean_heatmap.max(),
            clean_peak_x=(clean_peak_column + 0.5) * width / heatmap_width if (window_mask & ~boundary_flags).any() else np.nan,
            clean_peak_y=(clean_peak_row + 0.5) * height / heatmap_height if (window_mask & ~boundary_flags).any() else np.nan,
        ))
        window_regions = regional_counts[window_frames]
        for region_index in range(ROWS * COLS):
            region_counts = window_regions[:, region_index // COLS, region_index % COLS]
            region_records.append(dict(
                window_id=int(window_index + 1),
                region_id=region_index + 1,
                mean_occupancy=region_counts.mean(),
                peak_occupancy=region_counts.max(),
                person_seconds=region_counts.sum() / fps,
            ))

    # 6. Assemble results and validate conservation
    window_summary = pd.DataFrame(window_records)
    regional_summary = pd.DataFrame(region_records)
    mean_heatmaps = np.stack(mean_heatmaps)
    non_boundary_heatmaps = np.stack(non_boundary_heatmaps)
    boundary_heatmaps = np.stack(boundary_heatmaps)
    raw_heatmaps = np.stack(raw_heatmaps)
    window_durations = window_summary.duration_s.to_numpy()
    regional_history = regional_summary.pivot(
        index='region_id',
        columns='window_id',
        values='mean_occupancy',
    ).to_numpy()
    checks = {
        'Frame conservation': window_summary.frame_count.sum() == frame_count,
        'Observation conservation': window_summary.observations.sum() == len(observations),
        'Duration conservation': np.isclose(window_durations.sum(), frame_count / fps),
        'Person-seconds conservation': np.isclose(
            window_summary.person_seconds.sum(),
            len(observations) / fps,
        ),
        'Per-frame regional conservation': np.array_equal(
            regional_counts.sum(axis=(1, 2)),
            occupancy.active_tracks,
        ),
        'Regional mean conservation': np.allclose(
            regional_history.sum(axis=0),
            window_summary.mean_occupancy,
        ),
        'Regional person-seconds conservation': np.isclose(
            regional_summary.person_seconds.sum(),
            len(observations) / fps,
        ),
        'Raw heatmap conservation': np.allclose(
            raw_heatmaps.sum(axis=(1, 2)),
            window_summary.person_seconds,
        ),
        'Smoothed mean conservation': np.allclose(
            mean_heatmaps.sum(axis=(1, 2)),
            window_summary.mean_occupancy,
        ),
        'Boundary partition conservation': np.allclose(
            mean_heatmaps,
            non_boundary_heatmaps + boundary_heatmaps,
        ),
        'Boundary count conservation': window_summary.boundary_observations.sum() == boundary_flags.sum(),
        'Boundary heatmap conservation': np.allclose(
            boundary_heatmaps.sum(axis=(1, 2)) * window_durations,
            window_summary.boundary_observations / fps,
        ),
        'Weighted global mean': np.isclose(
            np.average(window_summary.mean_occupancy, weights=window_durations),
            occupancy.active_tracks.mean(),
        ),
        'Finite nonnegative heatmaps': np.isfinite(mean_heatmaps).all() and (mean_heatmaps >= 0).all(),
    }
    for name, passed in checks.items():
        print(f"[{('PASS' if passed else 'FAIL')}] {name}")
    if not all(checks.values()):
        raise RuntimeError('Validation failed; outputs not saved.')

    # 7. Create a new output directory
    output_dir = PROJECT_DIR / 'outputs/crowd_density' / video / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid4().hex[:8])
    figures_dir = output_dir / 'figures'
    figures_dir.mkdir(parents=True)
    labels = [f'{region_counts:.2f}–{b:.2f}s' for region_counts, b in zip(
        window_summary.start_s,
        window_summary.end_s,
    )]
    extent = (0, width, height, 0)


    # 8. Generate and save figures
    def save(figure, name):
        figure.savefig(figures_dir / (name + '.png'), dpi=150, bbox_inches='tight')
        plt.close(figure)
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar(labels, window_summary.mean_occupancy, label='Mean')
    axis.plot(labels, window_summary.peak_occupancy, 'o-', label='Peak')
    axis.set(ylabel='Tracked people', title='Window occupancy')
    axis.legend()
    save(figure, 'window_occupancy')


    def panels(data, title, name, cmap='inferno', signed=False):
        count = len(data)
        cols = min(5, count)
        rows = int(np.ceil(count / cols))
        figure, axes = plt.subplots(
            rows,
            cols,
            figsize=(3 * cols, 5 * rows),
            squeeze=False,
            layout='constrained',
        )
        limit = max(float(np.abs(data).max()), 1e-12)
        for index, axis in enumerate(axes.flat):
            if index >= count:
                axis.axis('off')
                continue
            image = axis.imshow(
                data[index],
                extent=extent,
                cmap=cmap,
                vmin=-limit if signed else 0,
                vmax=limit,
                interpolation='nearest',
            )
            axis.set_title(labels[index] if not signed else f'W{index + 2} minus W{index + 1}')
            axis.set_xlabel('X (px)')
        figure.colorbar(
            image,
            ax=list(axes.flat),
            shrink=0.7,
            label='Mean tracked occupancy per cell' if not signed else 'Change in mean occupancy per region',
        )
        figure.suptitle(title)
        save(figure, name)
    panels(mean_heatmaps, 'Time-windowed mean occupancy', 'window_heatmaps')
    figure, axis = plt.subplots(figsize=(9, 10))
    image = axis.imshow(regional_history, aspect='auto', cmap='inferno')
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(ROWS * COLS), range(1, ROWS * COLS + 1), fontsize=7)
    axis.set(ylabel='Region ID', title='Regional mean occupancy history')
    figure.colorbar(image, ax=axis, label='Mean tracked people')
    save(figure, 'regional_history')
    if len(window_ids) > 1:
        panels(
            np.diff(regional_history.T.reshape(-1, ROWS, COLS), axis=0),
            'Regional occupancy changes',
            'regional_differences',
            'coolwarm',
            True,
        )
    figure, axis = plt.subplots(figsize=(7, 9))
    axis.scatter(window_summary.peak_x, window_summary.peak_y, label='All', marker='o')
    axis.scatter(
        window_summary.clean_peak_x,
        window_summary.clean_peak_y,
        label='Non-boundary',
        marker='x',
    )
    for index, row in window_summary.iterrows():
        if np.isfinite(row.peak_x):
            axis.annotate(
                f'W{index + 1}',
                (row.peak_x, row.peak_y),
                xytext=(5, 5),
                textcoords='offset points',
            )
        if np.isfinite(row.clean_peak_x):
            axis.annotate(
                f'W{index + 1}',
                (row.clean_peak_x, row.clean_peak_y),
                xytext=(5, -12),
                textcoords='offset points',
            )
    axis.set(
        xlim=(0, width),
        ylim=(height, 0),
        xlabel='X (px)',
        ylabel='Y (px)',
        title='Window hotspot locations',
    )
    axis.set_aspect('equal')
    axis.legend()
    save(figure, 'hotspot_evolution')
    figure, axes = plt.subplots(
        3,
        len(window_ids),
        figsize=(3 * len(window_ids), 11),
        squeeze=False,
        layout='constrained',
    )
    limit = max(mean_heatmaps.max(), 1e-12)
    for region_index, (data, label) in enumerate(zip(
        [mean_heatmaps, non_boundary_heatmaps, boundary_heatmaps],
        ['All', 'Non-boundary', 'Boundary only'],
    )):
        for index, axis in enumerate(axes[region_index]):
            image = axis.imshow(
                data[index],
                extent=extent,
                cmap='inferno',
                vmin=0,
                vmax=limit,
            )
            axis.set_title(f'{label}\n{labels[index]}')
            axis.set_xticks([])
            axis.set_yticks([])
    figure.colorbar(
        image,
        ax=list(axes.flat),
        label='Mean tracked occupancy per cell',
        shrink=0.7,
    )
    save(figure, 'boundary_sensitivity')

    # 9. Export numerical results
    window_summary.to_csv(output_dir / 'window_summary.csv', index=False)
    regional_summary.to_csv(output_dir / 'regional_window_summary.csv', index=False)
    np.savez_compressed(
        output_dir / 'window_heatmaps.npz',
        window_ids=window_ids + 1,
        raw_person_seconds=raw_heatmaps,
        mean_all=mean_heatmaps,
        mean_non_boundary=non_boundary_heatmaps,
        mean_boundary=boundary_heatmaps,
    )
    (output_dir / 'analysis_configuration.json').write_text(
        json.dumps(
            dict(
                source_run=str(RUN_DIR),
                window_seconds=WINDOW_SECONDS,
                fps=fps,
                grid=[COLS, ROWS],
                heatmap=[heatmap_width, heatmap_height],
                sigma=SIGMA,
                boundary_mode='reflect',
                checks={window_index: bool(v) for window_index, v in checks.items()},
            ),
            indent=2,
        ),
        encoding='utf-8',
    )

    # 10. Print final summary
    print('\nWINDOW SUMMARY\n', window_summary.round(5).to_string(index=False))
    print(f"\nFrames: {frame_count}\nObservations: {len(observations)}\nPerson-seconds: {window_summary.person_seconds.sum():.2f}\nChecks passed: {sum(checks.values())}/{len(checks)}\nFigures saved: {len(list(figures_dir.glob('*.png')))}\nAnalysis time: {perf_counter() - started:.2f} s\nOutput directory: {output_dir}")
if __name__ == '__main__':
    main()
