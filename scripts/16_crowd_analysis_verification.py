"""Read-only verification of exported crowd analysis results."""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

OUTPUT_DIR = PROJECT_DIR / "outputs"

VIDEO_NAME = "people"

# Original tracking run
TRACKING_DIR = (
    OUTPUT_DIR
    / "tracking"
    / VIDEO_NAME
    / "20261208T185031_600185Z_77e657b0"
)

# Crowd density analysis directory
DENSITY_DIR = (
    OUTPUT_DIR
    / "crowd_density"
    / VIDEO_NAME
)

# Temporal occupancy analysis
TEMPORAL_DIR = (
    DENSITY_DIR
    / "20261213T065518_891678Z_c994e164"
)

# Spatial occupancy analysis
SPATIAL_DIR = (
    DENSITY_DIR
    / "20261213T065555_133394Z_59ea7a8f"
)

# Continuous heatmap analysis
HEATMAP_DIR = (
    DENSITY_DIR
    / "20261213T065637_161870Z_a0fa34d6"
)

# Spatiotemporal analysis
WINDOW_DIR = (
    DENSITY_DIR
    / "20261213T065723_230204Z_ba69e2c2"
)

# Numerical comparison tolerances
ATOL = 1e-9
RTOL = 1e-8

def close(actual, expected):
    """Compare numerical values with explicit floating-point tolerances."""
    return np.allclose(actual, expected, atol=ATOL, rtol=RTOL)


def read_csv(path, required_columns=()):
    """Read an exported table and report missing required columns."""
    table = pd.read_csv(path)
    missing = set(required_columns) - set(table.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    print(f'{path.name}: {table.shape[0]} rows, {table.shape[1]} columns')
    return table


def main():
    # 2. Load the saved source tracking records.
    print('CROWD ANALYSIS EXPORT VERIFICATION')
    configuration = json.loads(
        (TRACKING_DIR / 'run_configuration.json').read_text(encoding='utf-8')
    )
    fps = float(configuration['source_fps'])
    occupancy = read_csv(
        TRACKING_DIR / 'frame_occupancy.csv',
        ['frame_index', 'active_tracks'],
    )
    observations = read_csv(
        TRACKING_DIR / 'track_observations.csv',
        ['frame_index', 'track_id', 'boundary_clipped', 'position_x', 'position_y'],
    )
    frame_count = len(occupancy)
    duration = frame_count / fps
    person_seconds = len(observations) / fps
    boundary_count = observations['boundary_clipped'].eq(True).sum()
    mean_occupancy = len(observations) / frame_count
    checks = {}

    # 3. Verify the tracking records independently.
    checks['Source frame count'] = frame_count == configuration['source_frames']
    checks['Consecutive frame indices'] = np.array_equal(
        occupancy['frame_index'], np.arange(1, frame_count + 1)
    )
    checks['Observation frame range'] = observations['frame_index'].between(1, frame_count).all()
    checks['Unique frame and track pairs'] = not observations.duplicated(
        ['frame_index', 'track_id']
    ).any()
    counts = observations.groupby('frame_index').size().reindex(
        occupancy['frame_index'], fill_value=0
    )
    checks['Per-frame tracking counts'] = np.array_equal(counts, occupancy['active_tracks'])
    checks['Valid boundary flags'] = observations['boundary_clipped'].isin([True, False]).all()

    # 4. Inspect temporal and spatial exports. Print their schemas rather
    # than guessing column names that may differ between script versions.
    print('\nTEMPORAL AND SPATIAL EXPORTS')
    for directory, filenames in [
        (TEMPORAL_DIR, ['temporal_occupancy.csv', 'temporal_summary.csv', 'occupancy_distribution.csv']),
        (SPATIAL_DIR, ['spatial_observations.csv', 'region_frame_occupancy.csv', 'region_summary.csv', 'spatial_summary.csv']),
    ]:
        metadata = json.loads((directory / 'run_configuration.json').read_text(encoding='utf-8'))
        checks[f'{directory.name}: readable metadata'] = isinstance(metadata, dict) and bool(metadata)
        for filename in filenames:
            table = read_csv(directory / filename)
            checks[f'{filename}: nonempty'] = not table.empty
            print('  Columns:', ', '.join(table.columns))
            if filename == 'temporal_occupancy.csv':
                checks['Temporal frame rows'] = len(table) == frame_count
                if {'frame_index', 'active_tracks'}.issubset(table.columns):
                    ordered = table.sort_values('frame_index')
                    checks['Temporal per-frame counts'] = np.array_equal(
                        ordered['active_tracks'], occupancy['active_tracks']
                    ) and np.array_equal(ordered['frame_index'], occupancy['frame_index'])
            if filename == 'spatial_observations.csv':
                checks['Spatial observation rows'] = len(table) == len(observations)
                if {'frame_index', 'track_id'}.issubset(table.columns):
                    keys = ['frame_index', 'track_id']
                    checks['Spatial observation identities'] = np.array_equal(
                        table[keys].sort_values(keys).to_numpy(),
                        observations[keys].sort_values(keys).to_numpy(),
                    )
            if filename == 'region_summary.csv':
                checks['Spatial region count'] = len(table) == 48
                if 'person_seconds' in table.columns:
                    checks['Spatial person-seconds'] = close(table['person_seconds'].sum(), person_seconds)

    # 5. Load the window summaries and verify against source records.
    print('\nWINDOW EXPORTS')
    windows = read_csv(WINDOW_DIR / 'window_summary.csv', [
        'window_id', 'duration_s', 'frame_count', 'observations',
        'mean_occupancy', 'person_seconds', 'boundary_observations',
    ]).sort_values('window_id')
    regions = read_csv(WINDOW_DIR / 'regional_window_summary.csv', [
        'window_id', 'region_id', 'mean_occupancy', 'person_seconds',
    ])
    window_configuration = json.loads(
        (WINDOW_DIR / 'analysis_configuration.json').read_text(encoding='utf-8')
    )
    window_seconds = float(window_configuration['window_seconds'])
    frame_windows = np.floor(
        (np.arange(frame_count) / fps) / window_seconds + 1e-10
    ).astype(int) + 1
    window_ids = windows['window_id'].to_numpy()
    durations = windows['duration_s'].to_numpy()
    expected_frames = np.array([(frame_windows == i).sum() for i in window_ids])
    observation_windows = frame_windows[observations['frame_index'].to_numpy(dtype=int) - 1]
    expected_observations = np.array([(observation_windows == i).sum() for i in window_ids])
    checks['Window IDs'] = np.array_equal(window_ids, np.unique(frame_windows))
    checks['Window frame counts'] = np.array_equal(expected_frames, windows['frame_count'])
    checks['Window observation counts'] = np.array_equal(expected_observations, windows['observations'])
    checks['Window durations'] = close(durations, expected_frames / fps)
    checks['Window person-seconds'] = close(windows['person_seconds'], expected_observations / fps)
    checks['Window mean occupancy'] = close(windows['mean_occupancy'], expected_observations / expected_frames)
    checks['Window boundary counts'] = windows['boundary_observations'].sum() == boundary_count
    checks['Regional window keys'] = (
        not regions.duplicated(['window_id', 'region_id']).any()
        and len(regions) == 48 * len(windows)
        and set(regions['region_id']) == set(range(1, 49))
        and set(regions['window_id']) == set(window_ids)
    )
    regional_totals = regions.groupby('window_id')[['mean_occupancy', 'person_seconds']].sum().reindex(window_ids)
    checks['Regional window means'] = close(regional_totals['mean_occupancy'], windows['mean_occupancy'])
    checks['Regional window person-seconds'] = close(regional_totals['person_seconds'], windows['person_seconds'])

    # 6. Read the actual saved arrays (no pickle deserialization).
    print('\nHEATMAP EXPORTS')
    with np.load(HEATMAP_DIR / 'arrays' / 'crowd_heatmaps.npz', allow_pickle=False) as archive:
        full = {name: archive[name] for name in archive.files}
    with np.load(WINDOW_DIR / 'window_heatmaps.npz', allow_pickle=False) as archive:
        window_maps = {name: archive[name] for name in archive.files}
    with np.load(HEATMAP_DIR / 'arrays' / 'smoothing_comparison.npz', allow_pickle=False) as archive:
        smoothing = {name: archive[name] for name in archive.files}
     # Retrieve original image dimensions from tracking metadata.
    source_width = int(configuration["source_width"])
    source_height = int(configuration["source_height"])

    # Our heatmaps use a downsampling factor of four.
    heatmap_downsample = 4

    # Calculate the expected heatmap dimensions.
    heatmap_width = int(
        np.ceil(source_width / heatmap_downsample)
    )

    heatmap_height = int(
        np.ceil(source_height / heatmap_downsample)
    )

    # NumPy arrays use height followed by width.
    expected_shape = (
        heatmap_height,
        heatmap_width
    )

    print(f"Expected heatmap shape: {expected_shape}")
    full_keys = ['raw_all', 'raw_non_boundary', 'raw_boundary', 'smoothed_all',
                 'smoothed_non_boundary', 'smoothed_boundary', 'mean_occupancy_all']
    window_keys = ['raw_person_seconds', 'mean_all', 'mean_non_boundary', 'mean_boundary']
    for arrays, keys, shape in [
        (full, full_keys, expected_shape),
        (window_maps, window_keys, (len(windows), *expected_shape)),
        (smoothing, ['sigma_0', 'sigma_4', 'sigma_8', 'sigma_16'], expected_shape),
    ]:
        for key in keys:
            array = arrays[key]
            print(f'{key}: {array.shape}, sum={array.sum():.9f}')
            checks[f'{key}: shape and valid values'] = (
                array.shape == shape and np.isfinite(array).all() and (array >= 0).all()
            )
    checks['Full raw total'] = close(full['raw_all'].sum(), person_seconds)
    checks['Full smoothed total'] = close(full['smoothed_all'].sum(), person_seconds)
    checks['Full boundary total'] = close(full['raw_boundary'].sum(), boundary_count / fps)
    checks['Full raw partition'] = close(full['raw_all'], full['raw_non_boundary'] + full['raw_boundary'])
    checks['Full smoothed partition'] = close(full['smoothed_all'], full['smoothed_non_boundary'] + full['smoothed_boundary'])
    checks['Full normalized heatmap'] = close(full['mean_occupancy_all'], full['smoothed_all'] / duration)
    checks['Full mean total'] = close(full['mean_occupancy_all'].sum(), mean_occupancy)
    for key in ['sigma_0', 'sigma_4', 'sigma_8', 'sigma_16']:
        checks[f'{key}: conserved total'] = close(smoothing[key].sum(), person_seconds)
    checks['Sigma zero matches raw'] = close(smoothing['sigma_0'], full['raw_all'])
    checks['Sigma eight matches smoothed'] = close(smoothing['sigma_8'], full['smoothed_all'])
    checks['Array window IDs'] = np.array_equal(window_maps['window_ids'], window_ids)
    checks['Window raw totals'] = close(window_maps['raw_person_seconds'].sum(axis=(1, 2)), windows['person_seconds'])
    checks['Window mean totals'] = close(window_maps['mean_all'].sum(axis=(1, 2)), windows['mean_occupancy'])
    checks['Window boundary partition'] = close(window_maps['mean_all'], window_maps['mean_non_boundary'] + window_maps['mean_boundary'])

    # 7. Reconstruct full-duration maps from the saved window arrays.
    print('\nCELL-BY-CELL RECONSTRUCTION')
    duration_weights = durations[:, None, None]
    comparisons = {
        'Raw all': (window_maps['raw_person_seconds'].sum(axis=0), full['raw_all']),
        'Smoothed all': ((window_maps['mean_all'] * duration_weights).sum(axis=0), full['smoothed_all']),
        'Smoothed non-boundary': ((window_maps['mean_non_boundary'] * duration_weights).sum(axis=0), full['smoothed_non_boundary']),
        'Smoothed boundary': ((window_maps['mean_boundary'] * duration_weights).sum(axis=0), full['smoothed_boundary']),
    }
    for name, (reconstructed, reference) in comparisons.items():
        error = reconstructed - reference
        print(f'{name}: max absolute error={np.abs(error).max():.3e}; RMSE={np.sqrt(np.mean(error**2)):.3e}')
        checks[f'{name}: reconstruction'] = close(reconstructed, reference)

    # 8. Report results without modifying any files.
    print('\nVALIDATION CHECKS')
    for name, passed in checks.items():
        print(f'[{"PASS" if passed else "FAIL"}] {name}')
    print(f'\nFrames: {frame_count}')
    print(f'Observations: {len(observations)}')
    print(f'Boundary observations: {boundary_count}')
    print(f'Duration: {duration:.6f} s')
    print(f'Person-seconds: {person_seconds:.6f}')
    print(f'Mean occupancy: {mean_occupancy:.6f}')
    print(f'Checks passed: {sum(bool(value) for value in checks.values())}/{len(checks)}')
    print('Read-only verification: no output files modified.')
    if not all(checks.values()):
        raise RuntimeError('One or more verification checks failed. Review the results above.')


if __name__ == '__main__':
    main()
