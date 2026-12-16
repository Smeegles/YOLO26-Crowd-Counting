# Experimental Methodology

## Research objective

Evaluate pretrained and CrowdHuman-trained YOLO26 Nano,
Small and Medium models for pedestrian detection, occupancy
counting, tracking and computational efficiency.

## Computing environment

- Windows 11
- AMD Ryzen 9 7945HX
- 16 physical CPU cores and 32 logical processors
- 32 GB installed RAM
- NVIDIA GeForce RTX 4080 Laptop GPU
- Approximately 12 GB GPU memory
- Python 3.12.16
- PyTorch 2.11.0+cu128
- Ultralytics 8.4.220
- NVIDIA driver 592.00

## Dataset preparation

CrowdHuman was prepared using a fixed random seed of 42.

The selected dataset contained:

- 5,000 training images
- 1,000 validation images
- 117,190 retained training person annotations
- 22,512 retained validation person annotations

Full-body pedestrian boxes were converted to normalized
YOLO bounding-box annotations. Ignored and non-person
annotations were excluded. Boxes were clipped to image
boundaries where required.

## Model training

Three custom models were initialized from pretrained weights.

- 40 epochs per model
- Image size: 640
- Optimizer: AdamW
- Initial learning rate: 0.002
- Weight decay: 0.0005
- Momentum: 0.9
- Batch sizes: Nano 16, Small 16, Medium 8
- Nominal batch size: 64
- Warm-up: 3 epochs
- Mosaic disabled for the final 10 epochs
- Automatic mixed precision enabled
- Random seed: 42
- Deterministic training requested

Best checkpoints were retained for evaluation.

The saved training configuration is the authoritative
record of all training arguments.

## Detection and counting evaluation

All six models were evaluated on the same 1,000 prepared
CrowdHuman validation images.

- Image size: 640
- Batch size: 8
- Person class only
- FP32 backend
- Prediction confidence threshold: 0.001
- Operational counting confidence threshold: 0.25
- Requested maximum detections: 500

Detection AP was calculated using confidence-ordered
one-to-one matching and 101-point interpolated precision.

IoU thresholds ranged from 0.50 to 0.95 in steps of 0.05.

Counting evaluation included MAE, RMSE, signed error and
normalized absolute error.

## Crowd-size evaluation

Images were grouped according to ground-truth occupancy:

- 1-10 people
- 11-25 people
- 26-50 people
- 51-100 people
- 101 or more people

These groups represent crowd size, not physical density
measured in people per square metre.

## MOT20 tracking evaluation

Four annotated MOT20 sequences were used as a separate
evaluation dataset:

- MOT20-01
- MOT20-02
- MOT20-03
- MOT20-05

The evaluation covered 8,931 unique frames and
53,586 model-frame evaluations.

Valid occupancy annotations were marked class-1
pedestrians.

ByteTrack was used with the following principal settings:

- High confidence threshold: 0.25
- Low confidence threshold: 0.10
- New track threshold: 0.25
- Track buffer: 30 frames
- Matching threshold: 0.8
- Score fusion enabled

Tracking results were evaluated using TrackEval 1.3.0.

Metrics included HOTA, MOTA, IDF1, detection accuracy,
association accuracy, identity switches and fragmentation.

Combined occupancy metrics were calculated across the
individual frames rather than averaging sequence MAEs.

## Density and movement analysis

Earlier video experiments included:

- Frame occupancy
- Track continuity
- Image-space movement trajectories
- Pixel-based movement speeds
- Spatial occupancy grids
- Smoothed occupancy heatmaps
- Spatiotemporal occupancy analysis
- Synthetic perspective calibration

Physical speed and density require real camera calibration.
The synthetic calibration experiment does not establish
physical measurements for the original videos.

## Hardware benchmarking

Ten configurations were evaluated:

- Six GPU FP32 model configurations
- Two Nano CPU FP32 configurations
- Two Nano GPU FP16 configurations

Each full benchmark used:

- 300 preloaded MOT20-03 images
- Three repetitions
- 20 warm-up predictions per run
- Batch size: 1
- Image size: 640
- Confidence threshold: 0.25
- Requested maximum detections: 500
- 15-second cooldown between runs
- Rotated configuration ordering

There were 30 benchmark runs and 9,000 measured
frame evaluations.

The timing excludes image decoding, tracking,
visualization and video encoding.

GPU operations were synchronized for latency measurement.

Resource monitoring used psutil and NVIDIA-SMI.
GPU energy was estimated by integrating sampled power
and extrapolating over the measured interval.

The requested PyTorch intra-operation thread count was 16.
Ultralytics CPU device selection reduced this to eight.
Subsequent GPU runs inherited the reduced setting.

The effective inter-operation thread count remained 16.

## Source of truth

The original CSV and JSON files remain authoritative.
This document is a project methodology summary and should
be checked against the original configurations and scripts
before final academic submission.
