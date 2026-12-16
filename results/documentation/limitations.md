# Experimental Limitations

## Dataset independence

The prepared CrowdHuman validation subset was used during
training and checkpoint selection. Its evaluation results
are not an independent held-out test-set estimate.

MOT20 provides a separate dataset evaluation, using its
annotated training sequences. These are not official
MOTChallenge test leaderboard results.

## Annotation handling

Ignored CrowdHuman annotations were excluded from the
converted YOLO labels. Standard YOLO training and the
custom detection evaluation do not necessarily reproduce
official ignore-region handling.

The requested maximum detection count may also influence
evaluation in extremely crowded scenes.

## Detection evaluation

The custom AP implementation is not claimed to be
identical to official CrowdHuman or COCO evaluation.

Training validation mAP and the separately implemented
detection evaluation AP should be reported distinctly.

## Crowd size and physical density

People per image is not equivalent to people per square
metre. Image-space movement speeds are not physical
speeds without camera calibration.

The largest CrowdHuman crowd-size group contains only
18 images, limiting confidence in comparisons for that
group.

## Tracking interpretation

A low identity-switch count does not necessarily indicate
better tracking. Models with poor detection recall have
fewer opportunities to produce identity switches.

TrackEval preprocessing and raw occupancy counting use
different evaluation procedures.

## Hardware generalizability

CPU-only inference was tested on a Ryzen 9 laptop.
Performance on Raspberry Pi or other edge devices
was not measured.

## Timing boundaries

Batch detection throughput, detection-only hardware
benchmark throughput and full tracking throughput are
different measurements and must not be treated as
interchangeable.

The hardware benchmark excludes decoding, tracking,
visualization and encoding.

## Thread configuration

The first six GPU FP32 runs used 16 intra-operation
threads. All subsequent runs used eight after CPU
device selection changed the PyTorch setting.

This is a potential execution-order confounding factor.

## Resource measurements

GPU memory reported by NVIDIA-SMI includes allocations
outside PyTorch and background system activity.

PyTorch allocated memory is not total GPU memory usage.

Process RAM includes Python, loaded models and
preloaded images. It is not model-only memory.

GPU power was sampled rather than measured continuously.
Short benchmark runs contain relatively few samples.

Estimated GPU energy excludes CPU, display and other
system energy consumption.

GPU background energy during CPU inference is not
CPU inference energy.

CPU temperature was not recorded during the benchmark.

## Statistical confidence

Hardware configurations were repeated three times.
The same 300 frames were used in each repetition.

These repetitions measure execution repeatability,
not independent sampling of crowd scenes.

Training was performed once per model size. No formal
statistical significance tests were performed.

The findings should therefore be described as observed
experimental results rather than universal guarantees.
