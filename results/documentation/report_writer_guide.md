# Report Writer Guide

This directory contains supporting research evidence,
not a finished academic paper.

## Recommended report organization

1. Introduction and research questions
2. Related work
3. Dataset preparation and technical methodology
4. Training and experimental evaluation
5. Detection, counting and tracking comparisons
6. Hardware efficiency and deployment trade-offs
7. Limitations and conclusion
8. Member contributions and references

## Primary numerical sources

- master_model_comparison.csv
- training_comparison.csv
- crowd_size_comparison.csv
- tracking_comparison.csv
- hardware_comparison.csv
- custom_training_improvements.csv

## Supporting documentation

- experimental_methodology.md
- research_findings.md
- limitations.md
- experiment_index.json

## Reporting conventions

CrowdHuman AP, precision, recall and F1 are stored as
fractions in the master table. Multiply by 100 when
presenting them as percentages.

TrackEval percentage metrics are already expressed on
a 0-100 scale.

Counting MAE and RMSE are expressed in people per frame
or image.

A positive improvement_percent indicates a change in
the preferred direction for that metric.

Missing local training measurements for pretrained
models are not zero-cost training measurements.

Hardware throughput refers to the specific timing
boundaries described in the methodology.

## Academic preparation

Use the source configurations and original experiment
files to verify important methodological details.

Add appropriate references for YOLO26, CrowdHuman,
MOT20, ByteTrack, TrackEval and other third-party work.

Write the final paper in the authors' own words.

The consolidated documentation is an evidence package
and does not replace the assignment requirements.
