# Final Research Figure Index

All figures are available as 300 DPI PNG and vector PDF files.

The suggested captions are supporting notes and should be adapted by the report authors.

## 01_training_validation_map

**Title:** Training validation mAP

**Suggested caption:** Validation mAP50 and mAP50-95 across 40 training epochs for YOLO26 Nano, Small and Medium. The vertical dotted line marks the transition to the final ten epochs without mosaic augmentation.

**Interpretation note:** The curves describe validation performance under a fixed training budget. They do not establish independent test-set performance or prove complete convergence.

**Source tables:**

- training_epoch_results.csv

- PNG: `figures\png\01_training_validation_map.png`
- PDF: `figures\pdf\01_training_validation_map.pdf`

## 02_training_validation_losses

**Title:** Training and validation losses

**Suggested caption:** Training and validation bounding-box and classification losses across the 40-epoch training budget.

**Interpretation note:** Changes near epoch 31 coincide with the mosaic schedule transition. This does not establish a causal relationship.

**Source tables:**

- training_epoch_results.csv

- PNG: `figures\png\02_training_validation_losses.png`
- PDF: `figures\pdf\02_training_validation_losses.pdf`

## 03_detection_accuracy

**Title:** Pretrained and custom detection accuracy

**Suggested caption:** Detection AP50 and AP50-95 for six YOLO26 models evaluated on 1,000 prepared CrowdHuman validation images.

**Interpretation note:** AP is calculated by the project's custom evaluation implementation. The validation subset was also used for checkpoint selection.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\03_detection_accuracy.png`
- PDF: `figures\pdf\03_detection_accuracy.pdf`

## 04_crowdhuman_counting_error

**Title:** CrowdHuman counting errors

**Suggested caption:** Occupancy counting MAE and RMSE for pretrained and custom models at a confidence threshold of 0.25.

**Interpretation note:** Lower values indicate smaller counting errors.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\04_crowdhuman_counting_error.png`
- PDF: `figures\pdf\04_crowdhuman_counting_error.pdf`

## 05_counting_by_crowd_size

**Title:** Counting performance by crowd size

**Suggested caption:** Counting MAE across five ground-truth occupancy categories. Sample counts are shown beneath each category.

**Interpretation note:** Crowd size is not physical density. The largest category contains only 18 images. Both panels use the same vertical scale.

**Source tables:**

- crowd_size_comparison.csv

- PNG: `figures\png\05_counting_by_crowd_size.png`
- PDF: `figures\pdf\05_counting_by_crowd_size.pdf`

## 06_mot20_tracking_metrics

**Title:** MOT20 tracking accuracy

**Suggested caption:** Combined HOTA, MOTA and IDF1 across four annotated MOT20 sequences for pretrained and custom YOLO26 models using ByteTrack.

**Interpretation note:** These are local TrackEval results on annotated MOT20 training sequences, not official test leaderboard scores.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\06_mot20_tracking_metrics.png`
- PDF: `figures\pdf\06_mot20_tracking_metrics.pdf`

## 07_detection_vs_tracking_counting

**Title:** Detection and tracking occupancy errors

**Suggested caption:** Combined MOT20 occupancy MAE using frame-level detections and ByteTrack tracking outputs.

**Interpretation note:** Panels use different vertical scales to expose within-group differences. Combined errors are calculated across all 8,931 frames.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\07_detection_vs_tracking_counting.png`
- PDF: `figures\pdf\07_detection_vs_tracking_counting.pdf`

## 08_training_costs

**Title:** Custom model training costs

**Suggested caption:** Training subprocess duration and estimated GPU energy for the three 40-epoch custom training runs.

**Interpretation note:** Energy estimates are based on sampled GPU power and exclude CPU and other system energy consumption.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\08_training_costs.png`
- PDF: `figures\pdf\08_training_costs.pdf`

## 09_model_complexity

**Title:** Model parameter counts and checkpoint sizes

**Suggested caption:** Parameter counts and saved checkpoint sizes for pretrained and custom YOLO26 models.

**Interpretation note:** Checkpoint storage is not equivalent to inference memory usage.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\09_model_complexity.png`
- PDF: `figures\pdf\09_model_complexity.pdf`

## 10_gpu_fp32_performance

**Title:** GPU FP32 detection performance

**Suggested caption:** Mean detection-only throughput and mean per-run P95 latency across three 300-frame benchmark repetitions. Throughput error bars indicate one sample standard deviation.

**Interpretation note:** Timing excludes image decoding, tracking, display and encoding. The 25 FPS line is the source frame rate, not a measured live pipeline rate.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\10_gpu_fp32_performance.png`
- PDF: `figures\pdf\10_gpu_fp32_performance.pdf`

## 11_cpu_gpu_precision_comparison

**Title:** Nano CPU, GPU and precision comparison

**Suggested caption:** Pretrained and custom Nano inference performance using CPU FP32, GPU FP32 and GPU FP16. Error bars represent one sample standard deviation across three repetitions.

**Interpretation note:** CPU results apply to the tested Ryzen 9 workstation. Thread configuration changed during the experiment, limiting causal interpretation of precision differences.

**Source tables:**

- hardware_comparison.csv

- PNG: `figures\png\11_cpu_gpu_precision_comparison.png`
- PDF: `figures\pdf\11_cpu_gpu_precision_comparison.pdf`

## 12_gpu_resource_requirements

**Title:** GPU inference resource requirements

**Suggested caption:** Peak allocated and total GPU memory, mean sampled GPU power and estimated GPU energy per frame during the FP32 detection benchmark.

**Interpretation note:** Memory peaks are maxima across repetitions. Total GPU memory includes background and non-PyTorch allocations. Energy estimates use sparse sampled power measurements.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\12_gpu_resource_requirements.png`
- PDF: `figures\pdf\12_gpu_resource_requirements.pdf`

## 13_accuracy_speed_tradeoffs

**Title:** Accuracy and speed trade-offs

**Suggested caption:** Model accuracy versus GPU FP32 detection throughput. Panel (a) combines CrowdHuman AP with MOT20-03 benchmark throughput. Panel (b) uses counting MAE and throughput from the same benchmark workload. P denotes pretrained and C denotes custom.

**Interpretation note:** Panel (a) is a cross-workload comparison. Panel (b) is a same-workload comparison. Neither represents complete live tracking pipeline performance.

**Source tables:**

- master_model_comparison.csv

- PNG: `figures\png\13_accuracy_speed_tradeoffs.png`
- PDF: `figures\pdf\13_accuracy_speed_tradeoffs.pdf`

## 14_custom_training_improvements

**Title:** Relative improvements from custom training

**Suggested caption:** Relative improvements from custom training compared with matched pretrained model sizes. Positive values indicate increased accuracy or reduced counting error.

**Interpretation note:** Relative percentages are not percentage point changes. Large relative HOTA gains partly reflect low pretrained baselines.

**Source tables:**

- custom_training_improvements.csv

- PNG: `figures\png\14_custom_training_improvements.png`
- PDF: `figures\pdf\14_custom_training_improvements.pdf`

## 15_fp16_count_agreement

**Title:** FP32 and FP16 counting agreement

**Suggested caption:** Frame-level count agreement and mean absolute count difference between GPU FP32 and GPU FP16 Nano inference, averaged across three paired repetitions.

**Interpretation note:** Count agreement does not establish identical bounding boxes, confidence scores or detection identities. The same 300 frames were reused in each repetition.

**Source tables:**

- precision_agreement.csv

- PNG: `figures\png\15_fp16_count_agreement.png`
- PDF: `figures\pdf\15_fp16_count_agreement.pdf`

## Suggested report selection

For a short IEEE conference report, prioritize:

- Figure 01: Training validation mAP
- Figure 03: Detection accuracy
- Figure 05: Counting by crowd size
- Figure 06: MOT20 tracking metrics
- Figure 11: CPU/GPU precision comparison
- Figure 13: Accuracy and speed trade-offs

Use the remaining figures as supporting evidence or supplementary material.

Do not include every figure merely because it was generated.
