# Principal Research Findings

## Effect of custom training

### Nano

- CrowdHuman AP50-95: 24.18% to 47.28%.
- CrowdHuman counting MAE reduction: 61.31%.
- MOT20 tracking MAE reduction: 83.05%.
- MOT20 HOTA: 14.362 to 46.898.

### Small

- CrowdHuman AP50-95: 26.04% to 51.49%.
- CrowdHuman counting MAE reduction: 60.93%.
- MOT20 tracking MAE reduction: 84.61%.
- MOT20 HOTA: 14.191 to 50.971.

### Medium

- CrowdHuman AP50-95: 26.89% to 53.87%.
- CrowdHuman counting MAE reduction: 59.27%.
- MOT20 tracking MAE reduction: 80.51%.
- MOT20 HOTA: 14.844 to 51.539.

## Model deployment trade-offs

### Custom Nano

- GPU FP32 benchmark throughput: 107.866 FPS.
- MOT20 tracking MAE: 18.580 people.
- Candidate for resource-constrained deployment.

### Custom Small

- GPU FP32 benchmark throughput: 103.666 FPS.
- MOT20 tracking MAE: 17.423 people.
- MOT20 MOTA: 72.879%.
- Candidate for balanced crowd monitoring.

### Custom Medium

- CrowdHuman AP50-95: 53.87%.
- MOT20 HOTA: 51.539%.
- MOT20 IDF1: 64.272%.
- Candidate when detection and identity metrics are prioritized.

## Interpretation

These recommendations depend on the evaluated workloads and deployment objectives.

Consult limitations.md before making broader performance or generalization claims.
