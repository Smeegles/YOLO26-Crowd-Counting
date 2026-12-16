\# Examining YOLO26 and Its Built-in Counting and Tracking Solutions for Crowd Counting



CPS843 — Computer Vision  

Group 25



\*\*Authors:\*\* Kyle Dattoo and Artemis Lee



\## 1. Project Overview



This project investigates the effectiveness of YOLO26 for pedestrian detection, crowd counting, multi-object tracking, occupancy analysis, and computationally efficient crowd monitoring.



The experimental study compares six model configurations:



\- Pretrained YOLO26 Nano

\- Pretrained YOLO26 Small

\- Pretrained YOLO26 Medium

\- CrowdHuman-trained YOLO26 Nano

\- CrowdHuman-trained YOLO26 Small

\- CrowdHuman-trained YOLO26 Medium



The objective is to characterize the trade-offs between detection accuracy, counting accuracy, tracking performance, computational requirements, and suitability for resource-constrained deployment.



\## 2. Research Questions



1\. How does crowd-specific training affect detection and counting accuracy?

2\. How do different YOLO26 model sizes perform in increasingly crowded scenes?

3\. How does ByteTrack affect occupancy estimation and pedestrian tracking?

4\. What are the computational costs associated with training and inference?

5\. Which model provides the most suitable accuracy-efficiency trade-off?



\## 3. Experimental Scope



The project includes:



\- Pedestrian detection and video counting.

\- Video-processing performance profiling and optimization.

\- Multi-object tracking using ByteTrack.

\- Image-space movement and occupancy analysis.

\- Spatial, temporal, and spatiotemporal crowd analysis.

\- Synthetic perspective transformation demonstrations.

\- CrowdHuman dataset preparation and custom model training.

\- Detection and counting evaluation.

\- MOT20 tracking evaluation using TrackEval.

\- CPU, GPU, FP32, and FP16 inference benchmarking.

\- Consolidated experimental tables and publication-quality figures.



\## 4. Repository Structure



| Path                        | Description                                                 |

|-----------------------------|-------------------------------------------------------------|

| `scripts/`                  | Thirty Python scripts covering the experimental workflow    |

| `results/documentation/`    | Methodology, findings, limitations, and figure descriptions |

| `results/tables/`           | Consolidated experimental results                           |

| `results/figures/png/`      | High-resolution raster figures                              |

| `results/figures/pdf/`      | Vector PDF figures                                          |

| `results/verification/`     | Verification manifests and source snapshots                 |

| `verify\_environment.py`     | Initial environment verification utility                    |

| `requirements.txt`          | Final Python package inventory                              |

| `environment.yml`           | Final Conda environment specification                       |

| `conda-win-64-explicit.txt` | Explicit Windows Conda package inventory                    |

| `environment\_packages.txt`  | Installed package information                               |

| `gpu\_environment.txt`       | GPU and driver information                                  |



Raw datasets, demonstration media, model checkpoints, and large intermediate experiment outputs are intentionally excluded.



\## 5. Experimental Hardware



| Component               | Specification                      |

|-------------------------|------------------------------------|

| Operating system        | Windows 11                         |

| Processor               | AMD Ryzen 9 7945HX                 |

| CPU cores / threads     | 16 / 32                            |

| Graphics processor      | NVIDIA GeForce RTX 4080 Laptop GPU |

| GPU memory              | 12 GB                              |

| System memory           | 32 GB DDR5                         |

| Storage                 | NVMe SSDs                          |

| Development environment | Spyder and Miniforge               |



CPU-only experiments were performed on the workstation processor. No physical Raspberry Pi or other embedded device was benchmarked.



\## 6. Software Environment



| Component    | Version      |

|--------------|--------------|

| Python       | 3.12.16      |

| PyTorch      | 2.11.0+cu128 |

| Torchvision  | 0.26.0+cu128 |

| CUDA runtime | 12.8         |

| Ultralytics  | 8.4.220      |

| OpenCV       | 5.1.0.95     |

| NumPy        | 2.5.4        |

| SciPy        | 1.18.1       |

| Pandas       | 3.1.2        |

| Matplotlib   | 3.11.2       |

| LAP          | 0.5.14       |

| TrackEval    | 1.3.0        |

| PyCOCOTools  | 2.0.11       |



The complete package inventory is provided in `requirements.txt`.



\### 6.1 Environment Setup



Install Miniforge or another compatible Conda distribution.



Create and activate the environment:



```cmd

conda create -n yolo26 python=3.12.16 pip -c conda-forge

conda activate yolo26

```



Install the CUDA-enabled PyTorch packages:



```cmd

python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128

```



Install the remaining dependencies:



```cmd

python -m pip install -r requirements.txt

```



Verify dependency consistency:



```cmd

python -m pip check

```



Verify CUDA availability:



```cmd

python -c "import torch; print(torch.\_\_version\_\_); print(torch.version.cuda); print(torch.cuda.is\_available())"

```



The original environment combines Conda-installed and pip-installed packages. The supplied exports document the experimental environment but are not a guaranteed cross-platform lockfile.



The reconstruction procedure has not been independently tested in a fresh environment. Compatible NVIDIA hardware, drivers, and package availability are required for GPU reproduction.



\## 7. Datasets



\### 7.1 CrowdHuman



CrowdHuman was used for crowd-specific pedestrian detector training and validation.



A deterministic subset was prepared using random seed 42:



\- Training images: 5,000

\- Validation images: 1,000

\- Training pedestrian annotations: 117,190

\- Validation pedestrian annotations: 22,512



Full-body pedestrian bounding boxes were converted into YOLO format. Ignored and non-person annotations were excluded, and bounding boxes were clipped to image boundaries where necessary.



The validation subset was used for checkpoint selection and subsequent detection evaluation. It is therefore not an independent test set.



Dataset information:



https://www.crowdhuman.org/



\### 7.2 MOT20



The four annotated MOT20 training sequences were used as a separate evaluation dataset:



| Sequence | Frames |

|----------|-------:|

| MOT20-01 | 429    |

| MOT20-02 | 2,782  |

| MOT20-03 | 2,405  |

| MOT20-05 | 3,315  |

| Total    | 8,931  |



These sequences contain 1,134,614 valid pedestrian observations under the occupancy ground-truth filtering procedure.



MOT20 was not used to train the custom detectors.



Tracking results were evaluated locally using TrackEval. They are not official MOTChallenge leaderboard submissions.



Dataset information:



https://motchallenge.net/data/MOT20/



Datasets must be obtained separately in accordance with their applicable access and usage conditions.



\## 8. Experimental Workflow



| Scripts | Purpose                                                           |

|---------|-------------------------------------------------------------------|

| 01–02   | Initial pedestrian detection and benchmarking                     |

| 03–06   | Video counting, profiling, and optimization                       |

| 07–10   | Tracking, diagnostics, trajectories, and data export              |

| 11–16   | Occupancy, heatmaps, perspective, and analysis verification       |

| 17–19   | Dataset extraction, preparation, and verification                 |

| 20–22   | Pilot training, full training, and thermal monitoring utility     |

| 23–24   | Model verification and detection/counting evaluation              |

| 25–27   | MOT20 annotation verification, tracking, and TrackEval evaluation |

| 28      | CPU/GPU and precision benchmarking                                |

| 29      | Consolidation of experimental results                             |

| 30      | Final figure generation                                           |



The scripts represent successive stages of the research workflow rather than a single automated application.



Some scripts require previously generated outputs, dataset files, model weights, or manually selected execution modes. Review the configuration sections before running each script.



\## 9. Reproduction Paths



The original experiments used two storage locations:



```text

C:\\Dev\\Projects\\YOLO26

D:\\YOLO26

```



The C: drive contains the Python scripts and development files.



The D: drive contains:



```text

D:\\YOLO26\\

&#x20;   datasets\\

&#x20;       raw\\

&#x20;       prepared\\

&#x20;   models\\

&#x20;       pretrained\\

&#x20;       custom\\

&#x20;   runs\\

&#x20;       training\\

&#x20;       evaluation\\

&#x20;       final\_analysis\\

```



Several scripts contain absolute paths corresponding to this layout. Reproducing the original directory structure or adapting the path configuration is necessary.



Historical run identifiers are retained in the original scripts and research records.



The original scripts are preserved to maintain experimental provenance. Editing scripts or configuration files may invalidate existing SHA-256 fingerprints or resume checks.



The final consolidated results are provided in the repository so that the principal findings can be inspected without rerunning training or inference.



\## 10. Training Configuration



All three custom model sizes were trained using a fixed 40-epoch budget.



| Parameter                | Setting |

|--------------------------|---------|

| Image size               | 640     |

| Epochs                   | 40      |

| Nano batch size          | 16      |

| Small batch size         | 16      |

| Medium batch size        | 8       |

| Optimizer                | AdamW   |

| Initial learning rate    | 0.002   |

| Random seed              | 42      |

| Mixed-precision training | Enabled |

| Maximum detections       | 500     |

| Data loader workers      | 4       |



The complete methodology and experiment configuration records are provided in the results directory.



\## 11. Principal Experimental Results



| Model		    | CrowdHuman AP50–95 (%) | CrowdHuman counting MAE | MOT20 HOTA (%) | MOT20 IDF1 (%) | MOT20 tracking count MAE | GPU FP32 detection FPS |

|-------------------|-----------------------:|------------------------:|---------------:|---------------:|-------------------------:|-----------------------:|

| Pretrained Nano   | 24.180 		     | 12.749                  | 14.362         | 16.809         | 109.616                  | 106.600                |

| Custom Nano       | 47.282                 | 4.933                   | 46.898         | 57.907         | 18.580                   | 107.866                |

| Pretrained Small  | 26.040                 | 11.718                  | 14.191         | 14.936         | 113.190                  | 102.873                |

| Custom Small      | 51.487                 | 4.578                   | 50.971         | 63.032         | 17.423                   | 103.666                |

| Pretrained Medium | 26.891                 | 11.035                  | 14.844         | 15.193         | 112.554                  | 92.465                 |

| Custom Medium     | 53.869                 | 4.495                   | 51.539         | 64.272         | 21.941                   | 89.920                 |



The detection AP values were calculated using the project's evaluation implementation and should not be interpreted as official CrowdHuman benchmark scores.



GPU FPS values refer to the controlled, preloaded-image detection benchmark. They exclude video decoding, tracking, display, and video encoding.



\### 11.1 Model Selection



Within the evaluated configurations:



\- Custom Nano provides the highest measured GPU FP32 detection throughput and is a candidate for resource-constrained deployment.

\- Custom Small provides the strongest overall occupancy-counting trade-off, including the lowest combined MOT20 tracking count MAE.

\- Custom Medium provides the highest CrowdHuman detection AP50–95, combined MOT20 HOTA, and IDF1.



These recommendations are specific to the evaluated datasets, hardware, and experimental settings.



\## 12. Results and Documentation



Recommended starting points:



\- \[Experimental methodology](results/documentation/experimental\_methodology.md)

\- \[Research findings](results/documentation/research\_findings.md)

\- \[Experimental limitations](results/documentation/limitations.md)

\- \[Master model comparison](results/tables/master\_model\_comparison.csv)

\- \[Figure index](results/documentation/figure\_index.md)

\- \[Experiment index](results/documentation/experiment\_index.json)

\- \[Report writer guide](results/documentation/report\_writer\_guide.md)



The final research package includes 12 consolidated CSV tables and 15 figures, with each figure available in PNG and PDF format.



Verification records and source snapshots are included for experimental traceability.



\## 13. Limitations



\- The CrowdHuman validation subset is not an independent test set.

\- The custom detection evaluation is not an official benchmark implementation.

\- Ignored annotation handling and maximum detection limits may influence results.

\- Crowd-size categories describe pedestrian counts rather than calibrated physical density.

\- Image-space movement measurements do not directly represent physical walking speeds.

\- Perspective calibration was demonstrated using synthetic geometry.

\- CPU-only workstation performance does not establish embedded-device performance.

\- Hardware benchmark repetitions reuse the same image sequence.

\- GPU energy estimates are based on sampled GPU power, not total system energy.

\- FP16 results are specific to the evaluated hardware and software configuration.

\- Exact environment reconstruction and cross-platform reproduction remain unverified.



Additional details are available in `results/documentation/limitations.md`.



\## 14. Third-Party Resources



The project uses the following principal third-party resources:



\- Ultralytics YOLO26: https://github.com/ultralytics/ultralytics

\- ByteTrack: https://github.com/ifzhang/ByteTrack

\- TrackEval: https://github.com/JonathonLuiten/TrackEval

\- CrowdHuman: https://www.crowdhuman.org/

\- MOT20: https://motchallenge.net/data/MOT20/

\- PyTorch: https://pytorch.org/

\- OpenCV: https://opencv.org/



Third-party software, datasets, and model weights remain subject to their respective licenses and usage conditions.



\## 15. Project Contributions



\*\*Kyle Dattoo:\*\* Development environment setup, experimental implementation, model training, evaluation, benchmarking, result consolidation, and figure generation.



\*\*Artemis Lee:\*\* Dataset research, literature research, result consolidation, figure generation, report preparation, and Development environment setup.



Final contribution descriptions should correspond to the completed academic submission.



\## 16. Licensing and Distribution



This repository is prepared for academic research and evaluation.



No redistribution rights are granted for third-party datasets, model weights, or demonstration media. These materials are excluded from the repository.



Project-specific licensing and distribution conditions must be established before public release.

