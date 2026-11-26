# DRIVER MIND
## A Lightweight Temporal Multi-Task Framework for Driver State Monitoring

DRIVER MIND is a deep learning-based driver monitoring system that uses RGB video to jointly identify three important driver states: **drowsiness, distraction, and gaze/attention**. The framework combines lightweight spatial feature extraction with temporal modelling to support efficient, multi-task driver state monitoring.

## 1. Project Overview

Driver monitoring systems are important for improving road safety by identifying changes in driver behaviour and attention. However, developing separate deep learning models for each monitoring task can increase computational requirements and model complexity.

DRIVER MIND addresses this challenge through a shared multi-task learning architecture that uses a common feature extraction and temporal modelling pipeline for three driver monitoring tasks.

## 2. Objectives

- Develop a lightweight RGB-based driver monitoring framework.
- Jointly perform drowsiness detection, distraction recognition, and gaze estimation.
- Capture spatial and temporal information from video sequences.
- Compare Multi-Task Learning (MTL) against independent Single-Task Learning (STL) models.
- Evaluate predictive performance, computational efficiency, and task interactions.

## 3. Proposed Architecture

The framework consists of the following components:

1. **Input:** RGB video frames.
2. **Spatial Feature Extraction:** MobileNetV3-Small extracts lightweight visual features from individual frames.
3. **Temporal Modelling:** A Temporal Transformer captures dependencies across consecutive video frames.
4. **Shared Representation:** The learned temporal features are shared across all three tasks.
5. **Task-Specific Heads:** Three separate output heads perform the respective predictions.

### Architecture Flow

```text
       RGB Video Frames
               |
               v
       MobileNetV3-Small
       (Shared CNN Backbone)
               |
               v
       Temporal Transformer
               |
               v
       Shared Representation
               |
       +-------+-------+
       |       |       |
       v       v       v
   Drowsiness Distraction Gaze/
   Detection  Recognition Attention
       |       |       |
       v       v       v
    Output   Output   Output
```

## 4. Tasks

- **Drowsiness Detection:** Identifies drowsy and alert driver states.
- **Distraction Recognition:** Recognises driver distraction and behaviour categories.
- **Gaze Estimation:** Identifies the driver's gaze direction and attention.

## 5. Dataset

The project uses the **Driver Monitoring Dataset (DMD)** as its primary dataset.

- Input modality: RGB video.
- Data used: RGB face video sequences and corresponding annotations.
- Tasks: Drowsiness, distraction, and gaze/attention.
- Preprocessing includes frame extraction, sequence preparation, and label alignment.

## 6. Methodology

The project investigates two learning approaches:

### Multi-Task Learning (MTL)

A single shared model learns representations for all three tasks using a common CNN backbone and Temporal Transformer, followed by three task-specific prediction heads.

### Single-Task Learning (STL)

Three independent models are trained separately, with each model dedicated to one driver monitoring task.

### Comparative Evaluation

The two approaches are compared to study:

- Predictive performance across individual tasks.
- Model parameters and checkpoint storage.
- Inference latency and throughput.
- Benefits and limitations of shared representations.
- Positive transfer and task interference between tasks.

## 7. Experimental Results

### STL V2 vs. MTL V2 — Test Performance

| Task / Metric | STL V2 | MTL V2 |
|---|---:|---:|
| Drowsiness Accuracy | 84.30% | 77.91% |
| Drowsiness Macro F1 | 74.98% | 58.26% |
| Gaze Accuracy | 85.36% | 86.66% |
| Gaze Macro F1 | 77.01% | 83.59% |
| Distraction Micro F1 | 61.37% | 51.71% |
| Distraction Macro F1 | 35.43% | 33.64% |

These results show that the effect of multi-task learning varies across tasks. MTL performs better on the reported gaze metrics, while STL performs better on the reported drowsiness and distraction metrics.

### STL V5 — Efficiency Benchmark

Measured on Apple MPS using batch size 1, eight RGB frames at 224 × 224 resolution, 20 warm-up iterations, and 100 timed iterations.

| Metric | Drowsiness | Gaze | Distraction |
|---|---:|---:|---:|
| Parameters | 6,254,433 | 6,255,010 | 6,260,780 |
| Checkpoint Size | 71.86 MB | 71.86 MB | 71.93 MB |
| Mean Latency | 21.513 ms | 21.503 ms | 20.507 ms |
| Median Latency | 21.363 ms | 20.493 ms | 20.604 ms |
| P95 Latency | 23.349 ms | 31.147 ms | 21.672 ms |
| Throughput | 46.48 | 46.50 | 48.76 |

**Combined STL V5:**
- Total parameters: 18,770,223
- Total checkpoint storage: 215.65 MB
- Estimated sequential latency: 63.523 ms
- Estimated sequential throughput: 15.74 windows/second

*Note: Sequential latency and throughput are estimates obtained by summing the individual model measurements. A separate end-to-end sequential benchmark has not been reported.*

*STL V5 accuracy results and a matching MTL V2 efficiency benchmark are pending. Therefore, the above efficiency measurements should not be treated as a direct STL V5 vs. MTL V2 comparison.*

## 8. Technology Stack

- Python
- PyTorch
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- MobileNetV3-Small
- Transformer-based temporal modelling

## 9. Project Structure

```text
DRIVER_MIND/
├── data/
│   └── processed/
├── checkpoints/
├── scripts/
├── models/
├── README.md
├── requirements.txt
└── .gitignore
```

*The directory structure above is a simplified overview; update it to match the final repository contents.*

## 10. Future Work

- Complete STL V5 predictive performance evaluation.
- Conduct a comparable MTL and STL efficiency benchmark.
- Investigate task interference and positive transfer.
- Improve performance on challenging distraction categories.
- Explore further model optimisation for real-time deployment.

## 11. Project Novelty

A lightweight RGB-based temporal multi-task framework that shares MobileNetV3-Small and a Temporal Transformer across drowsiness, distraction, and gaze tasks, while evaluating predictive performance, computational efficiency, and task interactions against independent single-task models.

---

**Project:** DRIVER MIND  
**Research Area:** Deep Learning, Computer Vision, Temporal Modelling, Multi-Task Learning, Driver Monitoring
