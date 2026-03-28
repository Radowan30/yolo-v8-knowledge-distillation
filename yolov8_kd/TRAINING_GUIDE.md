# YOLOv8 Knowledge Distillation — Training Guide

A complete step-by-step guide for running knowledge distillation from YOLOv8m (teacher) to YOLOv8n (student) on the HRI PCB defect dataset. No deep ML experience required.

---

## Table of Contents

1. [What is Knowledge Distillation?](#1-what-is-knowledge-distillation)
2. [Project Files Overview](#2-project-files-overview)
3. [Setup](#3-setup)
4. [Configure the Dataset](#4-configure-the-dataset)
5. [Run Knowledge Distillation Training](#5-run-knowledge-distillation-training)
6. [Understand the Training Output](#6-understand-the-training-output)
7. [Evaluate Your Model](#7-evaluate-your-model)
8. [Run Ablation Experiments](#8-run-ablation-experiments)
9. [Interpret the Results](#9-interpret-the-results)
10. [Troubleshooting](#10-troubleshooting)
11. [Quick Reference](#11-quick-reference)

---

## 1. What is Knowledge Distillation?

### The simple idea

Imagine a senior expert (the **teacher**) and a junior trainee (the **student**).

- If the trainee only learns from a textbook (ground truth labels), they learn *what* the answer is.
- But if they also observe *how* the expert thinks — their confidence, their uncertainty, the relationships they notice between categories — they learn much more, much faster.

**Knowledge Distillation** is exactly this: the student model learns from both the ground truth labels **and** the teacher model's soft predictions.

### Why we need it for PCB defects

| Model | Speed | Accuracy | Deploy? |
|-------|-------|----------|---------|
| YOLOv8m (teacher) | 98 FPS | High mAP | Too slow for real-time |
| YOLOv8n (student, no KD) | 463 FPS | Lower mAP | Fast, but misses small defects |
| YOLOv8n (student, with KD) | ~463 FPS | **Improved mAP** | **Best of both worlds** |

The goal is to make the small, fast model smarter — **without making it bigger or slower**.

### The three loss components

The student is trained with a combined loss:

```
Total Loss = α × Detection Loss  +  β × Logit KD Loss  +  γ × Feature KD Loss
```

| Component | Symbol | What it does |
|-----------|--------|--------------|
| **Detection Loss** | α = 0.7 | Standard YOLO loss: correct bounding boxes and class predictions |
| **Logit KD Loss** | β = 0.2 | KL divergence: student learns teacher's confidence distribution |
| **Feature KD Loss** | γ = 0.1 | MSE loss: student's internal features mimic teacher's features |

### Temperature scaling

The teacher's predictions are "softened" using a temperature parameter T:
- **T=1**: Standard predictions (sharp, confident)
- **T=4**: Softer predictions — more information is shared (recommended)
- **T=8**: Very soft — may lose signal

---

## 2. Project Files Overview

```
yolov8_kd/
├── data/
│   └── pcb_defect.yaml    ← Dataset config (you set the path here)
│
├── kd_losses.py           ← KD loss functions (logit + feature KD)
├── kd_trainer.py          ← Custom trainer with KD injected into training loop
│
├── train_kd.py            ← MAIN SCRIPT: run this to train with KD
├── run_ablation.py        ← Run all 7 ablation experiments
├── evaluate.py            ← Evaluate any model checkpoint
│
├── requirements.txt       ← Python dependencies
└── TRAINING_GUIDE.md      ← This file
```

**You only need to edit two files:**
1. `data/pcb_defect.yaml` — set your dataset path
2. `train_kd.py` — set your teacher checkpoint path

---

## 3. Setup

### Requirements

- Python 3.8 or newer
- NVIDIA GPU (RTX 5000 or similar, 8GB+ VRAM recommended)
- CUDA installed and working

### Install dependencies

Open a terminal in the `yolov8_kd/` folder and run:

```bash
pip install -r requirements.txt
```

This installs:
- `ultralytics` — YOLOv8 framework
- `torch` / `torchvision` — PyTorch
- `pandas`, `matplotlib` — for results tables and plots
- `numpy` — numerical operations

### Verify GPU is working

```bash
python -c "import torch; print('GPU available:', torch.cuda.is_available()); print('GPU name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

Expected output:
```
GPU available: True
GPU name: NVIDIA RTX 5000
```

---

## 4. Configure the Dataset

### Step 1: Open `data/pcb_defect.yaml`

Find this line and change the path to where your PCB dataset is located:

```yaml
path: /path/to/your/pcb_dataset   # <-- CHANGE THIS
```

**Examples:**
```yaml
path: /home/username/datasets/HRI_PCB
path: /data/pcb_dataset
path: /mnt/storage/PCB_defect_data
```

### What your dataset folder should look like

```
your_pcb_dataset/
├── images/
│   ├── train/    ← training images (.jpg or .png)
│   ├── val/      ← validation images
│   └── test/     ← test images
└── labels/
    ├── train/    ← YOLO format labels (.txt)
    ├── val/      ← YOLO format labels
    └── test/     ← YOLO format labels
```

Each `.txt` label file has one line per object:
```
class_id  x_center  y_center  width  height
```
(all values normalized 0–1)

### Verify the dataset loads correctly

```bash
python -c "
from ultralytics.data.utils import check_det_dataset
check_det_dataset('data/pcb_defect.yaml')
print('Dataset OK!')
"
```

---

## 5. Run Knowledge Distillation Training

### Step 1: Open `train_kd.py` and set the teacher path

Find this line and change it to the path of your trained YOLOv8m checkpoint:

```python
TEACHER_PATH = "path/to/your/yolov8m_pcb_best.pt"   # <-- CHANGE THIS
```

**Example:**
```python
TEACHER_PATH = "/home/username/runs/detect/yolov8m_pcb/weights/best.pt"
```

### Step 2: (Optional) Adjust training settings

The defaults are well-tuned, but you can adjust:

```python
EPOCHS     = 100   # Training duration (100 is good; use 50 for quick testing)
BATCH_SIZE = 8     # Images per batch (increase to 16 if GPU has >12GB VRAM)
DEVICE     = "0"   # GPU number (use "cpu" if no GPU, but very slow)
```

### Step 3: Run training

```bash
python train_kd.py
```

You will see output like:
```
=================================================================
  YOLOv8 Knowledge Distillation Training
=================================================================
  Teacher model : /path/to/yolov8m_pcb_best.pt
  Dataset       : data/pcb_defect.yaml
  Epochs        : 100
  Batch size    : 8
  Alpha (det)   : 0.7
  Beta  (logit) : 0.2
  Gamma (feat)  : 0.1
  Temperature   : 4.0
=================================================================

Knowledge Distillation Configuration:
  Teacher      : /path/to/yolov8m_pcb_best.pt
  alpha (det)  : 0.7
  beta  (logit): 0.2
  gamma (feat) : 0.1
  temperature  : 4.0

Auto-detecting feature channel dimensions...
  Student channels: [128, 256, 512]
  Teacher channels: [192, 384, 576]
Channel adapter created.

Epoch 1/100: ...
```

### How long will it take?

| GPU | Approx. training time for 100 epochs |
|-----|--------------------------------------|
| RTX 5000 | 2–4 hours |
| RTX 3090 | 1.5–3 hours |
| RTX 4090 | 1–2 hours |

---

## 6. Understand the Training Output

### Progress bar (per epoch)

```
Epoch 10/100  gpu_mem=4.2G  box_loss=1.234  cls_loss=0.567  dfl_loss=0.890  total=2.691
              all  640  640  0.912  0.889  0.952  0.743
```

| Field | Meaning |
|-------|---------|
| `gpu_mem` | GPU memory used |
| `box_loss` | Bounding box regression loss (lower = better) |
| `cls_loss` | Classification loss (lower = better) |
| `dfl_loss` | Distribution focal loss (lower = better) |
| `0.912` | Precision |
| `0.889` | Recall |
| `0.952` | mAP@0.5 |
| `0.743` | mAP@0.5:0.95 (most important metric) |

### Output files

After training completes:

```
runs/kd/kd_training/
├── weights/
│   ├── best.pt    ← Best model (highest val mAP) — USE THIS
│   └── last.pt    ← Final epoch model
├── results.csv    ← Per-epoch training metrics (open in Excel/Python)
├── results.png    ← Plot of training curves
├── confusion_matrix.png
└── args.yaml      ← Full config snapshot
```

**The file you want for deployment: `runs/kd/kd_training/weights/best.pt`**

---

## 7. Evaluate Your Model

### Basic evaluation

```bash
python evaluate.py --weights runs/kd/kd_training/weights/best.pt
```

Example output:
```
============================================================
  EVALUATION RESULTS
============================================================
  Model        : best.pt
  Split        : test
  Model size   : 6.2 MB
------------------------------------------------------------
  mAP50        : 0.9920
  mAP50-95     : 0.7450
  Precision    : 0.9870
  Recall       : 0.9910
------------------------------------------------------------
  FPS          : 461.3
  Inference    : 2.17 ms/image
------------------------------------------------------------
  Per-class AP@0.5:
    missing_hole         0.9920  ██████████████████████████████
    mouse_bite           0.9910  █████████████████████████████
    open_circuit         0.9950  ██████████████████████████████
    short                0.9940  ██████████████████████████████
    spur                 0.9900  █████████████████████████████
    spurious_copper      0.9920  ██████████████████████████████
============================================================
```

### Compare with baseline (before KD)

If you have a baseline YOLOv8n checkpoint (trained without KD), you can compare:

```bash
python evaluate.py \
  --weights runs/ablation/E1_baseline/weights/best.pt \
            runs/kd/kd_training/weights/best.pt
```

This prints a side-by-side comparison table with delta values showing improvement.

### Evaluate on validation split instead of test

```bash
python evaluate.py --weights runs/kd/kd_training/weights/best.pt --split val
```

### Save results to JSON

```bash
python evaluate.py --weights runs/kd/kd_training/weights/best.pt --save my_results.json
```

---

## 8. Run Ablation Experiments

Ablation experiments systematically test how different choices affect performance. This is important for understanding **why** the KD works and **which settings are best**.

### Overview of experiments

| ID | Name | What changes | Purpose |
|----|------|-------------|---------|
| E1 | Baseline | No KD at all | Reference point |
| E2 | Logit KD | KL div only (γ=0) | Test logit KD alone |
| E3 | Feature KD | MSE only (β=0) | Test feature KD alone |
| E4 | Combined KD | Both logit + feature | Best expected config |
| E5a,b,d | Temperature | T = 1, 2, 8 (T=4 → use E4) | Find best temperature |
| E6a,c | Alpha | α = 0.9, 0.5 (α=0.7 → use E4) | Find best balance |
| E7b,c | Teacher size | v8l, v8x (v8m → use E4) | Bigger teacher = better? |

### Step 1: Open `run_ablation.py` and set paths

```python
TEACHER_V8M = "path/to/your/yolov8m_pcb_best.pt"   # <-- REQUIRED
TEACHER_V8L = "path/to/your/yolov8l_pcb_best.pt"   # Optional (E7b)
TEACHER_V8X = "path/to/your/yolov8x_pcb_best.pt"   # Optional (E7c)
```

> **Note:** E7b and E7c require YOLOv8l and YOLOv8x checkpoints trained on the PCB dataset. These take ~6–10 hours each to train. If you only have YOLOv8m, skip E7b and E7c.

### Step 2: Run all experiments (recommended)

This runs E1 through E6c (skips E7b/c which need extra teacher checkpoints):

```bash
python run_ablation.py
```

### Step 3: Run specific experiments only

```bash
# Run only the main 4 experiments
python run_ablation.py --exp E1 E2 E3 E4

# Run only the temperature sweep (T=4 is covered by E4)
python run_ablation.py --exp E5a E5b E5d

# Run a single experiment
python run_ablation.py --exp E4
```

### Step 4: View the results table

Results are saved to `ablation_results.csv` automatically. The table is also printed at the end of the run:

```
==========================================================================================
  ABLATION STUDY RESULTS
==========================================================================================
  Experiment              mAP50  mAP50-95  Precision   Recall     FPS   Size(MB)
  ----------------------------------------------------------------------------------------
  E1_baseline             0.9920    0.6430     0.9830   0.9950   463.5       6.2
  E2_logit_kd             0.9920    0.6820     0.9850   0.9940   462.1       6.2   (+0.0390)
  E3_feature_kd           0.9920    0.6950     0.9840   0.9940   461.8       6.2   (+0.0520)
  E4_combined_kd          0.9920    0.7120     0.9870   0.9960   461.3       6.2   (+0.0690)
  ...
```

The **delta** column shows improvement over the E1 baseline.

### Re-print the results table at any time

```bash
python -c "import run_ablation; run_ablation.print_results_table()"
```

---

## 9. Interpret the Results

### Key metrics explained

| Metric | What it measures | Higher = Better? |
|--------|-----------------|-----------------|
| **mAP50** | Mean Average Precision at IoU threshold 0.5 | Yes |
| **mAP50-95** | mAP averaged over IoU 0.5–0.95 (stricter) | Yes — this is the main metric |
| **Precision** | Of all detections, how many were correct? | Yes |
| **Recall** | Of all real defects, how many were found? | Yes |
| **FPS** | Frames processed per second | Yes — speed |
| **Inference ms** | Time per image in milliseconds | No (lower = faster) |

### What to look for

1. **Did KD improve mAP50-95?** Compare E1 (baseline) to E4 (combined KD). A positive delta means KD worked.

2. **Which KD type helps more?** Compare E2 vs E3. If feature KD (E3) > logit KD (E2), spatial knowledge is more important for this dataset — which makes sense for detecting small PCB defects.

3. **What's the best temperature?** Look at E5a–d. T=4 is usually best, but check your results.

4. **Does a bigger teacher help?** Compare E4 (v8m teacher), E7b (v8l), E7c (v8x). Sometimes a much bigger teacher overwhelms the student — "capacity mismatch."

5. **Did FPS stay the same?** The student model size is unchanged, so FPS should be similar to baseline.

### Expected results (from the implementation plan)

| Method | mAP50-95 | AP_small |
|--------|----------|----------|
| Baseline (E1) | 0.643 | 0.587 |
| Logit KD (E2) | ~0.68 | ~0.60 |
| Feature KD (E3) | ~0.70 | ~0.63 |
| Combined KD (E4) | ~0.72+ | ~0.64+ |

---

## 10. Troubleshooting

### "Teacher checkpoint not found"

```
[ERROR] Teacher checkpoint not found: path/to/your/yolov8m_pcb_best.pt
```

**Fix:** Open `train_kd.py` (or `run_ablation.py`) and set `TEACHER_PATH` to the correct path of your trained YOLOv8m weights file.

---

### "Dataset YAML not found" or "path does not exist"

```
[ERROR] Dataset YAML not found: data/pcb_defect.yaml
```
or
```
Dataset 'path' /path/to/your/pcb_dataset does not exist
```

**Fix:** Open `data/pcb_defect.yaml` and set `path:` to your actual dataset directory.

---

### Out of GPU memory (CUDA OOM)

```
RuntimeError: CUDA out of memory
```

**Fix:** Reduce `BATCH_SIZE` in `train_kd.py`:
```python
BATCH_SIZE = 4   # Try 4 instead of 8
```

---

### "Auto channel detection failed"

```
[WARNING] Auto channel detection failed for yolov8m_pcb_best.pt.
Using defaults: [192, 384, 576].
```

This is a non-critical warning. Training continues with default channel values. If you see unusually high feature KD loss, you can manually verify channels by running:

```bash
python -c "
from ultralytics import YOLO
m = YOLO('yolov8n.pt')
print('YOLOv8n layers:')
for i, layer in enumerate(m.model.model):
    print(f'  [{i}] {type(layer).__name__}')
"
```

---

### Training is very slow on CPU

```
[WARNING] Training on CPU is 10-50x slower than GPU.
```

**Fix:** Ensure your GPU is available (`torch.cuda.is_available()` returns `True`) and set `DEVICE = "0"` in `train_kd.py`.

---

### Logit or Feature KD loss shows as "skipped"

```
[WARNING] Logit KD loss failed: ... Skipping for this batch.
```

This can happen in early epochs if the model outputs have unexpected shapes. It is usually transient and resolves after the first few batches. If it persists every epoch, check that your Ultralytics version is ≥8.0.

---

### ImportError: No module named 'ultralytics'

```bash
pip install ultralytics
```

---

## 11. Quick Reference

### Minimal workflow

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set dataset path (edit ONE line)
nano data/pcb_defect.yaml   # set: path: /your/dataset/path

# 3. Set teacher path (edit ONE line)
nano train_kd.py            # set: TEACHER_PATH = "/your/teacher.pt"

# 4. Train
python train_kd.py

# 5. Evaluate
python evaluate.py --weights runs/kd/kd_training/weights/best.pt
```

### All commands

```bash
# Train with KD (main experiment)
python train_kd.py

# Evaluate any model
python evaluate.py --weights path/to/best.pt

# Compare two models
python evaluate.py --weights model_a.pt model_b.pt

# Run all ablation experiments
python run_ablation.py

# Run specific ablation experiments
python run_ablation.py --exp E1 E2 E3 E4

# View results table
python -c "import run_ablation; run_ablation.print_results_table()"
```

### KD hyperparameter summary

| Parameter | Default | Effect |
|-----------|---------|--------|
| `ALPHA` | 0.7 | Weight for detection loss |
| `BETA` | 0.2 | Weight for logit KD (higher = more teacher influence) |
| `GAMMA` | 0.1 | Weight for feature KD (higher = more feature mimicking) |
| `TEMPERATURE` | 4.0 | Softness of teacher predictions (2–6 recommended) |

> **Rule of thumb:** `ALPHA + BETA + GAMMA` should sum to 1.0.

---

*For questions or issues, refer to the implementation plan PDF or contact the research team.*
