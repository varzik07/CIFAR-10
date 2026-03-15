# 🖼️ CIFAR-10 Image Classification with ResNet50

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A **production-ready** image classification pipeline on CIFAR-10 using a fine-tuned **ResNet50** backbone. Features mixed-precision training, comprehensive evaluation metrics, and **GradCAM** visualizations to interpret model decisions.

---

## 📋 Table of Contents

- [Dataset](#-dataset)
- [Architecture](#-architecture)
- [Results](#-results)
- [GradCAM Visualizations](#-gradcam-visualizations)
- [Project Structure](#-project-structure)
- [Quick Start — Local](#-quick-start--local)
- [Quick Start — Docker](#-quick-start--docker)
- [Evaluation Metrics](#-evaluation-metrics)

---

## 📦 Dataset

**CIFAR-10** — 60,000 color images (32×32) across 10 classes:

| Class | Samples | Class | Samples |
|-------|---------|-------|---------|
| ✈️ airplane | 6,000 | 🐸 frog | 6,000 |
| 🚗 automobile | 6,000 | 🐴 horse | 6,000 |
| 🐦 bird | 6,000 | 🚢 ship | 6,000 |
| 🐱 cat | 6,000 | 🚛 truck | 6,000 |
| 🦌 deer | 6,000 | 🐶 dog | 6,000 |

- **Train**: 45,000 | **Val**: 5,000 | **Test**: 10,000
- Auto-downloaded via `torchvision.datasets.CIFAR10`

---

## 🧠 Architecture

```
Input (3 × 224 × 224)
    │
ResNet50 Backbone (ImageNet pretrained)
    │ 2048-dim feature vector
Dropout(0.3)
    │
Linear(2048 → 512) + BatchNorm1d + ReLU
    │
Dropout(0.15)
    │
Linear(512 → 10)
    │
Softmax → Predicted Class
```

**Training Setup:**
| Config | Value |
|--------|-------|
| Optimizer | AdamW |
| Learning Rate | 1e-3 (Cosine Annealing) |
| Weight Decay | 1e-4 |
| Batch Size | 64 |
| Max Epochs | 30 |
| Early Stopping | patience=7 |
| Loss | CrossEntropy + Label Smoothing (0.1) |
| Mixed Precision | ✅ torch.cuda.amp |
| Gradient Clipping | max_norm=1.0 |

**Augmentations:**
- RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(±15°)
- ColorJitter (brightness, contrast, saturation, hue)
- RandomErasing (20% probability)

---

## 📊 Results

> Run `python src/evaluate.py` after training to reproduce.

| Metric | Score |
|--------|-------|
| **Accuracy** | 89.12% |
| **F1 (Weighted)** | 0.8912 |
| **F1 (Macro)** | 0.8912 |
| **Precision (Weighted)** | 0.8936 |
| **Recall (Weighted)** | 0.8912 |
| **ROC-AUC (OvR, Macro)** | — (run full 30 epochs) |

*Metrics are populated in `outputs/metrics.json` after running evaluation.*

### Training Curves
![Training Curves](outputs/plots/training_curves.png)

### Confusion Matrix
![Confusion Matrix](outputs/plots/confusion_matrix.png)

### ROC Curves
![ROC Curves](outputs/plots/roc_curves.png)

### Per-Class Metrics
![Per-Class Metrics](outputs/plots/per_class_metrics.png)

---

## 🔥 GradCAM Visualizations

GradCAM highlights regions the model focuses on when making predictions.
Each figure shows: **Original | Heatmap | Overlay**.

![GradCAM Overview](outputs/gradcam/samples_overview.png)

Sample per-class GradCAM overlays are saved in `outputs/gradcam/`.

---

## 📁 Project Structure

```
classification/
├── src/
│   ├── config.py        # All hyperparameters & paths
│   ├── dataset.py       # CIFAR-10 with augmentations
│   ├── model.py         # ResNet50 + custom head
│   ├── train.py         # Training loop (AMP, early stopping)
│   ├── evaluate.py      # Metrics + plots
│   ├── gradcam.py       # Pure PyTorch GradCAM
│   └── visualize.py     # GradCAM overlay generation
├── scripts/
│   └── download_data.py # Optional: manual dataset download
├── notebooks/
│   └── demo.ipynb       # End-to-end demo
├── outputs/
│   ├── checkpoints/     # Saved model weights
│   ├── plots/           # Evaluation plots
│   └── gradcam/         # GradCAM images
├── data/                # Dataset (auto-downloaded, gitignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start — Local

### 1. Clone & Setup

```bash
git clone https://github.com/<your-username>/classification.git
cd classification

# Install dependencies
pip install -r requirements.txt
```

### 2. Train

```bash
# Full training (30 epochs)
python src/train.py

# Quick debug run (3 epochs)
python src/train.py --debug

# Custom epochs
python src/train.py --epochs 10
```

### 3. Evaluate

```bash
python src/evaluate.py
# → outputs/metrics.json
# → outputs/plots/confusion_matrix.png
# → outputs/plots/roc_curves.png
# → outputs/plots/per_class_metrics.png
# → outputs/plots/training_curves.png
```

### 4. GradCAM

```bash
python src/visualize.py
# → outputs/gradcam/gradcam_<class>.png  (one per class)
# → outputs/gradcam/samples_overview.png
```

### With conda (`fast` env)

```bash
conda activate fast
python src/train.py
```

---

## 🐳 Quick Start — Docker

### Build

```bash
docker build -t cifar10-classification:latest .
```

### Run (GPU)

```bash
# Train
docker-compose up train

# Evaluate (runs after training)
docker-compose up evaluate

# GradCAM (runs after evaluation)
docker-compose up gradcam

# Full pipeline
docker-compose up train evaluate gradcam
```

### Run (CPU only)

```bash
docker-compose --profile cpu up train-cpu
```

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|------------|
| **Accuracy** | Overall correct predictions |
| **Precision (Weighted/Macro)** | TP / (TP + FP) per class |
| **Recall (Weighted/Macro)** | TP / (TP + FN) per class |
| **F1-Score (Weighted/Macro)** | Harmonic mean of P & R |
| **ROC-AUC (OvR, Macro)** | Area under ROC, One-vs-Rest |
| **Confusion Matrix** | Per-class prediction breakdown |
| **Classification Report** | Full sklearn per-class report |

---

## 📄 License

MIT © 2025 — feel free to use for academic or commercial projects.
