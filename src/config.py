"""
config.py — Central configuration for the classification project.
"""

import torch
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR   = OUTPUT_DIR / "plots"
GRADCAM_DIR = OUTPUT_DIR / "gradcam"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

for d in [DATA_DIR, PLOT_DIR, GRADCAM_DIR, CHECKPOINT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Dataset ──────────────────────────────────────────────────────────────────
DATASET_NAME = "CIFAR10"          # options: "CIFAR10", "CIFAR100"
NUM_CLASSES  = 10
CLASS_NAMES  = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME     = "resnet50"
PRETRAINED     = True
FREEZE_BACKBONE = False           # freeze all layers except the final FC
DROPOUT_RATE   = 0.3

# ─── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE    = 64
NUM_EPOCHS    = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
MOMENTUM      = 0.9

# LR Scheduler (CosineAnnealingLR)
T_MAX         = NUM_EPOCHS
ETA_MIN       = 1e-6

# Early stopping
PATIENCE      = 7
MIN_DELTA     = 1e-4

# Mixed precision training
USE_AMP       = True

# ─── Data Augmentation ────────────────────────────────────────────────────────
IMAGE_SIZE    = 224          # resize to ImageNet-compatible size
MEAN          = (0.4914, 0.4822, 0.4465)   # CIFAR-10 mean
STD           = (0.2023, 0.1994, 0.2010)   # CIFAR-10 std

# Train/Val split ratio (CIFAR-10 has fixed test split)
VAL_SPLIT     = 0.1          # 10% of train set → validation

# ─── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42

# ─── Evaluation ───────────────────────────────────────────────────────────────
CHECKPOINT_NAME = "best_model.pth"
EVAL_BATCH_SIZE = 128

# ─── GradCAM ──────────────────────────────────────────────────────────────────
GRADCAM_LAYER   = "layer4"        # target layer for GradCAM in ResNet
GRADCAM_SAMPLES = 2               # samples per class
