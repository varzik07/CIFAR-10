"""
visualize.py — Generate GradCAM overlays for sample images from each class.

Usage:
    python src/visualize.py
"""

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DEVICE, CHECKPOINT_DIR, CHECKPOINT_NAME, GRADCAM_DIR,
    CLASS_NAMES, NUM_CLASSES, GRADCAM_LAYER, GRADCAM_SAMPLES, MEAN, STD
)
from src.dataset import get_val_transform, get_dataloaders
from src.model import build_model
from src.gradcam import GradCAM, overlay_heatmap


def denormalize(tensor: torch.Tensor, mean=MEAN, std=STD) -> np.ndarray:
    """Convert normalized tensor (C,H,W) → uint8 numpy (H,W,3)."""
    t = tensor.clone().cpu()
    for c, (m, s) in enumerate(zip(mean, std)):
        t[c] = t[c] * s + m
    t = t.permute(1, 2, 0).numpy()
    t = np.clip(t * 255, 0, 255).astype(np.uint8)
    return t


def collect_samples(loader, n_per_class: int = GRADCAM_SAMPLES, num_classes: int = NUM_CLASSES):
    """Collect n_per_class sample tensors per class."""
    samples = defaultdict(list)
    for imgs, labels in loader:
        for img, lbl in zip(imgs, labels):
            cls = lbl.item()
            if len(samples[cls]) < n_per_class:
                samples[cls].append(img)
        if all(len(v) >= n_per_class for v in samples.values()) and len(samples) == num_classes:
            break
    return samples


def generate_gradcam_grid(model, samples: dict, save_dir: Path):
    """
    For each class, create a side-by-side figure:
      [Original | GradCAM Overlay] × n_per_class samples
    """
    cam_engine = GradCAM(model, target_layer=GRADCAM_LAYER)
    save_dir.mkdir(parents=True, exist_ok=True)

    for cls_idx in range(NUM_CLASSES):
        cls_name = CLASS_NAMES[cls_idx]
        imgs     = samples.get(cls_idx, [])
        if not imgs:
            print(f"  ! No samples for class '{cls_name}', skipping.")
            continue

        n   = len(imgs)
        fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
        if n == 1:
            axes = [axes]

        fig.suptitle(
            f"GradCAM — Class: {cls_name.upper()}",
            fontsize=16, fontweight="bold", y=1.01
        )

        for row, img_tensor in enumerate(imgs):
            inp = img_tensor.unsqueeze(0)  # (1,C,H,W)

            heatmap, pred_cls, conf = cam_engine.compute(inp, class_idx=cls_idx)
            img_np  = denormalize(img_tensor)
            overlay = overlay_heatmap(img_np, heatmap, alpha=0.45)

            pred_name = CLASS_NAMES[pred_cls]

            # Original
            axes[row][0].imshow(img_np)
            axes[row][0].set_title("Original", fontsize=11)
            axes[row][0].axis("off")

            # Heatmap only
            axes[row][1].imshow(heatmap, cmap="jet")
            axes[row][1].set_title("GradCAM Heatmap", fontsize=11)
            axes[row][1].axis("off")

            # Overlay
            axes[row][2].imshow(overlay)
            axes[row][2].set_title(
                f"Overlay\nPred: {pred_name} ({conf:.1%})",
                fontsize=11,
                color="green" if pred_cls == cls_idx else "red"
            )
            axes[row][2].axis("off")

        plt.tight_layout()
        out_path = save_dir / f"gradcam_{cls_name}.png"
        plt.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close()
        print(f"  → {out_path.name}")

    cam_engine.remove_hooks()


def generate_summary_grid(samples: dict, save_path: Path):
    """
    Quick overview: one original sample per class in a grid.
    """
    n_cols = 5
    n_rows = (NUM_CLASSES + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()

    for cls_idx in range(NUM_CLASSES):
        if samples.get(cls_idx):
            img_np = denormalize(samples[cls_idx][0])
            axes[cls_idx].imshow(img_np)
            axes[cls_idx].set_title(CLASS_NAMES[cls_idx], fontsize=10, fontweight="bold")
        axes[cls_idx].axis("off")

    for i in range(NUM_CLASSES, len(axes)):
        axes[i].axis("off")

    fig.suptitle("CIFAR-10 — One Sample per Class", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  → Summary grid saved: {save_path.name}")


def visualize():
    print(f"\n{'='*60}")
    print("  GradCAM Visualization — ResNet50 on CIFAR-10")
    print(f"{'='*60}\n")

    ckpt_path = CHECKPOINT_DIR / CHECKPOINT_NAME
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint found at {ckpt_path}. Run training first.")

    model = build_model()
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded model from epoch {ckpt['epoch']} (val_acc={ckpt['val_acc']:.4f})\n")

    _, _, test_loader = get_dataloaders(num_workers=0)

    print("Collecting sample images...")
    samples = collect_samples(test_loader, n_per_class=GRADCAM_SAMPLES)
    print(f"  Collected {sum(len(v) for v in samples.values())} images "
          f"({GRADCAM_SAMPLES} per class)\n")

    print("Generating class summary grid...")
    generate_summary_grid(samples, GRADCAM_DIR / "samples_overview.png")

    print("\nGenerating GradCAM overlays...")
    generate_gradcam_grid(model, samples, GRADCAM_DIR)

    print("\nGradCAM visualization complete!")
    print(f"Outputs → {GRADCAM_DIR}")


if __name__ == "__main__":
    visualize()
