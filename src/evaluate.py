"""
evaluate.py — Full evaluation with modern metrics and plots.

Usage:
    python src/evaluate.py
"""

import json
import numpy as np
import torch
from torch.cuda.amp import autocast
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    DEVICE, CHECKPOINT_DIR, CHECKPOINT_NAME, PLOT_DIR,
    CLASS_NAMES, NUM_CLASSES, OUTPUT_DIR, USE_AMP
)
from src.dataset import get_dataloaders
from src.model import build_model


# ─── Inference ────────────────────────────────────────────────────────────────

def get_predictions(model, loader):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            with autocast(enabled=USE_AMP):
                logits = model(imgs)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = probs.argmax(axis=1)
            all_preds.append(preds)
            all_labels.append(labels.numpy())
            all_probs.append(probs)

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


# ─── Plots ────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Confusion Matrix (Counts)", "Confusion Matrix (Normalized)"],
        ["d", ".2f"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5, ax=ax, cbar=True
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Confusion matrix saved: {save_path}")


def plot_roc_curves(y_true, y_probs, class_names, save_path):
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc

    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, (cls, col) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{cls} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → ROC curves saved: {save_path}")


def plot_per_class_metrics(y_true, y_pred, class_names, save_path):
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    metrics = ["precision", "recall", "f1-score"]
    data    = {m: [report[c][m] for c in class_names] for m in metrics}
    x       = np.arange(len(class_names))
    width   = 0.25
    colors  = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, data[metric], width, label=metric.capitalize(), color=color, alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim([0, 1.1])
    ax.set_title("Per-Class Precision / Recall / F1-Score", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Per-class metrics saved: {save_path}")


def plot_training_curves(history_path, save_path):
    if not Path(history_path).exists():
        print("  ! No training history found, skipping curves plot.")
        return

    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(epochs, h["train_loss"], label="Train", marker="o", markersize=3)
    axes[0].plot(epochs, h["val_loss"],   label="Val",   marker="o", markersize=3)
    axes[0].set_title("Loss", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, [a * 100 for a in h["train_acc"]], label="Train", marker="o", markersize=3)
    axes[1].plot(epochs, [a * 100 for a in h["val_acc"]],   label="Val",   marker="o", markersize=3)
    axes[1].set_title("Accuracy (%)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    # LR
    axes[2].plot(epochs, h["lr"], color="orange", marker="o", markersize=3)
    axes[2].set_title("Learning Rate", fontsize=13, fontweight="bold")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("LR")
    axes[2].set_yscale("log"); axes[2].grid(alpha=0.3)

    plt.suptitle("Training Curves — ResNet50 on CIFAR-10", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Training curves saved: {save_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def evaluate():
    print(f"\n{'='*60}")
    print("  Evaluation — ResNet50 on CIFAR-10 Test Set")
    print(f"{'='*60}\n")

    # Load model
    ckpt_path = CHECKPOINT_DIR / CHECKPOINT_NAME
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}\nRun training first.")

    model = build_model()
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} (val_acc={ckpt['val_acc']:.4f})\n")

    _, _, test_loader = get_dataloaders(num_workers=0)
    y_true, y_pred, y_probs = get_predictions(model, test_loader)

    # ── Scalar Metrics ───────────────────────────────────────────────────────
    acc    = accuracy_score(y_true, y_pred)
    prec_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    prec_m = precision_score(y_true, y_pred, average="macro",    zero_division=0)
    rec_w  = recall_score(y_true, y_pred, average="weighted",    zero_division=0)
    rec_m  = recall_score(y_true, y_pred, average="macro",       zero_division=0)
    f1_w   = f1_score(y_true, y_pred, average="weighted",        zero_division=0)
    f1_m   = f1_score(y_true, y_pred, average="macro",           zero_division=0)
    try:
        roc = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
    except ValueError as e:
        print(f"  ! ROC-AUC skipped: {e}")
        roc = float("nan")

    metrics = {
        "accuracy":            round(acc,    4),
        "precision_weighted":  round(prec_w, 4),
        "precision_macro":     round(prec_m, 4),
        "recall_weighted":     round(rec_w,  4),
        "recall_macro":        round(rec_m,  4),
        "f1_weighted":         round(f1_w,   4),
        "f1_macro":            round(f1_m,   4),
        "roc_auc_macro_ovr":   round(roc,    4),
    }

    print("─── Metrics ───────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<28}: {v:.4f}")
    print()

    # Classification report
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("─── Classification Report ────────────────────────")
    print(report)

    # Save metrics JSON
    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  → Metrics saved: {metrics_path}")

    # ── Plots ────────────────────────────────────────────────────────────────
    print("\nGenerating plots...")
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, PLOT_DIR / "confusion_matrix.png")
    plot_roc_curves(y_true, y_probs, CLASS_NAMES, PLOT_DIR / "roc_curves.png")
    plot_per_class_metrics(y_true, y_pred, CLASS_NAMES, PLOT_DIR / "per_class_metrics.png")
    plot_training_curves(OUTPUT_DIR / "training_history.json", PLOT_DIR / "training_curves.png")

    print("\nEvaluation complete!")
    return metrics


if __name__ == "__main__":
    evaluate()
