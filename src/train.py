"""
train.py — Training loop with mixed precision, early stopping, LR scheduling.

Usage:
    python src/train.py
    python src/train.py --epochs 5 --debug
"""

import argparse
import time
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    MOMENTUM, T_MAX, ETA_MIN, PATIENCE, MIN_DELTA,
    USE_AMP, SEED, CHECKPOINT_DIR, CHECKPOINT_NAME, OUTPUT_DIR
)
from src.dataset import get_dataloaders
from src.model import build_model, count_parameters


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ─── Early Stopping ───────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = PATIENCE, min_delta: float = MIN_DELTA):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float("inf")
        self.triggered = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ─── One epoch helpers ────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, scaler, is_train: bool):
    model.train() if is_train else model.eval()
    running_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=USE_AMP):
                    logits = model(imgs)
                    loss   = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                with autocast(enabled=USE_AMP):
                    logits = model(imgs)
                    loss   = criterion(logits, labels)

            running_loss += loss.item() * imgs.size(0)
            preds  = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return running_loss / total, correct / total


# ─── Main training ────────────────────────────────────────────────────────────

def train(epochs: int = NUM_EPOCHS, debug: bool = False):
    set_seed()
    num_workers = 0 if debug else 4

    print(f"\n{'='*60}")
    print(f"  Image Classification — ResNet50 on CIFAR-10")
    print(f"  Device  : {DEVICE}")
    print(f"  Epochs  : {epochs}")
    print(f"  AMP     : {USE_AMP}")
    print(f"{'='*60}\n")

    train_loader, val_loader, _ = get_dataloaders(num_workers=num_workers)
    model = build_model()
    info  = count_parameters(model)
    print(f"Trainable params: {info['trainable']:,} / {info['total']:,}\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler     = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=ETA_MIN)
    scaler        = GradScaler(enabled=USE_AMP)
    early_stop    = EarlyStopping()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = 0.0
    best_ckpt    = CHECKPOINT_DIR / CHECKPOINT_NAME

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, scaler, is_train=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, optimizer, scaler, is_train=False)
        lr_now = scheduler.get_last_lr()[0]
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(lr_now)

        elapsed = time.time() - t0
        print(
            f"[{epoch:03d}/{epochs}] "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} | "
            f"LR: {lr_now:.2e} | {elapsed:.1f}s"
        )

        # Save best checkpoint
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": va_acc,
                "val_loss": va_loss,
            }, best_ckpt)
            print(f"  ✓ Saved best model (val_acc={va_acc:.4f})")

        if early_stop(va_loss):
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

        if debug and epoch >= 3:
            print("\n[Debug mode] Stopping after 3 epochs.")
            break

    # Save training history
    history_path = OUTPUT_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")
    print(f"History saved → {history_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--debug",  action="store_true", help="Run 3 epochs only")
    args = parser.parse_args()
    train(epochs=args.epochs, debug=args.debug)
