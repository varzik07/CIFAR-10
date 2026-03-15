"""
dataset.py — CIFAR-10 dataset with augmentations, train/val/test splits.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import StratifiedShuffleSplit

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_DIR, BATCH_SIZE, EVAL_BATCH_SIZE,
    IMAGE_SIZE, MEAN, STD, VAL_SPLIT, SEED, NUM_CLASSES
)


# ─── Transforms ───────────────────────────────────────────────────────────────

def get_train_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2)),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


# ─── Dataset helper ──────────────────────────────────────────────────────────

class TransformSubset(torch.utils.data.Dataset):
    """Wraps a Subset, applying a different transform."""
    def __init__(self, subset, transform):
        self.subset    = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        # img is already a PIL image (loaded by the parent dataset with transform=None)
        return self.transform(img), label


def get_dataloaders(num_workers: int = 4):
    """
    Downloads CIFAR-10 and returns (train_loader, val_loader, test_loader).
    """
    # Download raw (no transform applied here — we apply per-split below)
    raw_train = datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=None
    )
    test_ds = datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=get_val_transform()
    )

    # Stratified train/val split
    labels = np.array(raw_train.targets)
    sss    = StratifiedShuffleSplit(n_splits=1, test_size=VAL_SPLIT, random_state=SEED)
    train_idx, val_idx = next(sss.split(np.zeros(len(labels)), labels))

    train_subset = Subset(raw_train, train_idx)
    val_subset   = Subset(raw_train, val_idx)

    train_ds = TransformSubset(train_subset, get_train_transform())
    val_ds   = TransformSubset(val_subset,   get_val_transform())

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=num_workers, pin_memory=pin, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
        num_workers=num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
        num_workers=num_workers, pin_memory=pin
    )

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    tr, va, te = get_dataloaders(num_workers=0)
    imgs, lbls = next(iter(tr))
    print(f"Batch shape: {imgs.shape}, Labels: {lbls[:8]}")
