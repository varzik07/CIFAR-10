"""
download_data.py — Optional helper to manually verify / download CIFAR-10.

CIFAR-10 is auto-downloaded by dataset.py via torchvision.
Run this script to pre-download and verify the dataset.

Usage:
    python scripts/download_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torchvision import datasets
from src.config import DATA_DIR


def download():
    print(f"Downloading CIFAR-10 to: {DATA_DIR}\n")
    for split, train in [("Train", True), ("Test", False)]:
        ds = datasets.CIFAR10(root=DATA_DIR, train=train, download=True)
        print(f"  {split}: {len(ds)} images, {len(ds.classes)} classes")
        print(f"  Classes: {', '.join(ds.classes)}\n")
    print("Download complete!")


if __name__ == "__main__":
    download()
