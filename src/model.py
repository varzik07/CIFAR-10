"""
model.py — ResNet50 fine-tuning for image classification.
"""

import torch
import torch.nn as nn
from torchvision import models

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from src.config import NUM_CLASSES, DROPOUT_RATE, FREEZE_BACKBONE, DEVICE


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """
    Builds a ResNet50 model with a custom classification head.

    Architecture:
        ResNet50 backbone (ImageNet pretrained)
        └── AdaptiveAvgPool2d (already in ResNet)
        └── Dropout(p=DROPOUT_RATE)
        └── Linear(2048 → 512)
        └── BatchNorm1d(512)
        └── ReLU()
        └── Dropout(p=DROPOUT_RATE/2)
        └── Linear(512 → num_classes)
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)

    if FREEZE_BACKBONE:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final FC layer with a richer head
    in_features = model.fc.in_features  # 2048
    model.fc = nn.Sequential(
        nn.Dropout(p=DROPOUT_RATE),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=DROPOUT_RATE / 2),
        nn.Linear(512, num_classes),
    )

    return model.to(DEVICE)


def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


if __name__ == "__main__":
    model = build_model()
    info  = count_parameters(model)
    print(f"Model: ResNet50")
    print(f"  Total params   : {info['total']:,}")
    print(f"  Trainable      : {info['trainable']:,}")
    print(f"  Frozen         : {info['frozen']:,}")
    print(f"  Device         : {DEVICE}")

    # Quick forward-pass sanity check
    x = torch.randn(2, 3, 224, 224).to(DEVICE)
    out = model(x)
    print(f"  Output shape   : {out.shape}")
