"""
gradcam.py — Gradient-weighted Class Activation Mapping (GradCAM).

Pure PyTorch implementation — no external libraries needed.
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DEVICE, GRADCAM_LAYER


class GradCAM:
    """
    GradCAM for any CNN model.

    Parameters
    ----------
    model       : trained nn.Module
    target_layer: the conv layer name to hook (e.g. 'layer4' for ResNet)
    """

    def __init__(self, model: torch.nn.Module, target_layer: str = GRADCAM_LAYER):
        self.model        = model.eval()
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._hooks       = []
        self._register_hooks()

    def _get_layer(self):
        """Retrieves the target sub-module by name."""
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                return module
        raise ValueError(f"Layer '{self.target_layer}' not found in model.\n"
                         f"Available: {[n for n, _ in self.model.named_modules()][:20]}")

    def _register_hooks(self):
        layer = self._get_layer()

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._hooks.append(layer.register_forward_hook(forward_hook))
        self._hooks.append(layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    @torch.enable_grad()
    def compute(
        self,
        img_tensor: torch.Tensor,   # (1, C, H, W)
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """
        Returns
        -------
        heatmap   : np.ndarray (H, W) in [0, 1]
        class_idx : predicted or requested class
        confidence: softmax probability of that class
        """
        img_tensor = img_tensor.to(DEVICE)
        self.model.zero_grad()

        logits = self.model(img_tensor)
        probs  = torch.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        confidence = probs[0, class_idx].item()

        # Backward on target class score
        score = logits[0, class_idx]
        score.backward()

        # Global average pooling of gradients
        pooled_grads = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = (pooled_grads * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Upsample to input size
        cam = F.interpolate(cam, size=img_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx, confidence


def overlay_heatmap(
    img_np: np.ndarray,     # (H, W, 3) uint8
    heatmap: np.ndarray,    # (H, W) float [0, 1]
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """
    Blends the original image with the GradCAM heatmap.

    Returns uint8 (H, W, 3).
    """
    import matplotlib
    import matplotlib.pyplot as plt

    cmap   = plt.get_cmap(colormap)
    color  = (cmap(heatmap)[:, :, :3] * 255).astype(np.uint8)   # (H, W, 3)
    blended = (img_np.astype(float) * (1 - alpha) + color.astype(float) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)
