"""Gradient-weighted activation mapping adapted to volumetric features."""
import torch
from torch.nn import functional as F

from .model import VolumeCNN


def gradcam(model: VolumeCNN, volume: torch.Tensor, target_class: int | None = None):
    """Return (normalized 3D CAM, target class, class probabilities).

    Mean gradients across all three spatial axes weight feature channels.
    Use logits (not probabilities), ReLU, then trilinear upsampling.
    Autograd targets features directly: no persistent hooks or parameter updates.
    """
    if volume.ndim != 5 or volume.shape[0] != 1:
        raise ValueError("Grad-CAM expects (1, channels, X, Y, Z).")
    previous_mode = model.training
    model.eval()
    try:
        with torch.enable_grad():
            # Require input gradient even if every model parameter is frozen.
            features = model.features(volume.detach().requires_grad_(True))
            logits = model.classifier(model.pool(features))
            chosen = int(logits.argmax(1).item()) if target_class is None else int(target_class)
            if chosen not in range(logits.shape[1]):
                raise ValueError("Invalid target class.")
            gradients = torch.autograd.grad(logits[0, chosen], features)[0]
            weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
            activation = (weights * features).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(activation, size=volume.shape[2:], mode="trilinear",
                                align_corners=False)[0, 0]
            cam = cam / cam.max().clamp_min(1e-8)
            probs = logits.softmax(dim=1)[0]
        return cam.detach().cpu().numpy(), chosen, probs.detach().cpu().numpy()
    finally:
        model.train(previous_mode)
