"""A compact, spatially aware 3D convolutional classifier."""
import torch
from torch import nn


class VolumeCNN(nn.Module):
    def __init__(self, in_channels: int = 1, n_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 8, 3, padding=1),
            nn.GroupNorm(2, 8), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(8, 16, 3, padding=1),
            nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(16, 24, 3, padding=1),
            nn.GroupNorm(4, 24), nn.ReLU(),
        )
        # Coarse spatial pooling preserves left/right information that global
        # average pooling would remove. Makes classifier independent of grid size.
        self.pool = nn.AdaptiveAvgPool3d((2, 2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(24*8, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))
