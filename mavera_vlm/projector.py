"""Inference-time visual projector of Mavera-9B-VLM."""
import torch
from torch import nn
from torch.nn import functional as F


class FixedScaleLayerNorm(nn.LayerNorm):
    """LayerNorm evaluated in float32. In the release its gain is a constant chosen so that the
    per-token L2 norm of the visual prefix matches the mean L2 norm of Bilge input-embedding rows."""

    def __init__(self, width):
        super().__init__(width, eps=1e-6)

    def forward(self, input):
        normalized = F.layer_norm(input.float(), self.normalized_shape, eps=self.eps)
        return normalized * self.weight + self.bias


class SpatialProjector(nn.Module):
    """Learned row/column positions -> Linear -> GELU -> Linear -> fixed-scale LayerNorm.

    Input: (batch, side*side, channels) pooled SigLIP2 features in row-major order.
    Output: (batch, side*side, hidden) visual tokens in the Bilge embedding space.
    """

    def __init__(self, channels, hidden, side):
        super().__init__()
        self.side = side
        self.row = nn.Parameter(torch.zeros(side, channels))
        self.col = nn.Parameter(torch.zeros(side, channels))
        self.first = nn.Linear(channels, hidden)
        self.second = nn.Linear(hidden, hidden)
        self.norm = FixedScaleLayerNorm(hidden)

    def with_positions(self, features):
        positions = (self.row[:, None] + self.col[None, :]).flatten(0, 1)
        if features.shape[-2:] != positions.shape:
            raise ValueError("Features must match the configured row-major grid")
        return features.to(positions.dtype) + positions

    def forward(self, features):
        positioned = self.with_positions(features)
        with torch.autocast(device_type=features.device.type, dtype=torch.bfloat16, enabled=features.is_cuda):
            projected = self.second(F.gelu(self.first(positioned)))
        return self.norm(projected)
