"""Temporal sign classifier: BiGRU + attention pooling over a landmark clip.

A word-level sign is a trajectory, so the classifier has to see the whole clip
at once. The RF/MLP ensemble sees a fixed-length pooled summary and therefore
cannot represent movement order (e.g. a sign and its reverse pool identically);
this model reads the sequence.

Deliberately small (~1M params): WLASL100 has ~700 training clips, so capacity
is the enemy. Regularisation lives in the training loop (mirror, temporal
jitter, coordinate noise, label smoothing).
"""

from __future__ import annotations

import torch
from torch import nn


class AttentionPool(nn.Module):
    """Weighted mean over time, with the weights learned per frame.

    Mean pooling dilutes the sign with the rest pose that pads most WLASL
    clips; attention lets the model concentrate on the frames that carry the
    movement.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        w = self.score(h).squeeze(-1)
        if mask is not None:
            w = w.masked_fill(~mask, torch.finfo(w.dtype).min)
        w = torch.softmax(w, dim=1).unsqueeze(-1)
        return (h * w).sum(dim=1)


class SignGRU(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden: int = 160,
        layers: int = 2,
        dropout: float = 0.3,
        proj: int = 192,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, proj),
            nn.LayerNorm(proj),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.rnn = nn.GRU(
            proj,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.pool = AttentionPool(hidden * 2)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.stem(x))
        return self.head(self.pool(h))


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
