"""Loading and running the trained word recogniser at inference time.

The one rule this file exists to enforce: inference must build features with
exactly the same code path as extraction. Training on wrist-normalised,
body-anchored clips and then serving raw image coordinates silently destroys
accuracy, and that class of mismatch is invisible in offline metrics.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from src.features import CLIP_LEN, mirror_clip, resample_clip, with_velocity

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "models" / "sign_gru.pt"


def serving_device(explicit: str | None = None):
    """Device for *serving*, which is not the device for training.

    Serving classifies one clip at a time, and at batch 1 this model runs
    faster on the CPU than on the GPU: measured on an M-series Mac, 27.4 ms on
    MPS against 6.7 ms on CPU for the same TTA pair. It is ~1M parameters over
    32 timesteps, so a kernel launch costs more than the arithmetic it carries
    and the accelerator never pays for its dispatch overhead. Training batches
    hundreds of clips and still uses `pick_device()`.

    `SIGNTALK_DEVICE` overrides, for a machine where that trade-off differs.
    """
    import torch

    name = explicit or os.environ.get("SIGNTALK_DEVICE", "cpu")
    return torch.device(name)


class WordRecognizer:
    def __init__(self, ckpt: Path = DEFAULT_CKPT, device: str | None = None, tta: bool = True):
        import torch

        from src.models.temporal import SignGRU

        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.classes: list[str] = list(blob["classes"])
        self.mu = np.asarray(blob["mu"], np.float32)
        self.sd = np.asarray(blob["sd"], np.float32)
        self.clip_len = int(blob.get("clip_len", CLIP_LEN))
        self.tta = tta
        self.device = serving_device(device)
        self.model = SignGRU(int(blob["in_dim"]), len(self.classes)).to(self.device)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self._torch = torch

    def _prep(self, clips: np.ndarray):
        z = (clips - self.mu) / self.sd
        return self._torch.from_numpy(with_velocity(z).astype(np.float32)).to(self.device)

    def predict_proba(self, segment: np.ndarray) -> np.ndarray:
        clip = resample_clip(np.asarray(segment, np.float32), self.clip_len)[None]
        # The clip and its mirror go through as one batch of 2 rather than two
        # calls: the forward pass is dominated by per-call overhead at this
        # size, so batching the pair costs ~1.4 ms instead of ~3.4 ms.
        batch = np.concatenate([clip, mirror_clip(clip)], 0) if self.tta else clip
        with self._torch.no_grad():
            p = self.model(self._prep(batch)).softmax(-1).cpu().numpy()
        return p.mean(0)

    def predict(self, segment: np.ndarray, top_k: int = 3):
        p = self.predict_proba(segment)
        order = np.argsort(-p)[:top_k]
        return [(self.classes[i], float(p[i])) for i in order]
