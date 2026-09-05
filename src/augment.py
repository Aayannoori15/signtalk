"""Label-preserving augmentation for landmark clips.

WLASL100 gives ~700 training clips for 100 classes, so augmentation is doing
most of the generalisation work. Every transform here is a nuisance factor the
model must be invariant to, not a change of meaning.

Two invariants of the frame layout constrain what may be perturbed, and
violating either produces samples that are systematically unlike clean data —
which collapses training rather than regularising it:

  * an absent hand is *exactly* zero, and its presence flag says so. Jittering
    those zeros teaches the model that "absent" is a small random vector, and
    then real zeros at test time are out of distribution.
  * a hand-shape block is wrist-centred, so its first point is *exactly* the
    origin. Translating it destroys that; only scaling is meaningful there.

Body-frame position blocks (wrists, pose) are the only ones a translation
applies to, because those genuinely move when the signer shifts in frame.
"""

from __future__ import annotations

import numpy as np

from src.features import (
    CONSTANT_DIMS,
    IDX_LEFT_FLAG,
    IDX_POSE_FLAG,
    IDX_RIGHT_FLAG,
    SL_LEFT_SHAPE,
    SL_LEFT_WRIST,
    SL_POSE,
    SL_RIGHT_SHAPE,
    SL_RIGHT_WRIST,
    mirror_clip,
    resample_clip,
)

# (coordinate block, the flag that says whether it holds real data,
#  whether a global translation is meaningful for it)
_BLOCKS = (
    (SL_RIGHT_SHAPE, IDX_RIGHT_FLAG, False),
    (SL_LEFT_SHAPE, IDX_LEFT_FLAG, False),
    (SL_RIGHT_WRIST, IDX_RIGHT_FLAG, True),
    (SL_LEFT_WRIST, IDX_LEFT_FLAG, True),
    (SL_POSE, IDX_POSE_FLAG, True),
)


def _present(clip: np.ndarray, flag: int) -> np.ndarray:
    """Boolean mask over frames where this block holds real landmarks."""
    return clip[:, flag] > 0.5


def temporal_jitter(clip: np.ndarray, rng: np.random.Generator, max_crop: float = 0.15):
    """Re-time the clip by cropping a random sub-window and resampling.

    Models signing speed and the variable amount of rest pose at clip edges.
    """
    t = len(clip)
    lo = int(rng.uniform(0, max_crop) * t)
    hi = t - int(rng.uniform(0, max_crop) * t)
    if hi - lo < 4:
        return clip
    return resample_clip(clip[lo:hi], t)


def spatial_jitter(
    clip: np.ndarray, rng: np.random.Generator, scale: float = 0.06, shift: float = 0.04
):
    """Global scale, plus a translation of the body-frame position blocks only.

    Camera distance and where the signer stands both vary; handshape and sign
    location should survive either.
    """
    out = clip.copy()
    s = 1.0 + rng.normal(0, scale)
    d = rng.normal(0, shift, size=3).astype(np.float32)
    for sl, flag, translatable in _BLOCKS:
        mask = _present(out, flag)
        if not mask.any():
            continue
        block = out[mask][:, sl].reshape(int(mask.sum()), -1, 3)
        block = block * s + (d if translatable else 0.0)
        rows = out[mask]
        rows[:, sl] = block.reshape(int(mask.sum()), -1)
        out[mask] = rows
    out[:, CONSTANT_DIMS] = clip[:, CONSTANT_DIMS]
    return out


def coord_noise(clip: np.ndarray, rng: np.random.Generator, sigma: float = 0.010):
    """Per-landmark noise standing in for MediaPipe jitter."""
    out = clip.copy()
    for sl, flag, _ in _BLOCKS:
        mask = _present(out, flag)
        if not mask.any():
            continue
        rows = out[mask]
        rows[:, sl] += rng.normal(0, sigma, rows[:, sl].shape).astype(np.float32)
        out[mask] = rows
    # a wrist-centred block's own wrist is the origin by definition; noise there
    # is not jitter, it is a violation of the representation
    out[:, CONSTANT_DIMS] = clip[:, CONSTANT_DIMS]
    return out


def frame_dropout(clip: np.ndarray, rng: np.random.Generator, p: float = 0.06):
    """Repeat the previous frame occasionally: mimics dropped detections.

    Copies the whole frame, presence flags included, so a repeated frame stays
    internally consistent.
    """
    out = clip.copy()
    for t in range(1, len(out)):
        if rng.random() < p:
            out[t] = out[t - 1]
    return out


def augment(clip: np.ndarray, rng: np.random.Generator, mirror_p: float = 0.5):
    out = np.array(clip, np.float32, copy=True)
    if rng.random() < mirror_p:
        out = mirror_clip(out)
    out = temporal_jitter(out, rng)
    out = spatial_jitter(out, rng)
    out = frame_dropout(out, rng)
    out = coord_noise(out, rng)
    return out.astype(np.float32)
