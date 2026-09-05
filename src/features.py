"""Landmark features: CLAHE, 63-D vector, wrist-normalized, EMA."""

from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
FEAT_DIM = 63
WORD_FEAT_DIM = 189  # mean + std + last frame of 63-D
CONF_MIN = 0.35
HOLD_S = 0.50
CLASSES = [chr(c) for c in range(ord('A'), ord('Z') + 1)] + ["del", "space"]



def apply_clahe(bgr: np.ndarray) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def landmarks_to_vector(xyz: np.ndarray) -> np.ndarray:
    """xyz: (21, 3) -> wrist-centered, scale-normalized 63-D vector."""
    # np.asarray does not copy an array that is already float32, so this must
    # copy explicitly: the in-place subtraction below would otherwise zero the
    # caller's wrist landmark, which encode_frame still needs for hand position.
    pts = np.array(xyz, dtype=np.float32, copy=True).reshape(NUM_LANDMARKS, 3)
    wrist = pts[0].copy()
    pts -= wrist
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 1e-6:
        pts /= scale
    return pts.reshape(FEAT_DIM)


def pool_clip(seq: np.ndarray) -> np.ndarray:
    """(T, 63) landmark frames -> 189-D clip descriptor (motion + pose)."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim == 1:
        seq = seq.reshape(1, -1)
    if seq.shape[0] == 1:
        z = np.zeros((FEAT_DIM,), dtype=np.float32)
        return np.concatenate([seq[0], z, seq[0]])
    mu = seq.mean(axis=0)
    sd = seq.std(axis=0)
    last = seq[-1]
    return np.concatenate([mu, sd, last]).astype(np.float32)


class EMA:
    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def update(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self._state is None:
            self._state = x.copy()
        else:
            self._state = self.alpha * x + (1.0 - self.alpha) * self._state
        return self._state


# ---------------------------------------------------------------------------
# Clip-level (word) features
#
# Everything above this line is the fingerspelling path: one frame -> one 63-D
# vector -> one letter. That representation cannot express a word-level sign,
# which is defined by handshape AND location AND movement over time. The code
# below is the word path used for WLASL.
# ---------------------------------------------------------------------------

HAND_DIM = 63
POSE_PTS = 5
# right(63)+flag(1) + left(63)+flag(1) + right wrist(3) + left wrist(3)
# + pose(15) + pose flag(1)
FRAME_DIM = 150
CLIP_LEN = 32  # frames after uniform resampling
POOL_DIM = FRAME_DIM * 5  # mean, std, first-half mean, second-half mean, |velocity|


def body_frame(pose: np.ndarray | None) -> tuple[np.ndarray, float, bool]:
    """Origin and scale of the signer-centred coordinate frame.

    Origin is the shoulder midpoint and scale is the shoulder width, so a
    landmark's coordinates say *where on the body* it is, independent of how
    far the signer stands from the camera. Falls back to frame centre when no
    pose is available.
    """
    if pose is None or len(pose) < 3:
        return np.array([0.5, 0.5, 0.0], np.float32), 0.5, False
    l_sh, r_sh = pose[1], pose[2]
    origin = ((l_sh + r_sh) / 2.0).astype(np.float32)
    scale = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
    if scale < 1e-3:
        return origin, 0.5, False
    return origin, scale, True


def encode_frame(right, left, pose) -> np.ndarray:
    """Landmarks for one frame -> FRAME_DIM vector.

    Two complementary views of each hand are kept on purpose:
      * wrist-centred, scale-normalised shape  -> WHAT the handshape is
      * wrist position in the body frame       -> WHERE the sign is made
    Dropping the second is what collapses distinct signs onto each other.
    """
    origin, scale, has_pose = body_frame(pose)
    out = np.zeros(FRAME_DIM, np.float32)
    off = 0
    for hand in (right, left):
        if hand is not None:
            out[off : off + HAND_DIM] = landmarks_to_vector(hand)
            out[off + HAND_DIM] = 1.0
        off += HAND_DIM + 1
    for hand in (right, left):
        if hand is not None:
            out[off : off + 3] = (np.asarray(hand[0], np.float32) - origin) / scale
        off += 3
    if pose is not None:
        out[off : off + POSE_PTS * 3] = (
            (np.asarray(pose, np.float32)[:POSE_PTS] - origin) / scale
        ).reshape(-1)
        out[off + POSE_PTS * 3] = 1.0 if has_pose else 0.0
    return out


def resample_clip(seq: np.ndarray, length: int = CLIP_LEN) -> np.ndarray:
    """(T, D) -> (length, D) by uniform index sampling over the whole clip.

    The previous extractor read only the first 30 frames of each video. WLASL
    clips run ~70 frames, so it was training mostly on the signer's rest pose.
    """
    seq = np.asarray(seq, np.float32)
    if seq.ndim == 1:
        seq = seq.reshape(1, -1)
    if len(seq) == 0:
        return np.zeros((length, FRAME_DIM), np.float32)
    idx = np.linspace(0, len(seq) - 1, length)
    lo = np.floor(idx).astype(int)
    hi = np.ceil(idx).astype(int)
    w = (idx - lo).astype(np.float32)[:, None]
    return (1.0 - w) * seq[lo] + w * seq[hi]


def with_velocity(clip: np.ndarray) -> np.ndarray:
    """(..., T, D) -> (..., T, 2D) by appending first differences over time.

    The difference is taken on the time axis explicitly, not on axis 0. Both
    callers pass a *batch* of clips, (B, T, D): differencing axis 0 there
    subtracts one clip from an unrelated other clip in the batch, and for the
    B=1 batch that inference builds it leaves the whole velocity half exactly
    zero. That made the movement channel garbage in training and absent at
    serving time — on a task where movement is what distinguishes one word sign
    from another. Any change here needs the model retrained.
    """
    clip = np.asarray(clip, np.float32)
    vel = np.zeros_like(clip)
    vel[..., 1:, :] = clip[..., 1:, :] - clip[..., :-1, :]
    return np.concatenate([clip, vel], axis=-1)


def pool_clip_features(clip: np.ndarray) -> np.ndarray:
    """(T, D) -> POOL_DIM descriptor for the classic RF/MLP ensemble.

    Keeps the paper's ensemble usable on word-level data by giving it explicit
    temporal statistics instead of a single arbitrary frame.
    """
    clip = np.asarray(clip, np.float32)
    if clip.ndim == 1:
        clip = clip.reshape(1, -1)
    half = max(1, len(clip) // 2)
    vel = np.abs(np.diff(clip, axis=0)) if len(clip) > 1 else np.zeros((1, clip.shape[1]))
    return np.concatenate(
        [
            clip.mean(0),
            clip.std(0),
            clip[:half].mean(0),
            clip[half:].mean(0) if len(clip) > half else clip[-1],
            vel.mean(0),
        ]
    ).astype(np.float32)


# --- frame-vector layout (see encode_frame) --------------------------------
SL_RIGHT_SHAPE = slice(0, 63)
IDX_RIGHT_FLAG = 63
SL_LEFT_SHAPE = slice(64, 127)
IDX_LEFT_FLAG = 127
SL_RIGHT_WRIST = slice(128, 131)
SL_LEFT_WRIST = slice(131, 134)
SL_POSE = slice(134, 149)
IDX_POSE_FLAG = 149


def mirror_clip(clip: np.ndarray) -> np.ndarray:
    """Left-right mirror of a clip.

    WLASL contains both right- and left-dominant signers, so mirroring is a
    label-preserving augmentation. It swaps the two hand blocks, negates every
    x component, and swaps the left/right pose anchors.
    """
    clip = np.array(clip, np.float32, copy=True)
    out = clip.copy()
    out[..., SL_RIGHT_SHAPE] = clip[..., SL_LEFT_SHAPE]
    out[..., SL_LEFT_SHAPE] = clip[..., SL_RIGHT_SHAPE]
    out[..., IDX_RIGHT_FLAG] = clip[..., IDX_LEFT_FLAG]
    out[..., IDX_LEFT_FLAG] = clip[..., IDX_RIGHT_FLAG]
    out[..., SL_RIGHT_WRIST] = clip[..., SL_LEFT_WRIST]
    out[..., SL_LEFT_WRIST] = clip[..., SL_RIGHT_WRIST]

    # negate x on every 3-vector in the hand-shape, wrist and pose blocks
    for sl in (SL_RIGHT_SHAPE, SL_LEFT_SHAPE, SL_RIGHT_WRIST, SL_LEFT_WRIST, SL_POSE):
        block = out[..., sl]
        block[..., 0::3] *= -1.0
        out[..., sl] = block

    # pose order is nose, L_shoulder, R_shoulder, L_elbow, R_elbow
    pose = out[..., SL_POSE].reshape(*out.shape[:-1], POSE_PTS, 3)
    pose[..., [1, 2], :] = pose[..., [2, 1], :]
    pose[..., [3, 4], :] = pose[..., [4, 3], :]
    out[..., SL_POSE] = pose.reshape(*out.shape[:-1], POSE_PTS * 3)
    return out


# indices that are zero by construction: the wrist point of each wrist-centred
# hand-shape block. They carry no information and must never be perturbed or
# divided by their (zero) standard deviation.
CONSTANT_DIMS = np.array([0, 1, 2, 64, 65, 66])
SD_FLOOR = 1e-2


def feature_stats(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension mean and standard deviation for input normalisation.

    The standard deviation is floored. Several dimensions are constant by
    construction (a wrist-centred block's own wrist is exactly the origin), so
    an unfloored sd is ~0 there; dividing by it turns any small perturbation —
    augmentation noise, a different MediaPipe build — into an input of
    magnitude 1e4 and destroys training. A dimension with no variance carries no
    information, so clamping its scale costs nothing.
    """
    flat = np.asarray(frames, np.float32).reshape(-1, frames.shape[-1])
    mu = flat.mean(0)
    sd = np.maximum(flat.std(0), SD_FLOOR)
    return mu.astype(np.float32), sd.astype(np.float32)
