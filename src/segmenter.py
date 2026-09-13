"""Turn a continuous landmark stream into discrete sign attempts.

Word-level recognition needs to know *when* a sign starts and ends. The letter
pipeline solved this with hold-to-commit, which is wrong for words: a word sign
is defined by movement, so "held still for 0.45 s" is exactly the state in which
no sign is being made. This segmenter watches hand motion energy instead.

Thresholds are **adaptive**, not absolute. Measured on real WLASL playback, the
smoothed per-frame energy spans two orders of magnitude between signers, clips
and camera distances (p10 0.02, p50 0.11, p90 0.83), so any fixed pair of
numbers either fires constantly or never fires. An earlier fixed-threshold
version opened a segment on 76% of frames and closed one on 5%, which meant it
opened a sign and then never ended it. Instead the thresholds track a running
high-water mark of this stream's own motion.

`flush()` closes whatever is open. It is what makes an explicit Stop, or the end
of a video, yield a prediction instead of silently dropping the segment.
`push_idle()` does the same job for the frames where MediaPipe found no hand at
all, which is how a sign ends when the signer simply lowers their hands.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from src.features import SL_LEFT_WRIST, SL_RIGHT_WRIST

# Absolute floor: below this the hands are effectively still regardless of what
# the running scale says, and a scale estimated from noise must not unlock it.
MIN_ACTIVE_ENERGY = 0.02


def motion_energy(prev: np.ndarray, cur: np.ndarray) -> float:
    """Wrist displacement between two frame vectors, in body-width units."""
    d = 0.0
    for sl in (SL_RIGHT_WRIST, SL_LEFT_WRIST):
        d = max(d, float(np.linalg.norm(cur[sl] - prev[sl])))
    return d


class SignSegmenter:
    def __init__(
        self,
        start_frac: float = 0.35,
        # Reachable "quiet": at 0.15 of the running high-water mark, a webcam's
        # residual hand motion never qualified, so no segment ever closed on
        # stillness and every one ran to max_frames.
        stop_frac: float = 0.30,
        min_frames: int = 8,
        # Budgeted in TIME, not arbitrary frames. The browser delivers ~20 fps
        # (hands 36 ms + decimated pose), so 40 frames is ~2 s -- about the
        # length of a WLASL sign, and the model resamples to 32 anyway. At the
        # old 120 a stuck segment took 7 s to force-close, which is what made
        # the demo feel broken.
        max_frames: int = 40,
        quiet_frames: int = 4,
        smooth: int = 3,
        scale_window: int = 120,
    ):
        self.start_frac = start_frac
        self.stop_frac = stop_frac
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.quiet_frames = quiet_frames
        self._recent = deque(maxlen=smooth)
        self._scale = deque(maxlen=scale_window)
        # kept even while idle so an explicit Stop can still classify something
        self._tail: deque[np.ndarray] = deque(maxlen=max_frames)
        self._prev: np.ndarray | None = None
        self._buf: list[np.ndarray] = []
        self._quiet = 0
        self.active = False

    def reset(self, keep_calibration: bool = False) -> None:
        """Drop any open sign. With `keep_calibration`, keep what this stream
        has learned about its own motion.

        The distinction matters more than it looks. `_scale` is the running
        high-water mark the start/stop thresholds are fractions of, and it is
        the whole reason the thresholds adapt rather than being the fixed
        numbers that used to open a segment on 76% of frames. Clearing it
        leaves `_reference` at 0, so until ~120 frames of history rebuild, the
        only gate is MIN_ACTIVE_ENERGY and almost any movement opens a segment
        that the first pause then closes -- a few frames of the hands merely
        travelling into position, classified as if it were a sign.

        A caller that resets between trials of the same continuous session
        therefore wants the calibration kept; only a change of stream or of
        mode wants it thrown away.
        """
        self._recent.clear()
        self._tail.clear()
        self._prev = None
        self._buf.clear()
        self._quiet = 0
        self.active = False
        if not keep_calibration:
            self._scale.clear()

    @property
    def _reference(self) -> float:
        """High-water mark of recent motion — this stream's own 'fast'."""
        if not self._scale:
            return 0.0
        return float(np.percentile(np.asarray(self._scale), 90))

    def _emit(self, seg: list[np.ndarray]) -> np.ndarray | None:
        self.active = False
        self._buf = []
        self._quiet = 0
        self._tail.clear()
        if len(seg) < self.min_frames:
            return None
        return np.stack(seg)

    @property
    def pending(self) -> list[np.ndarray]:
        """Frames of the sign currently in progress (empty when idle).

        Exposed so the server can classify a *provisional* answer while the
        sign is still being made. The user should not have to wait for the
        closing pause to see that the system is reading them.
        """
        return self._buf

    def push_idle(self) -> np.ndarray | None:
        """Advance the clock on a frame that carried no hand at all.

        Dropping the hands is the most natural way to end a sign, and it is
        also the fastest way for MediaPipe to lose the hand. Ignoring those
        frames left an open segment open forever: the only thing that ever
        closed it was an explicit Stop, which is exactly the "it never says
        anything" failure. A hand-less frame counts as quiet.
        """
        if not self.active:
            return None
        self._quiet += 1
        if self._quiet >= self.quiet_frames:
            return self._emit(self._buf[: len(self._buf) - self._quiet])
        return None

    def flush(self) -> np.ndarray | None:
        """Close an open segment now (explicit Stop, or end of stream).

        If no segment was ever opened — a slow or small signer whose motion
        never cleared the start threshold — fall back to the recent frame tail
        rather than returning nothing. Stop should always produce a guess the
        user can see, not silence.
        """
        # capture the fallback before _emit resets state, otherwise an open but
        # too-short segment wipes the tail on its way out and Stop yields nothing
        tail = list(self._tail)
        if self.active:
            seg = self._buf[: len(self._buf) - self._quiet] if self._quiet else self._buf
            out = self._emit(list(seg))
            if out is not None:
                return out
        # consume the tail: flushing twice must not re-emit the same frames
        self._emit([])
        return np.stack(tail) if len(tail) >= self.min_frames else None

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        """Feed one frame. Returns a (T, D) segment when a sign just ended."""
        frame = np.asarray(frame, np.float32)
        if self._prev is None:
            self._prev = frame
            self._tail.append(frame)
            return None
        e = motion_energy(self._prev, frame)
        self._prev = frame
        self._tail.append(frame)
        self._recent.append(e)
        self._scale.append(e)
        energy = float(np.mean(self._recent))

        ref = self._reference
        start_at = max(MIN_ACTIVE_ENERGY, self.start_frac * ref)
        stop_at = max(MIN_ACTIVE_ENERGY * 0.5, self.stop_frac * ref)

        if not self.active:
            if energy >= start_at:
                self.active = True
                self._buf = [frame]
                self._quiet = 0
            return None

        self._buf.append(frame)
        self._quiet = self._quiet + 1 if energy < stop_at else 0

        if self._quiet >= self.quiet_frames:
            seg = self._buf[: len(self._buf) - self._quiet]
            return self._emit(seg)
        if len(self._buf) >= self.max_frames:
            return self._emit(self._buf)
        return None
