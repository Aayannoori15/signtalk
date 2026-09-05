"""Two-hand + upper-body landmark tracking (MediaPipe Tasks).

The original ``HandTracker`` asked for ``num_hands=1`` and no pose. Both are
fatal for word-level ASL: roughly half of WLASL glosses are two-handed, and
sign *location* relative to the body (forehead vs. chin vs. chest) is a
phonological contrast that wrist-centred features erase completely.

This tracker returns, per frame:
  * right/left hand 21x3 landmarks in image coords (or None)
  * upper-body pose anchors (nose, shoulders, elbows) in image coords (or None)
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

HAND_TASK = MODEL_DIR / "hand_landmarker.task"
POSE_TASK = MODEL_DIR / "pose_landmarker_lite.task"

_URLS = {
    HAND_TASK: (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    POSE_TASK: (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
}

# MediaPipe pose indices we keep (upper body only; legs are irrelevant here).
POSE_KEEP = [0, 11, 12, 13, 14]  # nose, L/R shoulder, L/R elbow


def ensure_task(path: Path) -> Path:
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {path.name}")
    urllib.request.urlretrieve(_URLS[path], path)
    return path


@dataclass
class Frame:
    """One frame of raw landmarks, all in image-relative coords."""

    right: np.ndarray | None = None  # (21, 3)
    left: np.ndarray | None = None  # (21, 3)
    pose: np.ndarray | None = None  # (5, 3) nose, shoulders, elbows

    @property
    def any_hand(self) -> bool:
        return self.right is not None or self.left is not None


class HolisticTracker:
    def __init__(self, video: bool = True, use_pose: bool = True, min_conf: float = 0.3):
        self.video = video
        self.use_pose = use_pose
        self._ts = 0
        self._hands = None
        self._pose = None
        self._open(min_conf)

    def _open(self, min_conf: float) -> None:
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )

        mode = RunningMode.VIDEO if self.video else RunningMode.IMAGE
        ensure_task(HAND_TASK)
        self._hands = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(HAND_TASK)),
                running_mode=mode,
                num_hands=2,
                min_hand_detection_confidence=min_conf,
                min_hand_presence_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
        )
        if not self.use_pose:
            return
        try:
            from mediapipe.tasks.python.vision import (
                PoseLandmarker,
                PoseLandmarkerOptions,
            )

            ensure_task(POSE_TASK)
            self._pose = PoseLandmarker.create_from_options(
                PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(POSE_TASK)),
                    running_mode=mode,
                    num_poses=1,
                    min_pose_detection_confidence=min_conf,
                    min_pose_presence_confidence=min_conf,
                    min_tracking_confidence=min_conf,
                )
            )
        except Exception as exc:  # pose is a bonus, never a hard dependency
            print(f"[holistic] pose disabled: {exc}")
            self._pose = None

    def reset_time(self) -> None:
        """Start a new clip.

        MediaPipe VIDEO mode requires timestamps that increase monotonically
        for the lifetime of the landmarker, not just within one clip, so a new
        clip jumps the clock forward instead of rewinding it to zero.
        """
        self._ts += 10_000

    def detect_rgb(self, rgb: np.ndarray, ts_ms: int | None = None) -> Frame:
        import mediapipe as mp

        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            if ts_ms is None:
                self._ts += 33
                ts_ms = self._ts
            else:
                # MediaPipe requires strictly increasing timestamps.
                ts_ms = max(ts_ms, self._ts + 1)
                self._ts = ts_ms
            hres = self._hands.detect_for_video(image, ts_ms)
            pres = self._pose.detect_for_video(image, ts_ms) if self._pose else None
        else:
            hres = self._hands.detect(image)
            pres = self._pose.detect(image) if self._pose else None

        out = Frame()
        handed = getattr(hres, "handedness", None) or []
        for i, lm in enumerate(hres.hand_landmarks or []):
            pts = np.array([[p.x, p.y, p.z] for p in lm], np.float32)
            side = "Right"
            if i < len(handed) and handed[i]:
                side = getattr(handed[i][0], "category_name", "Right") or "Right"
            if side == "Left" and out.left is None:
                out.left = pts
            elif out.right is None:
                out.right = pts
            elif out.left is None:
                out.left = pts

        if pres is not None and getattr(pres, "pose_landmarks", None):
            plm = pres.pose_landmarks[0]
            out.pose = np.array(
                [[plm[i].x, plm[i].y, plm[i].z] for i in POSE_KEEP], np.float32
            )
        return out

    def close(self) -> None:
        for impl in (self._hands, self._pose):
            try:
                impl.close()  # type: ignore[union-attr]
            except Exception:
                pass
