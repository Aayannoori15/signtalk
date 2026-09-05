"""Hand landmarks: MediaPipe 1.x Tasks API, with old mp.solutions fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK_MODEL = ROOT / "models" / "hand_landmarker.task"
TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_task_model() -> Path:
    if TASK_MODEL.is_file() and TASK_MODEL.stat().st_size > 1_000_000:
        return TASK_MODEL
    TASK_MODEL.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    print(f"downloading {TASK_URL}")
    urllib.request.urlretrieve(TASK_URL, TASK_MODEL)
    return TASK_MODEL


class HandTracker:
    def __init__(self, video: bool = False):
        self.video = video
        self._ts = 0
        self._impl = None
        self._mode = None
        self._open()

    def _open(self) -> None:
        import mediapipe as mp

        if hasattr(mp, "solutions"):
            self._mode = "solutions"
            self._impl = mp.solutions.hands.Hands(
                static_image_mode=not self.video,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            return

        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )

        ensure_task_model()
        opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(TASK_MODEL)),
            running_mode=RunningMode.VIDEO if self.video else RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mode = "tasks"
        self._impl = HandLandmarker.create_from_options(opts)

    def reset_time(self) -> None:
        self._ts = 0

    def detect_rgb(self, rgb: np.ndarray) -> np.ndarray | None:
        """Return (21, 3) xyz in [0,1] image coords, or None."""
        rgb = np.ascontiguousarray(rgb)
        if self._mode == "solutions":
            res = self._impl.process(rgb)
            if not res.multi_hand_landmarks:
                return None
            lm = res.multi_hand_landmarks[0]
            return np.array([[p.x, p.y, p.z] for p in lm.landmark], np.float32)

        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            self._ts += 33
            res = self._impl.detect_for_video(image, self._ts)
        else:
            res = self._impl.detect(image)
        if not res.hand_landmarks:
            return None
        hand = res.hand_landmarks[0]
        return np.array([[p.x, p.y, p.z] for p in hand], np.float32)

    def close(self) -> None:
        try:
            self._impl.close()
        except Exception:
            pass
