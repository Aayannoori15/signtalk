"""Jetson evaluation: local camera, CLAHE, MediaPipe, ensemble, latency CSV, Stop+Piper.

Same features as the browser path: wrist-normalized 63-D vectors (not raw pixels).
Detect on the unflipped camera frame (matches training). Mirror is display-only.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.tts import Speaker
from src.ensemble import load_ensemble
from src.features import CONF_MIN, EMA, HOLD_S, apply_clahe, landmarks_to_vector
from src.hands import HandTracker

MODEL = ROOT / "models" / "ensemble.joblib"
LOG_DIR = ROOT / "eval_logs"


def _cap_ok(cap: cv2.VideoCapture) -> bool:
    if not cap.isOpened():
        return False
    ok, frame = cap.read()
    return bool(ok and frame is not None and frame.size > 0)


def open_camera() -> cv2.VideoCapture:
    gst = os.environ.get("GST", "").strip()
    if gst:
        cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
        if _cap_ok(cap):
            print("camera: GStreamer pipeline")
            return cap
        raise SystemExit("GST pipeline opened but produced no frames")

    if "CAMERA" in os.environ:
        indices = [int(os.environ["CAMERA"])]
    else:
        indices = []
        for n in range(0, 5):
            if Path(f"/dev/video{n}").exists():
                indices.append(n)
        if not indices:
            indices = [0, 1, 2]

    last_err = None
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if _cap_ok(cap):
            print(f"camera: index {idx} (/dev/video{idx})")
            return cap
        last_err = idx
        cap.release()
    raise SystemExit(
        f"no working camera (last tried {last_err}). "
        "Plug in a USB webcam, or set CAMERA=1, or CSI: GST='nvarguscamerasrc ! ...'"
    )


def main() -> None:
    if not MODEL.is_file():
        raise SystemExit("missing models/ensemble.joblib — run bash scripts/train_once.sh")
    model = load_ensemble(MODEL)
    speaker = Speaker()
    ema = EMA(0.4)
    hands = HandTracker(video=True)
    cap = open_camera()

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"latency_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    log = open(log_path, "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["ts", "e2e_ms", "infer_ms", "label", "conf", "fps"])

    buffer = ""
    last_commit = ""
    hold_label = None
    hold_t = 0.0
    n, t_win = 0, time.perf_counter()
    fps = 0.0
    print("q quit | s stop+speak | c clear")

    while True:
        t0 = time.perf_counter()
        ok, raw = cap.read()
        if not ok:
            break
        proc = apply_clahe(raw)
        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
        xyz = hands.detect_rgb(rgb)
        label, conf, infer_ms = "", 0.0, 0.0
        vis = cv2.flip(raw, 1)
        h, w = vis.shape[:2]
        if xyz is not None:
            feat = ema.update(landmarks_to_vector(xyz))
            t1 = time.perf_counter()
            label, conf = model.predict(feat)
            infer_ms = (time.perf_counter() - t1) * 1000
            now = time.perf_counter()
            if conf >= CONF_MIN:
                if label != hold_label:
                    hold_label, hold_t = label, now
                elif now - hold_t >= HOLD_S and label != last_commit:
                    last_commit = label
                    hold_t = now
                    if label == "del":
                        buffer = buffer[:-1]
                    elif label == "space":
                        buffer += " "
                    else:
                        buffer += label
            for x, y, _ in xyz:
                cv2.circle(vis, (int((1.0 - x) * w), int(y * h)), 3, (0, 255, 160), -1)
        else:
            ema.reset()

        e2e = (time.perf_counter() - t0) * 1000
        n += 1
        if time.perf_counter() - t_win >= 1:
            fps = n / (time.perf_counter() - t_win)
            n, t_win = 0, time.perf_counter()
        wr.writerow([time.time(), f"{e2e:.2f}", f"{infer_ms:.2f}", label, f"{conf:.3f}", f"{fps:.1f}"])

        cv2.putText(vis, f"{label} {conf:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 160), 2)
        cv2.putText(vis, buffer[-40:], (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"{e2e:.0f}ms  {fps:.0f} fps  [s] speak  [q] quit", (20, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imshow("SignTalk Live Jetson", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            speaker.say(buffer)
        if k == ord("c"):
            buffer = ""
            last_commit = ""

    log.close()
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("wrote", log_path)


if __name__ == "__main__":
    main()
