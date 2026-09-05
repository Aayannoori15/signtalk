"""Where the time goes between a sign ending and a sentence being spoken.

"Recognition is slow" is three different costs, and they are fixed in different
places, so this measures them separately:

  inference   one segment through the temporal model
  segmenter   how many frames of stillness pass before a finished sign is
              emitted, and whether the segmenter recovers the right answer at
              all when it picks its own boundaries
  compose     the local Ollama gloss-to-English stage

What this does NOT measure is MediaPipe and the browser, which dominate the
frame budget (~44 ms/frame) but are the same before and after any change here:
the clips in the npz are already landmark features. Numbers from this file are
server-side latency, and should be quoted as such.

    bash scripts/bench_latency.sh
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.segmenter import SignSegmenter

REST_NOISE = 0.004  # a still hand in front of a webcam is not perfectly still


def bench_inference(ckpt: Path, n: int = 40) -> dict:
    """Per-segment cost, over the choices that actually move it."""
    import torch

    from src.infer import WordRecognizer

    seg = np.random.default_rng(0).random((34, 150)).astype(np.float32)
    out = {}
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    devices += ["cuda"] if torch.cuda.is_available() else []
    for dev in devices:
        for tta in (True, False):
            rec = WordRecognizer(ckpt, device=dev, tta=tta)
            for _ in range(5):
                rec.predict(seg)
            t0 = time.perf_counter()
            for _ in range(n):
                rec.predict(seg)
            out[f"{dev}_tta={int(tta)}_ms"] = round((time.perf_counter() - t0) / n * 1000, 2)
    return out


def replay(clip: np.ndarray, seg: SignSegmenter, rng, pad: int = 12):
    """Stream one clip as rest -> sign -> rest and see what comes back out.

    Returns (emitted segment or None, frames of rest consumed before it closed).
    """
    seg.reset()
    rest_before = clip[0] + rng.normal(0, REST_NOISE, clip[0].shape).astype(np.float32)
    for _ in range(pad):
        seg.push(rest_before + rng.normal(0, REST_NOISE, clip[0].shape).astype(np.float32))
    for frame in clip:
        done = seg.push(frame)
        if done is not None:  # closed early, mid-sign
            return done, 0
    for i in range(pad):
        done = seg.push(clip[-1] + rng.normal(0, REST_NOISE, clip[-1].shape).astype(np.float32))
        if done is not None:
            return done, i + 1
    return seg.flush(), pad


def bench_segmenter(npz: Path, ckpt: Path, fps: float) -> dict:
    from src.infer import WordRecognizer

    blob = np.load(npz, allow_pickle=True)
    x, y, split = blob["x"].astype(np.float32), blob["y"].astype(str), blob["split"].astype(str)
    te = split == "test"
    x, y = x[te], y[te]

    rec = WordRecognizer(ckpt)
    rng = np.random.default_rng(0)
    seg = SignSegmenter()

    lags, top1, top3, emitted, infer_ms = [], 0, 0, 0, []
    for clip, gold in zip(x, y):
        found, lag = replay(clip, seg, rng)
        if found is None:
            continue
        emitted += 1
        lags.append(lag)
        t0 = time.perf_counter()
        top = rec.predict(found, top_k=3)
        infer_ms.append((time.perf_counter() - t0) * 1000)
        labels = [lbl for lbl, _ in top]
        top1 += labels[0] == gold
        top3 += gold in labels

    n = len(x)
    lag_frames = float(np.mean(lags)) if lags else float("nan")
    return {
        "n_test": int(n),
        "emitted": emitted,
        "emitted_frac": round(emitted / n, 3),
        "top1": round(top1 / n, 4),
        "top3": round(top3 / n, 4),
        "close_lag_frames": round(lag_frames, 2),
        "close_lag_ms": round(lag_frames / fps * 1000, 1),
        "infer_ms_median": round(float(np.median(infer_ms)), 2) if infer_ms else None,
        "assumed_fps": fps,
    }


def bench_compose() -> dict:
    from backend.gloss_to_text import GlossComposer

    comp = GlossComposer()
    if not comp.available():
        return {"available": False}
    comp.warm()
    trials = [["COOKIE", "WANT", "ME"], ["SCHOOL", "GO", "ME"], ["DEAF", "ME"], ["HELP", "NEED"]]
    ms, texts = [], []
    for glosses in trials:
        t0 = time.perf_counter()
        out = comp.compose(glosses)
        ms.append((time.perf_counter() - t0) * 1000)
        texts.append({"glosses": " ".join(glosses), "english": out["text"], "source": out["source"]})
    return {
        "available": True,
        "model": comp.model,
        "warm_ms_median": round(float(np.median(ms)), 1),
        "samples": texts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "wlasl100_clips.npz")
    p.add_argument("--ckpt", type=Path, default=ROOT / "models" / "sign_gru.pt")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "latency_report.json")
    # The browser delivers ~23 fps (MediaPipe hands 36 ms + decimated pose), so
    # frame counts are converted to milliseconds at that rate.
    p.add_argument("--fps", type=float, default=23.0)
    p.add_argument("--skip-compose", action="store_true")
    args = p.parse_args()

    report = {"inference": bench_inference(args.ckpt)}
    print(json.dumps(report["inference"], indent=2), flush=True)

    report["segmenter_replay"] = bench_segmenter(args.npz, args.ckpt, args.fps)
    print(json.dumps(report["segmenter_replay"], indent=2), flush=True)

    if not args.skip_compose:
        report["compose"] = bench_compose()
        print(json.dumps(report["compose"], indent=2), flush=True)

    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
