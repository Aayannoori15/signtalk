"""One inference pass over the test split -> a tidy per-clip table.

Every report figure is a different view of the same evidence, so the evidence
is produced once and written to CSV rather than recomputed per figure. That
also makes the figures auditable: a claim in the paper can be traced to rows.

Two predictions per clip, because they answer different questions:

  clip_*     the trimmed clip handed straight to the classifier. What a
             classifier benchmark measures.
  serve_*    the same clip streamed as rest -> sign -> rest through the motion
             segmenter, then gated by the calibrated confidence threshold and
             the reject class. What a user actually gets.

Participant is carried through because the split is participant-disjoint: the
spread *across held-out signers* is the honest error bar for "will this work
for someone new", and a single pooled number hides it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bench_latency import replay  # noqa: E402
from src.infer import WordRecognizer  # noqa: E402
from src.segmenter import SignSegmenter  # noqa: E402
from src.vocab import UNKNOWN  # noqa: E402


def dump(npz: Path, ckpt: Path, conf_min: float, split: str) -> pd.DataFrame:
    blob = np.load(npz, allow_pickle=True)
    sel = blob["split"].astype(str) == split
    x = blob["x"].astype(np.float32)[sel]
    y = blob["y"].astype(str)[sel]
    part = blob["participant"].astype(str)[sel] if "participant" in blob.files else np.array([""] * len(y))
    vid = blob["video_id"].astype(str)[sel] if "video_id" in blob.files else np.array([""] * len(y))

    rec = WordRecognizer(ckpt)
    seg = SignSegmenter()
    rng = np.random.default_rng(0)

    rows = []
    for i, (clip, gold, p, v) in enumerate(zip(x, y, part, vid)):
        top = rec.predict(clip, top_k=3)
        clip_pred, clip_conf = top[0]
        clip_top3 = [lbl for lbl, _ in top]

        found, lag = replay(clip, seg, rng)
        if found is None:
            serve_pred, serve_conf, serve_top3, n_frames = "", 0.0, [], 0
        else:
            stop = rec.predict(found, top_k=3)
            serve_pred, serve_conf = stop[0]
            serve_top3 = [lbl for lbl, _ in stop]
            n_frames = len(found)

        # A sign reaches the user only if it is neither the reject class nor
        # below the calibrated threshold. Both gates, or the number describes a
        # system nobody runs.
        spoke = bool(serve_pred) and serve_pred != UNKNOWN and serve_conf >= conf_min
        rows.append({
            "i": i, "gold": gold, "participant": p, "video_id": v,
            "in_vocab": gold != UNKNOWN,
            "clip_pred": clip_pred, "clip_conf": round(float(clip_conf), 5),
            "clip_correct": clip_pred == gold,
            "clip_top3_hit": gold in clip_top3,
            "segmented": found is not None,
            "serve_pred": serve_pred, "serve_conf": round(float(serve_conf), 5),
            "serve_top3_hit": gold in serve_top3,
            "spoke": spoke,
            "serve_correct": bool(spoke and serve_pred == gold),
            "seg_frames": n_frames,
            "close_lag_frames": lag,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=ROOT / "data" / "asl50_clips.npz")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "models" / "asl50" / "sign_gru.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "asl50" / "predictions.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf-min", type=float, default=None)
    a = ap.parse_args()

    conf = a.conf_min
    if conf is None:
        conf = float(json.loads(
            (a.ckpt.with_name("conf_calibration.json")).read_text()
        )["recommended_WORD_CONF_MIN"])

    df = dump(a.npz, a.ckpt, conf, a.split)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    v = df[df.in_vocab]
    print(f"  rows                {len(df)}  ({len(v)} vocabulary, {len(df)-len(v)} unknown)")
    print(f"  participants        {df.participant.nunique()}")
    print(f"  clip recall         {v.clip_correct.mean():.4f}")
    print(f"  serving recall      {v.serve_correct.mean():.4f}")
    print(f"  segmented           {df.segmented.mean():.4f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
