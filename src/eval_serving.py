"""What the deployed system does, as opposed to what the classifier scores.

`eval_daily.py` hands the model a trimmed clip and asks for a label. Nothing a
user does produces a trimmed clip. Between the camera and the spoken word sit
two stages that every reported number so far has skipped:

  the segmenter    decides where the sign starts and ends. It sees a stream,
                   not a file, so it chooses boundaries the model was never
                   trained on.
  the threshold    decides whether the answer is said out loud at all, together
                   with the reject class.

Both can only lose accuracy, and the loss is invisible in `metrics.json`. This
replays the held-out split through both, so the numbers describe the pipeline
that actually runs.

It is still offline: the frames come from the corpus, not from a webcam, so
MediaPipe's own error on unfamiliar lighting and framing is not included here.
That gap is named in the paper rather than estimated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer import WordRecognizer  # noqa: E402
from src.segmenter import SignSegmenter  # noqa: E402
from src.vocab import UNKNOWN  # noqa: E402


# One definition of "stream a clip the way a camera would", shared with
# bench_latency. Writing a second one here cost a wrong result: without the
# lead-in rest the segmenter never sees the motion ONSET that opens a segment,
# so a third of clips emitted nothing and the loss looked like a segmenter
# defect rather than a harness artifact. A real stream is always rest -> sign
# -> rest, and both measurements must agree on that.
from src.bench_latency import replay  # noqa: E402


def evaluate(npz: Path, ckpt: Path, conf_min: float, split: str = "test") -> dict:
    blob = np.load(npz, allow_pickle=True)
    sel = blob["split"].astype(str) == split
    x = blob["x"].astype(np.float32)[sel]
    y = blob["y"].astype(str)[sel]

    rec = WordRecognizer(ckpt)
    seg = SignSegmenter()
    rng = np.random.default_rng(0)

    n_vocab = n_unknown = 0
    hit = top3 = spoke_vocab = 0
    spoke_unknown = 0
    no_segment = 0
    seg_counts: Counter[int] = Counter()
    frames_used: list[int] = []
    confusions: Counter[tuple[str, str]] = Counter()
    per_sign: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for clip, gold in zip(x, y):
        found, _lag = replay(clip, seg, rng)
        seg_counts[int(found is not None)] += 1

        # The deployed server speaks on the segment the stream produced, if it
        # clears both gates. There is no "best segment" to pick: the user gets
        # whatever the segmenter closed.
        said: tuple[str, float] | None = None
        ranked: list = []
        if found is not None:
            ranked = rec.predict(found, top_k=3)
            label, conf = ranked[0]
            if label != UNKNOWN and conf >= conf_min:
                said = (label, conf)
                frames_used.append(len(found))

        if gold == UNKNOWN:
            n_unknown += 1
            spoke_unknown += said is not None
            continue

        n_vocab += 1
        per_sign[gold][1] += 1
        if found is None:
            no_segment += 1
        if said is not None:
            spoke_vocab += 1
            if said[0] == gold:
                hit += 1
                per_sign[gold][0] += 1
            else:
                confusions[(gold, said[0])] += 1
            if gold in [lbl for lbl, _ in ranked]:
                top3 += 1

    spoke_total = spoke_vocab + spoke_unknown
    correct_total = hit
    return {
        "npz": npz.name,
        "ckpt": str(ckpt.relative_to(ROOT)),
        "split": split,
        "conf_min": conf_min,
        "n_vocabulary": n_vocab,
        "n_unknown": n_unknown,
        # the deployed-path analogues of eval_daily's metrics
        "recall_on_vocabulary": round(hit / max(1, n_vocab), 4),
        "top3_on_vocabulary": round(top3 / max(1, n_vocab), 4),
        "rejection_of_unknown": round(1 - spoke_unknown / max(1, n_unknown), 4),
        "precision_when_it_speaks": round(correct_total / max(1, spoke_total), 4),
        "speaks_on_frac": round(spoke_total / max(1, n_vocab + n_unknown), 4),
        # why it loses accuracy: boundaries, not classification
        "produced_no_segment_frac": round(no_segment / max(1, n_vocab), 4),
        "segments_per_clip": {str(k): v for k, v in sorted(seg_counts.items())},
        "median_frames_per_segment": int(np.median(frames_used)) if frames_used else 0,
        "top_confusions": [
            {"gold": g, "said": s, "n": n} for (g, s), n in confusions.most_common(12)
        ],
        "per_sign": {
            w: {"hit": h, "n": n, "recall": round(h / max(1, n), 3)}
            for w, (h, n) in sorted(per_sign.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=ROOT / "data" / "asl50_clips.npz")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "models" / "asl50" / "sign_gru.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "asl50" / "serving.json")
    ap.add_argument("--conf-min", type=float, default=None)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    conf = a.conf_min
    if conf is None:
        side = a.ckpt.with_name("conf_calibration.json")
        conf = float(json.loads(side.read_text())["recommended_WORD_CONF_MIN"])

    rep = evaluate(a.npz, a.ckpt, conf, a.split)
    a.out.write_text(json.dumps(rep, indent=2))
    for k in ("n_vocabulary", "n_unknown", "recall_on_vocabulary",
              "top3_on_vocabulary", "rejection_of_unknown",
              "precision_when_it_speaks", "speaks_on_frac",
              "produced_no_segment_frac", "median_frames_per_segment"):
        print(f"  {k:<28} {rep[k]}")
    print(f"  segments per clip          {rep['segments_per_clip']}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
