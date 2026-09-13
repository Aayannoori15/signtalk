"""Is the model's confidence a probability, or just a score?

`conf_calibration.json` picks a threshold from the confidence distribution of
correct answers. That is a ranking argument -- it assumes higher confidence
means more likely right -- and it holds even if the numbers are badly scaled.
Whether they are *calibrated*, meaning "0.7 confidence is right 70% of the
time", is a different question, and the demo leans on the answer: a threshold
is only a meaningful contract with the user if confidence tracks correctness.

Reported as a reliability curve plus:

  ECE   expected calibration error, the average gap between confidence and
        accuracy, weighted by how many predictions fall in each bin.
  MCE   the worst single bin, which is what a user actually runs into.

The model is trained with label smoothing, which is known to *improve*
calibration while lowering peak confidence (Müller et al., NeurIPS 2019), so
the expected result is under-confidence rather than the over-confidence usual
in deep classifiers. Under-confidence is the safer failure for this system: it
costs recall, not wrong words in someone's mouth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer import WordRecognizer  # noqa: E402
from src.vocab import UNKNOWN  # noqa: E402


def reliability(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict:
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    ece = 0.0
    mce = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        n = int(m.sum())
        if n == 0:
            bins.append({"lo": round(lo, 2), "hi": round(hi, 2), "n": 0})
            continue
        acc = float(correct[m].mean())
        avg = float(conf[m].mean())
        gap = abs(acc - avg)
        ece += n / len(conf) * gap
        mce = max(mce, gap)
        bins.append({
            "lo": round(lo, 2), "hi": round(hi, 2), "n": n,
            "accuracy": round(acc, 4), "confidence": round(avg, 4),
            "gap": round(acc - avg, 4),
        })
    return {"bins": bins, "ece": round(ece, 4), "mce": round(mce, 4)}


def evaluate(npz: Path, ckpt: Path, split: str) -> dict:
    blob = np.load(npz, allow_pickle=True)
    sel = blob["split"].astype(str) == split
    x = blob["x"].astype(np.float32)[sel]
    y = blob["y"].astype(str)[sel]

    rec = WordRecognizer(ckpt)
    conf, correct, is_vocab = [], [], []
    for clip, gold in zip(x, y):
        label, c = rec.predict(clip, top_k=1)[0]
        conf.append(c)
        correct.append(label == gold)
        is_vocab.append(gold != UNKNOWN)

    conf = np.asarray(conf, float)
    correct = np.asarray(correct, bool)
    is_vocab = np.asarray(is_vocab, bool)

    out = {
        "npz": npz.name,
        "split": split,
        "n": int(len(conf)),
        "overall": reliability(conf, correct),
        # The reject class dominates the corpus and is easy, so it flatters the
        # aggregate. The vocabulary subset is the case the threshold governs.
        "vocabulary_only": reliability(conf[is_vocab], correct[is_vocab]),
        "median_conf_correct": round(float(np.median(conf[correct])), 4),
        "median_conf_wrong": round(float(np.median(conf[~correct])), 4),
    }

    # Does the threshold actually buy precision? Sweep it and report the curve
    # the demo's single number is one point on.
    sweep = []
    for t in np.arange(0.0, 0.96, 0.05):
        spoke = conf >= t
        v_spoke = spoke & is_vocab
        sweep.append({
            "thresh": round(float(t), 2),
            "recall_on_vocabulary": round(float((correct & v_spoke).sum() / max(1, is_vocab.sum())), 4),
            "precision": round(float((correct & spoke).sum() / max(1, spoke.sum())), 4),
            "speaks_frac": round(float(spoke.mean()), 4),
        })
    out["threshold_sweep"] = sweep
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=ROOT / "data" / "asl50_clips.npz")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "models" / "asl50" / "sign_gru.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "asl50" / "reliability.json")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    rep = evaluate(a.npz, a.ckpt, a.split)
    a.out.write_text(json.dumps(rep, indent=2))
    print(f"  n = {rep['n']}")
    print(f"  ECE overall          {rep['overall']['ece']}   MCE {rep['overall']['mce']}")
    print(f"  ECE vocabulary-only  {rep['vocabulary_only']['ece']}   MCE {rep['vocabulary_only']['mce']}")
    print(f"  median conf: correct {rep['median_conf_correct']}  wrong {rep['median_conf_wrong']}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
