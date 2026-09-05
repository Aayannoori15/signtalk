"""Pick WORD_CONF_MIN from the model's own confidences, rather than guessing.

The threshold decides whether a recognised sign reaches the user at all. It
cannot be carried over between models: this one is trained with label smoothing
over 51 classes, so its confidences are low by construction, and the value tuned
for a different class count silently discards correct answers. CLAUDE.md records
what that cost last time — a guessed 0.35 suppressed 20% of correct predictions,
which a user experiences as "no words are showing", not as "low confidence".

Measured on the VALIDATION split. Choosing a threshold on test would be tuning
on test; the number then quoted for the model would include a decision made
using it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer import WordRecognizer
from src.vocab import UNKNOWN

# Fraction of correct answers we are willing to suppress. Kept small on purpose:
# a missed word is recoverable by signing again, and a threshold that hides one
# correct answer in five reads as a broken demo.
TARGET_SUPPRESSION = 0.03


def calibrate(npz: Path, ckpt: Path, split: str = "val") -> dict:
    blob = np.load(npz, allow_pickle=True)
    sel = blob["split"].astype(str) == split
    x = blob["x"].astype(np.float32)[sel]
    y = blob["y"].astype(str)[sel]

    rec = WordRecognizer(ckpt)
    top = [rec.predict(c, top_k=1)[0] for c in x]
    pred = np.array([t[0] for t in top])
    conf = np.array([t[1] for t in top])

    # Only real signs matter here: the reject class is gated by argmax, not by
    # this threshold, so including it would bias the percentiles.
    real = (y != UNKNOWN) & (pred != UNKNOWN)
    correct = conf[real & (pred == y)]
    if len(correct) == 0:
        raise SystemExit("no correct predictions on this split — nothing to calibrate")

    thresh = float(np.quantile(correct, TARGET_SUPPRESSION))
    grid = {}
    for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50):
        grid[f"{t:.2f}"] = {
            "keeps": int((correct >= t).sum()),
            "of_correct": len(correct),
            "suppresses_frac_correct": round(float((correct < t).mean()), 3),
        }
    out = {
        "split": split,
        "n_correct": int(len(correct)),
        "median_conf_correct": round(float(np.median(correct)), 3),
        "p25_conf_correct": round(float(np.quantile(correct, 0.25)), 3),
        "recommended_WORD_CONF_MIN": round(thresh, 3),
        "target_suppression": TARGET_SUPPRESSION,
        "grid": grid,
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "asl50_clips.npz")
    p.add_argument("--ckpt", type=Path, default=ROOT / "models" / "asl50" / "sign_gru.pt")
    p.add_argument("--split", default="val")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "asl50" / "conf_calibration.json")
    a = p.parse_args()
    res = calibrate(a.npz, a.ckpt, a.split)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(f"wrote {a.out}")
