"""Evaluate the everyday-vocabulary recogniser, including its reject class.

Plain accuracy is the wrong headline for a model with an `unknown` class. The
reject class is deliberately the largest one, so a model that answered
"unknown" to everything would score well on accuracy while being useless. What
matters to a signer is:

  recall     of the signs I actually make, how many does it get?
  rejection  of the signs it was never taught, how many does it stay quiet on?
  precision  when it does speak, how often is it right?

Precision is the number that decides whether the demo reads as working or as
babbling, because a wrong spoken word costs more than a missed one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer import WordRecognizer
from src.vocab import UNKNOWN


def evaluate(npz: Path, ckpt: Path, split: str = "test") -> dict:
    blob = np.load(npz, allow_pickle=True)
    x = blob["x"].astype(np.float32)
    y = blob["y"].astype(str)
    sel = blob["split"].astype(str) == split
    x, y = x[sel], y[sel]

    rec = WordRecognizer(ckpt)
    top = [rec.predict(c, top_k=3) for c in x]
    pred = np.array([t[0][0] for t in top])
    conf = np.array([t[0][1] for t in top])
    in3 = np.array([y[i] in [l for l, _ in top[i]] for i in range(len(y))])

    known = y != UNKNOWN
    spoke = pred != UNKNOWN
    n_known = int(known.sum())

    per_word = {}
    for w in sorted(set(y[known])):
        m = y == w
        per_word[w] = {"n": int(m.sum()), "recall": round(float((pred[m] == w).mean()), 3)}

    return {
        "n_test": int(len(y)),
        "n_vocabulary_signs": n_known,
        "n_unknown_signs": int((~known).sum()),
        "n_classes": len(rec.classes),
        "chance": round(1.0 / len(rec.classes), 4),
        "recall_on_vocabulary": round(float((pred[known] == y[known]).mean()), 4),
        "top3_on_vocabulary": round(float(in3[known].mean()), 4),
        "rejection_of_unknown": round(float((~spoke[~known]).mean()), 4),
        "precision_when_it_speaks": (
            round(float((pred[spoke] == y[spoke]).mean()), 4) if spoke.any() else None
        ),
        "speaks_on_frac": round(float(spoke.mean()), 4),
        "median_conf_when_speaking": (
            round(float(np.median(conf[spoke])), 3) if spoke.any() else None
        ),
        "per_word": per_word,
        "worst_words": sorted(per_word.items(), key=lambda kv: kv[1]["recall"])[:10],
        "most_confused_into": Counter(pred[known][pred[known] != y[known]]).most_common(8),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "daily_clips.npz")
    p.add_argument("--ckpt", type=Path, default=ROOT / "models" / "sign_gru.pt")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "daily_report.json")
    args = p.parse_args()

    r = evaluate(args.npz, args.ckpt)
    print(f"classes {r['n_classes']}  chance {r['chance']}  n_test {r['n_test']}")
    print(f"  vocabulary signs   {r['n_vocabulary_signs']}")
    print(f"  unknown signs      {r['n_unknown_signs']}\n")
    print(f"  recall on vocabulary      {r['recall_on_vocabulary']:.3f}")
    print(f"  top-3 on vocabulary       {r['top3_on_vocabulary']:.3f}")
    print(f"  rejection of unknown      {r['rejection_of_unknown']:.3f}")
    print(f"  precision when it speaks  {r['precision_when_it_speaks']}")
    print(f"  speaks on                 {r['speaks_on_frac']:.3f} of inputs")
    args.out.write_text(json.dumps(r, indent=2, default=str))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
