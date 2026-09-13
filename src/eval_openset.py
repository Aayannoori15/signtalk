"""Open-set probe: does the deployed model stay quiet on signs from another corpus?

`eval_daily.py` already measures rejection, but only against the `unknown`
class of the model's *own* corpus -- same signers, same cameras, same recording
setup. That flatters the reject class: a held-out word recorded in the same
studio shares every nuisance factor with the words the model was taught, so
"not one of my 50" is an easier call there than it is in front of a user's
webcam.

This replays WLASL clips instead. They are real ASL signs, from different
signers on different cameras, and 88 of the 100 WLASL glosses are outside the
deployed vocabulary entirely. The right answer on every one of them is silence.

The 12 glosses WLASL shares with the vocabulary are scored separately, as a
cross-corpus recall check: those the model *should* get, and whether it does
says how much of its accuracy is corpus-specific.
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


def evaluate(npz: Path, ckpt: Path, conf_min: float) -> dict:
    blob = np.load(npz, allow_pickle=True)
    x = blob["x"].astype(np.float32)
    y = blob["y"].astype(str)

    rec = WordRecognizer(ckpt)
    vocab = set(rec.classes)

    # A sign reaches the user only if it is neither the reject class nor below
    # the calibrated threshold. Both gates must be applied here or the number
    # would describe a system nobody is running.
    spoke_oov = spoke_shared = 0
    n_oov = n_shared = 0
    right_shared = 0
    said: list[str] = []

    for clip, gold in zip(x, y):
        label, conf = rec.predict(clip, top_k=1)[0]
        speaks = label != UNKNOWN and conf >= conf_min
        if gold in vocab:
            n_shared += 1
            spoke_shared += speaks
            right_shared += speaks and label == gold
        else:
            n_oov += 1
            spoke_oov += speaks
            if speaks:
                said.append(label)

    from collections import Counter

    return {
        "npz": npz.name,
        "ckpt": str(ckpt.relative_to(ROOT)),
        "conf_min": conf_min,
        "n_out_of_vocabulary": n_oov,
        "n_glosses_out_of_vocabulary": len(set(y) - vocab),
        # the headline: silence is the correct answer on every one of these
        "rejection_of_out_of_vocabulary": round(1 - spoke_oov / max(1, n_oov), 4),
        "spoke_on_out_of_vocabulary": spoke_oov,
        "most_common_false_words": Counter(said).most_common(8),
        "n_shared_gloss": n_shared,
        "n_glosses_shared": len(set(y) & vocab),
        "cross_corpus_recall_on_shared": round(right_shared / max(1, n_shared), 4),
        "cross_corpus_spoke_on_shared": round(spoke_shared / max(1, n_shared), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "wlasl100_clips.npz")
    p.add_argument("--ckpt", type=Path, default=ROOT / "models" / "asl50" / "sign_gru.pt")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "asl50" / "openset.json")
    p.add_argument("--conf-min", type=float, default=None)
    a = p.parse_args()

    conf = a.conf_min
    if conf is None:
        side = a.ckpt.with_name("conf_calibration.json")
        conf = float(json.loads(side.read_text())["recommended_WORD_CONF_MIN"])

    rep = evaluate(a.npz, a.ckpt, conf)
    a.out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
