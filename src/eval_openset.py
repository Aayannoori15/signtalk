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

# WLASL gloss -> the model label naming the SAME sign.
#
# "Shared vs out-of-vocabulary" is decided by exact string match against the
# model's class labels, so a sign both corpora contain under different names is
# counted as out-of-vocabulary -- and the correct answer for it is then taken to
# be silence, when in fact the model knows it and should speak. That penalises
# the model twice: it loses the recall it earned, and a correct answer is scored
# as a rejection failure.
#
# Only entries where the two names denote the same production belong here, not
# merely related English words. Each is justified in the comment beside it, and
# a judgment that cannot be made from the labels alone is left out rather than
# guessed: TELL/SAY/TALK and SPEECH/TALK are near-misses that were considered
# and deliberately excluded, because moving them would inflate recall on a call
# that needs the clips watched to settle.
#
# Off by default. `models/asl50/openset.json` is the number the paper quotes and
# must stay reproducible, so this applies only with --synonyms, which writes a
# separate report.
SYNONYMS: dict[str, str] = {
    # MOTHER and MOM are one sign (open-5, thumb taps the chin). The ASL Signs
    # release spells it "mom", which is what the model was trained on; WLASL
    # spells it "mother".
    "mother": "mom",
}


def gislr_signs() -> set[str]:
    """The 250 signs of the ASL Signs release, if the index map is present.

    Used only to qualify the headline: a WLASL gloss that is also a GISLR sign
    outside the 50 was pooled into the reject class during training, so the
    model was *taught* it as UNKNOWN rather than never having seen it. Silence
    is still the right answer, but it is not evidence about unseen signs.
    """
    p = ROOT / "data" / "asl_signs" / "sign_to_prediction_index_map.json"
    if not p.is_file():
        return set()
    try:
        return set(json.loads(p.read_text()))
    except (ValueError, OSError):
        return set()


def evaluate(
    npz: Path,
    ckpt: Path,
    conf_min: float,
    synonyms: dict[str, str] | None = None,
) -> dict:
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

    syn = synonyms or {}
    for clip, gold in zip(x, y):
        # A gloss the two corpora name differently is still the same sign, so
        # it is resolved to the model's label before the shared/OOV decision.
        gold = syn.get(gold, gold)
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

    # Gloss-level counts must see the same resolution the clip loop applied, or
    # a synonym would move clips between the two groups while the gloss counts
    # went on describing the unresolved split.
    resolved = {syn.get(g, g) for g in set(y.tolist())}
    oov_glosses = resolved - vocab
    # How much of the "never taught" set the model was in fact taught as UNKNOWN.
    gislr = gislr_signs()
    taught_as_unknown = sorted(oov_glosses & gislr)

    out = {
        "npz": npz.name,
        "ckpt": str(ckpt.relative_to(ROOT)),
        "conf_min": conf_min,
        "n_out_of_vocabulary": n_oov,
        "n_glosses_out_of_vocabulary": len(oov_glosses),
        # the headline: silence is the correct answer on every one of these
        "rejection_of_out_of_vocabulary": round(1 - spoke_oov / max(1, n_oov), 4),
        "spoke_on_out_of_vocabulary": spoke_oov,
        "most_common_false_words": Counter(said).most_common(8),
        "n_shared_gloss": n_shared,
        "n_glosses_shared": len(resolved & vocab),
        "cross_corpus_recall_on_shared": round(right_shared / max(1, n_shared), 4),
        "cross_corpus_spoke_on_shared": round(spoke_shared / max(1, n_shared), 4),
    }
    if syn:
        out["synonyms_applied"] = dict(sorted(syn.items()))
    if gislr:
        # Reported, never subtracted: silence is still correct on these, but
        # they are not evidence that the reject class generalises to signs the
        # model has never seen, which is what the headline is read as saying.
        out["oov_glosses_also_in_gislr_trained_as_unknown"] = taught_as_unknown
        out["n_oov_glosses_also_in_gislr"] = len(taught_as_unknown)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "wlasl100_clips.npz")
    p.add_argument("--ckpt", type=Path, default=ROOT / "models" / "asl50" / "sign_gru.pt")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "asl50" / "openset.json")
    p.add_argument("--conf-min", type=float, default=None)
    p.add_argument(
        "--synonyms",
        action="store_true",
        help="resolve glosses the two corpora name differently (see SYNONYMS). "
             "Off by default so models/asl50/openset.json stays reproducible; "
             "pair it with --out to write a separate report.",
    )
    a = p.parse_args()

    conf = a.conf_min
    if conf is None:
        side = a.ckpt.with_name("conf_calibration.json")
        conf = float(json.loads(side.read_text())["recommended_WORD_CONF_MIN"])

    rep = evaluate(a.npz, a.ckpt, conf, SYNONYMS if a.synonyms else None)
    a.out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
