"""Shards -> the npz `src/train_clips.py` reads, split by SIGNER.

The split is participant-disjoint, which is stronger than the video-disjoint
rule in CLAUDE.md rather than a departure from it. WLASL's leakage came from
frames of one video landing on both sides; here the same 21 people sign every
word, so holding out videos would still let the model see each test signer's
hands, build, camera and lighting during training. Held-out *people* is the only
split that answers the question the demo actually poses — will this work for
someone it has never seen?

That makes the number lower and honest. A video-disjoint split over this data
would read several points higher and mean less.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "data" / "asl_signs" / "shards"


def load_shards(shards: Path = SHARDS):
    """Concatenate the shards, keeping one copy of each sequence.

    Deduplication is not optional: the shards were written by two different
    fetchers (the rate-limited per-file loop and the archive stream) and both
    were pointed at the same sequences. A duplicated clip would land in train
    AND test under a clip-level split, which is precisely the leakage this
    project exists to eliminate — so the guard belongs here, not in a comment.
    """
    X, y, part, vid = [], [], [], []
    for f in sorted(shards.glob("shard_*.npz")):
        try:
            d = np.load(f, allow_pickle=False)
        except Exception:
            continue  # a shard truncated by a kill is simply skipped
        X.append(d["X"]); y.append(d["y"])
        part.append(d["participant"]); vid.append(d["video"])
    if not X:
        raise SystemExit(f"no shards in {shards}")
    X = np.concatenate(X); y = np.concatenate(y)
    part = np.concatenate(part); vid = np.concatenate(vid)

    _, first = np.unique(vid, return_index=True)
    first.sort()
    dropped = len(vid) - len(first)
    if dropped:
        print(f"deduplicated {dropped} repeated sequences", flush=True)
    return X[first], y[first], part[first], vid[first]


def signer_split(part: np.ndarray, n_val: int = 3, n_test: int = 4,
                 seed: int = 0) -> np.ndarray:
    """Assign every clip to train/val/test by which person signed it.

    Signers are drawn at random rather than by clip count: picking the smallest
    contributors for the test set would quietly make the test easier.
    """
    people = sorted(set(part.tolist()))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(people))
    test = {people[i] for i in order[:n_test]}
    val = {people[i] for i in order[n_test : n_test + n_val]}
    return np.array(["test" if p in test else "val" if p in val else "train"
                     for p in part])


UNKNOWN = "unknown"


def cap_per_gloss(y: np.ndarray, cap: int, seed: int = 0) -> np.ndarray:
    """Keep at most `cap` clips per NAMED sign, so no word dominates the loss.

    The download finishes signs at different times, so without this the model
    would see 40 examples of one word and 12 of another purely because of the
    order files arrived — an artefact of the network, not of the data.

    The reject class is deliberately exempt. It is not a 51st word competing for
    balance; it stands in for the ~200 signs the model must refuse, and capping
    it to one word's worth is what turns "stays quiet on signs it was not
    taught" back into "confidently names the nearest of the 50" — the exact
    failure this vocabulary was rebuilt to fix.
    """
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(y), bool)
    for g in set(y.tolist()):
        idx = np.flatnonzero(y == g)
        if g == UNKNOWN:
            keep[idx] = True
            continue
        keep[rng.permutation(idx)[:cap]] = True
    return keep


def clip_split(y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Random split over CLIPS, ignoring who signed them.

    This is the weaker protocol, kept only for the comparison `signer_split`
    invites: it lets the model study a test signer's hands, build and camera
    during training, so the number it produces is optimistic. It exists to
    measure that optimism, exactly as `src/eval_leakage.py` does for WLASL, and
    must never be reported as the model's accuracy.
    """
    rng = np.random.default_rng(seed)
    out = np.array(["train"] * len(y), dtype=object)
    for g in set(y.tolist()):
        idx = rng.permutation(np.flatnonzero(y == g))
        n_te = max(1, int(round(0.18 * len(idx))))
        n_va = max(1, int(round(0.15 * len(idx))))
        out[idx[:n_te]] = "test"
        out[idx[n_te : n_te + n_va]] = "val"
    return out.astype(str)


def build(out: Path, cap: int = 0, n_val: int = 3, n_test: int = 4,
          seed: int = 0, mode: str = "signer") -> dict:
    X, y, part, vid = load_shards()
    if cap:
        m = cap_per_gloss(y, cap, seed)
        X, y, part, vid = X[m], y[m], part[m], vid[m]
    split = (signer_split(part, n_val=n_val, n_test=n_test, seed=seed)
             if mode == "signer" else clip_split(y, seed=seed))

    out.parent.mkdir(parents=True, exist_ok=True)
    # key names match src/train_clips.py's loader
    np.savez_compressed(out, x=X, y=y, split=split, video_id=vid, participant=part,
                        protocol=("participant-disjoint (held-out signers)"
                                  if mode == "signer" else
                                  "random split over clips (WEAK — comparison only)"))

    counts = Counter(y.tolist())
    voc = {k: v for k, v in counts.items() if k != "unknown"}
    per_split = {s: int((split == s).sum()) for s in ("train", "val", "test")}
    test_voc = Counter(y[(split == "test") & (y != "unknown")].tolist())
    summary = {
        "out": str(out),
        "n_clips": int(len(X)),
        "n_classes": int(len(counts)),
        "n_signs": len(voc),
        "n_unknown": int(counts.get("unknown", 0)),
        "split": ("participant-disjoint (held-out signers)" if mode == "signer"
                  else "random split over clips (WEAK — comparison only)"),
        "signers": {"total": int(len(set(part.tolist()))),
                    "test": sorted({p for p, s in zip(part, split) if s == "test"}),
                    "val": sorted({p for p, s in zip(part, split) if s == "val"})},
        "clips_per_split": per_split,
        "clips_per_sign": {"min": min(voc.values()), "median": int(np.median(list(voc.values()))),
                           "max": max(voc.values())} if voc else {},
        "test_clips_per_sign": {"min": min(test_voc.values()) if test_voc else 0,
                                "median": int(np.median(list(test_voc.values()))) if test_voc else 0},
        "chance": round(1.0 / len(counts), 4),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "asl50_clips.npz")
    p.add_argument("--cap", type=int, default=0, help="max clips per gloss (0 = all)")
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--n-test", type=int, default=4)
    p.add_argument("--mode", choices=["signer", "clip"], default="signer")
    a = p.parse_args()
    build(a.out, cap=a.cap, n_val=a.n_val, n_test=a.n_test, mode=a.mode)
