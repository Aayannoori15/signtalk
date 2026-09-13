"""Reference animations for the deployed vocabulary -> frontend/sign_guides.json.

A user who signs a word the model does not know sees silence, and has no way to
tell whether the sign was wrong or the word was simply not in the vocabulary.
The fix is to show them the sign. These guides are decoded from the *training
clips themselves* rather than drawn or linked from a dictionary, so what the
user is shown is the variant the model was actually taught -- a dictionary
illustration of a different regional variant would teach them a sign this model
then rejects.

`encode_frame` is not fully invertible (absolute hand size is normalised away),
but everything a learner needs -- handshape, both hands, and where on the body
the sign is made -- survives, because those are exactly the things the feature
was built to keep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.features import (
    IDX_LEFT_FLAG,
    IDX_POSE_FLAG,
    IDX_RIGHT_FLAG,
    NUM_LANDMARKS,
    POSE_PTS,
    SL_LEFT_SHAPE,
    SL_LEFT_WRIST,
    SL_POSE,
    SL_RIGHT_SHAPE,
    SL_RIGHT_WRIST,
)

# Hand shape is stored scaled so its farthest landmark from the wrist sits at
# norm 1, which discards absolute size. Redrawing needs some size back, so use
# an anatomical constant: wrist-to-fingertip is roughly 0.45 of shoulder width,
# and the body frame's unit IS shoulder width.
HAND_SCALE = 0.45

UNKNOWN = "unknown"


def _xy(vec: np.ndarray, n: int) -> np.ndarray:
    """Flat (n*3,) xyz -> (n, 2), dropping z. The guide is drawn in 2-D."""
    return vec.reshape(n, 3)[:, :2]


def decode_frame(f: np.ndarray) -> dict:
    """One FRAME_DIM vector -> body-frame points for drawing."""
    out: dict[str, list] = {"p": []}
    if f[IDX_POSE_FLAG] > 0.5:
        out["p"] = _xy(f[SL_POSE], POSE_PTS).round(3).ravel().tolist()
    for key, shape, flag, wrist in (
        ("r", SL_RIGHT_SHAPE, IDX_RIGHT_FLAG, SL_RIGHT_WRIST),
        ("l", SL_LEFT_SHAPE, IDX_LEFT_FLAG, SL_LEFT_WRIST),
    ):
        if f[flag] > 0.5:
            pts = _xy(f[shape], NUM_LANDMARKS) * HAND_SCALE + f[wrist][:2]
            out[key] = pts.round(3).ravel().tolist()
    return out


def presence(clip: np.ndarray) -> float:
    """How much of the clip actually has a pose and at least one hand.

    The medoid of a class can still be a clip where tracking dropped out, which
    renders as a skeleton that blinks. Score presence first and pick the medoid
    only among clips that are well tracked.
    """
    has_hand = np.maximum(clip[:, IDX_RIGHT_FLAG], clip[:, IDX_LEFT_FLAG])
    return float(np.minimum(has_hand, clip[:, IDX_POSE_FLAG]).mean())


def pick_example(clips: np.ndarray) -> int:
    """Index of the most typical well-tracked clip in a class.

    The medoid, not the first clip: the first is an arbitrary draw and may be a
    sloppy or atypical production, and a guide showing an outlier teaches the
    user a sign the model is least confident about.

    Presence must be *exactly* 1: two dropped frames out of 32 is a 6% gap the
    training pipeline does not care about at all, but in a looping animation it
    is a hand that vanishes and comes back twice a second. Every class here has
    at least 23 clips with no dropout, so the strict bar costs nothing; the
    looser tiers below only matter for a vocabulary this data cannot cover.
    """
    p = np.array([presence(c) for c in clips])
    for bar in (1.0, 0.9, 0.0):
        keep = np.flatnonzero(p >= bar)
        if len(keep):
            break
    flat = clips[keep].reshape(len(keep), -1)
    d = np.linalg.norm(flat - flat.mean(0, keepdims=True), axis=1)
    return int(keep[int(np.argmin(d))])


def build(
    npz: Path,
    out: Path,
    exclude: set[str] | None = None,
    view_from: Path | None = None,
) -> dict:
    """Guides for every gloss in `npz`, minus `exclude`.

    `exclude` + `view_from` exist for the open-set study condition: the prompts
    there are real ASL signs from WLASL that the deployed model was never
    taught, so they must be excluded from the model's own vocabulary and drawn
    in the *same* box. A different framing would be a visual cue telling the
    participant which condition a trial belongs to.
    """
    d = np.load(npz, allow_pickle=True)
    x, y = d["x"], d["y"]
    video_id = d["video_id"] if "video_id" in d.files else np.array([""] * len(y))
    participant = d["participant"] if "participant" in d.files else np.array([""] * len(y))

    skip = {UNKNOWN} | (exclude or set())
    guides = {}
    for gloss in sorted(set(y.tolist())):
        if gloss in skip:
            continue  # the reject class has no sign; `exclude` is the study's
        idx = np.flatnonzero(y == gloss)
        pick = idx[pick_example(x[idx])]
        guides[gloss] = {
            "frames": [decode_frame(f) for f in x[pick]],
            "video_id": str(video_id[pick]),
            "participant": str(participant[pick]),
            "n_clips": int(len(idx)),
        }

    # One framing for every sign, not a per-sign autofit. Where a sign is made
    # -- forehead vs chin vs chest -- is a phonological contrast, so rescaling
    # each sign to fill the box would erase the very thing that separates them.
    #
    # The box is driven by the hands and the head, not by the full extent of
    # every landmark: the elbows swing much wider than the signing space, and
    # letting them set the width shrinks the hands -- the part being taught --
    # to a smudge.
    def _stack(key):
        return np.concatenate(
            [
                np.array(fr[key], np.float32).reshape(-1, 2)
                for g in guides.values()
                for fr in g["frames"]
                if fr.get(key)
            ]
        )

    hands = np.concatenate([_stack("r"), _stack("l")])
    pose = _stack("p")
    # P99.5 and not a round 98: the percentile is over individual landmarks, but
    # a hand is 21 of them, so leaving 2% of points outside clipped a visible
    # finger off 6% of frames -- and all of `dad`, whose whole contrast with
    # `mom` is that it is made higher. P99.5 costs ~2% of apparent hand size and
    # takes clipping to 0.4%. Measured, not guessed; re-measure if the
    # vocabulary changes.
    Q = 99.5
    # Symmetric in x: the signer is centred on the body midline by construction,
    # and an asymmetric box would make mirrored signs look different.
    x_half = max(0.75, float(np.percentile(np.abs(hands[:, 0]), Q)))
    # A hand raised above the head sets the top, not the head alone.
    y_top = min(
        float(np.percentile(pose[:, 1], 1)) - 0.34,  # room to draw the head
        float(np.percentile(hands[:, 1], 100 - Q)),
    )
    y_bot = max(
        float(np.percentile(hands[:, 1], Q)), float(np.percentile(pose[:, 1], 98))
    )
    pad = 0.06 * (y_bot - y_top)
    view = {
        "x0": round(-x_half - pad, 3),
        "y0": round(y_top - pad, 3),
        "x1": round(x_half + pad, 3),
        "y1": round(y_bot + pad, 3),
    }
    if view_from is not None:
        view = json.loads(view_from.read_text())["view"]

    payload = {
        "source": npz.name,
        "hand_scale": HAND_SCALE,
        "view": view,
        "signs": guides,
    }
    out.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=Path, default=Path("data/asl50_clips.npz"))
    ap.add_argument("--out", type=Path, default=Path("frontend/sign_guides.json"))
    ap.add_argument(
        "--exclude-ckpt",
        type=Path,
        help="drop every gloss this checkpoint can predict, leaving only signs "
        "it was never taught (the open-set study prompts)",
    )
    ap.add_argument(
        "--view-from",
        type=Path,
        help="reuse the framing of an existing guide file, so two guide sets "
        "are visually indistinguishable",
    )
    a = ap.parse_args()

    exclude = None
    if a.exclude_ckpt:
        import torch

        ck = torch.load(a.exclude_ckpt, map_location="cpu", weights_only=False)
        exclude = set(ck["classes"])

    p = build(a.clips, a.out, exclude=exclude, view_from=a.view_from)
    kb = a.out.stat().st_size / 1024
    print(f"{len(p['signs'])} signs -> {a.out} ({kb:.0f} KB)")
    print(f"view {p['view']}")


if __name__ == "__main__":
    main()
