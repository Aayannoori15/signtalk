"""Quantify the evaluation bug in the original frame-level protocol.

The first pipeline turned every frame of every video into an independent
sample and then called ``train_test_split`` on those frames. Frames from one
video are near-duplicates, so a random split puts near-copies of each test
frame into the training set. The resulting accuracy measures memorisation of
individual videos, not recognition of a sign.

This script trains ONE model per protocol on the SAME frames and reports both
numbers, so the paper can state the size of the gap instead of asserting it.

    protocol A (original)  random split over frames
    protocol B (correct)   video-disjoint split, scored per video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_clips import load_clips_npz, topk_acc


def fit_frame_model(xf, yf, seed=42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rf = RandomForestClassifier(
        n_estimators=250, max_depth=32, n_jobs=-1, random_state=seed
    )
    nn = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=120,
            early_stopping=True,
            n_iter_no_change=8,
            random_state=seed,
        ),
    )
    rf.fit(xf, yf)
    nn.fit(xf, yf)
    return rf, nn


def proba(rf, nn, xs, n_classes):
    def full(model):
        p = model.predict_proba(xs)
        out = np.zeros((len(xs), n_classes), np.float32)
        out[:, model.classes_] = p
        return out

    return 0.4 * full(rf) + 0.6 * full(nn)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=ROOT / "data" / "wlasl100_clips.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "leakage_report.json")
    args = ap.parse_args()

    # load_clips_npz returns six values; the trailing npz handle is unused here,
    # as is `vids` (protocol B splits on the `split` column, not on video ids).
    # Unpacking five raised ValueError, so this script could never run from a
    # clean checkout -- it has been broken since the initial commit.
    x, y, split, _vids, classes, _blob = load_clips_npz(args.npz)
    n_c = len(classes)
    n_clips, T, D = x.shape

    # explode clips back into independent frames, exactly as the old pipeline did
    xf = x.reshape(n_clips * T, D)
    yf = np.repeat(y, T)
    clip_of = np.repeat(np.arange(n_clips), T)
    split_f = np.repeat(split, T)

    # ---- protocol A: random split over frames (the original protocol) ----
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(xf))
    cut = int(0.85 * len(perm))
    tr_a, te_a = perm[:cut], perm[cut:]
    rf_a, nn_a = fit_frame_model(xf[tr_a], yf[tr_a])
    acc_a = topk_acc(proba(rf_a, nn_a, xf[te_a], n_c), yf[te_a], 1)

    # ---- protocol B: video-disjoint split, scored per video ----
    tr_b = np.isin(split_f, ["train", "val"])
    te_b = split_f == "test"
    rf_b, nn_b = fit_frame_model(xf[tr_b], yf[tr_b])
    p_frames = proba(rf_b, nn_b, xf[te_b], n_c)
    acc_b_frame = topk_acc(p_frames, yf[te_b], 1)

    # aggregate frame votes into one prediction per test video
    test_clips = np.unique(clip_of[te_b])
    cl = clip_of[te_b]
    p_video = np.stack([p_frames[cl == c].mean(0) for c in test_clips])
    y_video = np.array([y[c] for c in test_clips])
    acc_b_video = topk_acc(p_video, y_video, 1)

    report = {
        "dataset": args.npz.name,
        "n_classes": n_c,
        "n_clips": int(n_clips),
        "frames_per_clip": int(T),
        "chance_top1": 1.0 / n_c,
        "protocol_A_random_frame_split_top1": acc_a,
        "protocol_B_video_disjoint_frame_top1": acc_b_frame,
        "protocol_B_video_disjoint_video_top1": acc_b_video,
        "inflation_factor": round(acc_a / max(acc_b_video, 1e-9), 2),
        "note": (
            "Protocol A is the original evaluation. Its score is inflated because "
            "near-duplicate frames of each test video appear in training."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
