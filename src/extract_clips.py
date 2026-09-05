"""Clip-level landmark extraction for WLASL -> data/wlasl<N>_clips.npz

Differences from the original frame-level extractor, each of which was a
correctness bug rather than a tuning choice:

  1. one sample per VIDEO, not per frame (a word sign is a trajectory)
  2. frames sampled across the WHOLE clip, not the first 30
  3. both hands + upper-body pose, not one hand
  4. the video id and the split are stored, so evaluation can be leak-free
  5. the signer bounding box is used to crop before detection
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import CLIP_LEN, FRAME_DIM, apply_clahe, encode_frame, resample_clip
from src.vocab import DAILY, UNKNOWN, label_of
from src.wlasl_index import Clip, load_clips, split_by_video, subset

_TRACKER = None


def _tracker(use_pose: bool):
    global _TRACKER
    if _TRACKER is None:
        from src.holistic import HolisticTracker

        _TRACKER = HolisticTracker(video=True, use_pose=use_pose)
    return _TRACKER


def read_indices(n_frames: int, max_read: int) -> set[int]:
    """Frame indices to decode, spread across the whole video.

    An empty set means "decode every frame" and is what a video with unknown
    length gets — the caller treats it as no filter, rather than reading only
    frame 0.
    """
    if n_frames <= 0 or max_read <= 0:
        return set()
    if n_frames <= max_read:
        return set(range(n_frames))
    return set(np.linspace(0, n_frames - 1, max_read).astype(int).tolist())


def encode_video(
    clip: Clip, max_read: int, use_pose: bool, use_clahe: bool, use_crop: bool
) -> np.ndarray | None:
    """One video -> (CLIP_LEN, FRAME_DIM), or None when no hand is ever seen."""
    import cv2

    cap = cv2.VideoCapture(str(clip.path))
    if not cap.isOpened():
        return None
    tracker = _tracker(use_pose)
    tracker.reset_time()

    wanted = read_indices(clip.n_frames, max_read)
    crop = clip.crop_px() if use_crop else None
    seq: list[np.ndarray] = []
    seen_hand = False
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted or not wanted:
            if crop is not None and frame.shape[1] == clip.width:
                x0, y0, x1, y1 = crop
                frame = frame[y0:y1, x0:x1]
            if use_clahe:
                frame = apply_clahe(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det = tracker.detect_rgb(rgb)
            seq.append(encode_frame(det.right, det.left, det.pose))
            seen_hand = seen_hand or det.any_hand
        i += 1
    cap.release()
    if not seq or not seen_hand:
        return None
    return resample_clip(np.stack(seq), CLIP_LEN)


def _job(args):
    clip, max_read, use_pose, use_clahe, use_crop = args
    try:
        arr = encode_video(clip, max_read, use_pose, use_clahe, use_crop)
    except Exception as exc:  # one bad video must not kill a 20-minute run
        print(f"[skip] {clip.video_id}: {exc}", flush=True)
        return clip.video_id, clip.gloss, None
    return clip.video_id, clip.gloss, arr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--glosses", type=int, default=100, help="WLASL-N subset (0 = all 2000)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--max-read", type=int, default=48, help="frames decoded per video")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--no-pose", action="store_true")
    p.add_argument("--no-clahe", action="store_true")
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="debug: only N videos")
    p.add_argument(
        "--daily",
        action="store_true",
        help="extract the everyday vocabulary in src/vocab.py plus an "
        "'unknown' reject class sampled from the remaining glosses",
    )
    p.add_argument(
        "--unknown-per-class",
        type=float,
        default=3.0,
        help="unknown videos per vocabulary word. The reject class must be "
        "varied enough to cover 'any sign that is not in the vocabulary', but "
        "letting it dominate the batch trains a model that answers 'unknown' "
        "to everything.",
    )
    args = p.parse_args()

    if args.daily:
        out = args.out or ROOT / "data" / "daily_clips.npz"
        all_clips = [c for c in load_clips() if c.path.is_file()]
        wanted = set(DAILY.values())
        vocab_clips = [c for c in all_clips if c.gloss in wanted]
        others = [c for c in all_clips if c.gloss not in wanted]
        # Sample the negatives across as many distinct glosses as possible: a
        # reject class built from a handful of signs learns those signs, not
        # "not in the vocabulary".
        import random

        by_gloss: dict[str, list] = {}
        for c in others:
            by_gloss.setdefault(c.gloss, []).append(c)
        rng = random.Random(42)
        budget = int(args.unknown_per_class * len(wanted))
        pool = sorted(by_gloss)
        rng.shuffle(pool)
        unknown_clips, i = [], 0
        while len(unknown_clips) < budget and pool:
            g = pool[i % len(pool)]
            group = by_gloss[g]
            if group:
                unknown_clips.append(group.pop(rng.randrange(len(group))))
            i += 1
            if i > budget * 20:
                break
        # Relabel now, before the split is computed. `split_by_video` stratifies
        # per label, and the unknown negatives are one video per gloss: split on
        # the raw gloss and every single-video gloss lands in train, leaving the
        # test set with almost no unknown examples to measure rejection on.
        import dataclasses

        clips = [
            dataclasses.replace(c, gloss=label_of(c.gloss))
            for c in vocab_clips + unknown_clips
        ]
        glosses = sorted(set(DAILY)) + [UNKNOWN]
        print(
            f"daily vocabulary: {len(vocab_clips)} videos / {len(wanted)} words"
            f"  +  {len(unknown_clips)} unknown videos"
            f" from {len({c.gloss for c in unknown_clips})} other glosses",
            flush=True,
        )
    else:
        out = args.out or ROOT / "data" / f"wlasl{args.glosses or 2000}_clips.npz"
        clips, glosses = subset(load_clips(), args.glosses)
        clips = [c for c in clips if c.path.is_file()]
    if args.limit:
        clips = clips[: args.limit]
    assign = split_by_video(clips)
    print(f"encoding {len(clips)} videos / {len(glosses)} glosses -> {out}", flush=True)

    jobs = [
        (c, args.max_read, not args.no_pose, not args.no_clahe, not args.no_crop)
        for c in clips
    ]
    results = []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, r in enumerate(ex.map(_job, jobs, chunksize=4), 1):
                results.append(r)
                if k % 100 == 0:
                    print(f"  {k}/{len(jobs)}", flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            results.append(_job(j))
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)

    xs, ys, vids, splits = [], [], [], []
    dropped = 0
    for vid, gloss, arr in results:
        if arr is None:
            dropped += 1
            continue
        xs.append(arr)
        ys.append(gloss)
        vids.append(vid)
        splits.append(assign.get(vid, "train"))

    if not xs:
        raise SystemExit("no clips encoded — check the WLASL cache path")

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x=np.stack(xs).astype(np.float32),
        y=np.array(ys),
        video_id=np.array(vids),
        split=np.array(splits),
        glosses=np.array(glosses),
    )
    kept = len(xs)
    print(
        f"\nsaved {kept} clips (dropped {dropped} with no hand detected) "
        f"shape={np.stack(xs).shape} -> {out}"
    )
    for name in ("train", "val", "test"):
        print(f"  {name:<5} {splits.count(name)}")


if __name__ == "__main__":
    main()
