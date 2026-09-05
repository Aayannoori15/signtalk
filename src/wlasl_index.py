"""WLASL dataset index built directly from the FiftyOne HF cache.

Reads ``samples.json`` from the Voxel51/WLASL HuggingFace snapshot instead of
booting FiftyOne. This gives us the three things frame-level extraction threw
away: the *video id* (needed for leak-free splits), the signer *bounding box*
(needed for reliable landmark detection on 288x192 clips), and the *frame count*
(needed to sample the whole clip instead of only its lead-in).

WLASL-N follows the official construction: the N glosses with the most videos.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_HUB = Path(
    os.environ.get(
        "WLASL_HUB",
        Path.home() / "fiftyone" / "huggingface" / "hub" / "Voxel51" / "WLASL",
    )
)


@dataclass(frozen=True)
class Clip:
    video_id: str
    path: Path
    gloss: str
    n_frames: int
    width: int
    height: int
    # signer box as (x, y, w, h) in relative coords, or None
    box: tuple[float, float, float, float] | None

    def crop_px(self, pad: float = 0.10) -> tuple[int, int, int, int] | None:
        """Signer box in pixels, padded, clamped to the frame."""
        if self.box is None:
            return None
        x, y, w, h = self.box
        x, y = x - w * pad, y - h * pad
        w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
        x0 = max(0, int(x * self.width))
        y0 = max(0, int(y * self.height))
        x1 = min(self.width, int((x + w) * self.width))
        y1 = min(self.height, int((y + h) * self.height))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        return x0, y0, x1, y1


def load_clips(hub: Path = DEFAULT_HUB) -> list[Clip]:
    samples_json = Path(hub) / "samples.json"
    if not samples_json.is_file():
        raise SystemExit(
            f"WLASL index not found at {samples_json}.\n"
            "Populate the cache once with:  bash scripts/load_wlasl.sh\n"
            "or point WLASL_HUB at an existing snapshot directory."
        )
    raw = json.loads(samples_json.read_text())["samples"]
    clips: list[Clip] = []
    for s in raw:
        gloss = (s.get("gloss") or {}).get("label")
        rel = s.get("filepath")
        if not gloss or not rel:
            continue
        path = Path(hub) / rel
        meta = s.get("metadata") or {}
        dets = (s.get("bounding_box") or {}).get("detections") or []
        box = tuple(dets[0]["bounding_box"]) if dets else None
        clips.append(
            Clip(
                video_id=Path(rel).stem,
                path=path,
                gloss=gloss,
                n_frames=int(meta.get("total_frame_count") or 0),
                width=int(meta.get("frame_width") or 0),
                height=int(meta.get("frame_height") or 0),
                box=box,  # type: ignore[arg-type]
            )
        )
    return clips


def top_n_glosses(clips: list[Clip], n: int) -> list[str]:
    """The N glosses with the most videos, ties broken alphabetically."""
    counts: dict[str, int] = {}
    for c in clips:
        counts[c.gloss] = counts.get(c.gloss, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted(g for g, _ in ranked[:n])


def subset(clips: list[Clip], n_glosses: int) -> tuple[list[Clip], list[str]]:
    if n_glosses <= 0:
        glosses = sorted({c.gloss for c in clips})
    else:
        glosses = top_n_glosses(clips, n_glosses)
    keep = set(glosses)
    return [c for c in clips if c.gloss in keep], glosses


def split_by_video(
    clips: list[Clip], seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.20
) -> dict[str, str]:
    """Deterministic, gloss-stratified, VIDEO-DISJOINT split.

    Every video lands wholly in one split, so no frame of a test clip can ever
    be seen during training. This is the single change that makes the reported
    accuracy mean anything.
    """
    import random

    by_gloss: dict[str, list[Clip]] = {}
    for c in clips:
        by_gloss.setdefault(c.gloss, []).append(c)

    assign: dict[str, str] = {}
    for gloss, group in sorted(by_gloss.items()):
        group = sorted(group, key=lambda c: c.video_id)
        random.Random(f"{seed}:{gloss}").shuffle(group)
        n = len(group)
        n_test = max(1, round(n * test_frac)) if n >= 3 else (1 if n >= 2 else 0)
        n_val = max(1, round(n * val_frac)) if n >= 5 else 0
        if n_test + n_val >= n:  # always leave at least one training clip
            n_val = 0
            n_test = min(n_test, max(0, n - 1))
        for i, c in enumerate(group):
            if i < n_test:
                assign[c.video_id] = "test"
            elif i < n_test + n_val:
                assign[c.video_id] = "val"
            else:
                assign[c.video_id] = "train"
    return assign


def summarize(clips: list[Clip], assign: dict[str, str] | None = None) -> str:
    glosses = sorted({c.gloss for c in clips})
    lines = [f"{len(clips)} videos / {len(glosses)} glosses"]
    if assign:
        for name in ("train", "val", "test"):
            sel = [c for c in clips if assign.get(c.video_id) == name]
            n_g = len({c.gloss for c in sel})
            lines.append(f"  {name:<5} {len(sel):>5} videos  {n_g:>4} glosses")
    return "\n".join(lines)
