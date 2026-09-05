"""Run hand landmark extraction over ASL image folders -> data/landmarks.npz"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import CLASSES, apply_clahe, landmarks_to_vector
from src.hands import HandTracker


def find_class_dir(root: Path, name: str) -> Path | None:
    hits = list(root.rglob(name))
    dirs = [p for p in hits if p.is_dir() and p.name == name]
    return dirs[0] if dirs else None


def extract(data_root: Path, out_path: Path, max_per_class: int, skip_clahe: bool) -> None:
    data_root = data_root.resolve()
    if not data_root.exists():
        raise SystemExit(f"dataset folder missing: {data_root}")

    tracker = HandTracker(video=False)
    xs, ys = [], []
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, desc=""):
            print(desc)
            return x

    found_any = False
    for label in CLASSES:
        folder = find_class_dir(data_root, label)
        if folder is None:
            print(f"skip missing class folder: {label}")
            continue
        found_any = True
        files = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if max_per_class > 0:
            files = files[:max_per_class]
        kept = 0
        for img_path in tqdm(files, desc=label):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            if not skip_clahe:
                bgr = apply_clahe(bgr)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            xyz = tracker.detect_rgb(rgb)
            if xyz is None:
                continue
            xs.append(landmarks_to_vector(xyz))
            ys.append(label)
            kept += 1
        print(f"{label}: {kept}/{len(files)} with a hand")
    tracker.close()
    if not found_any:
        raise SystemExit(
            f"No class folders (A, B, …) under {data_root}. "
            "Unzip ASL alphabet so paths look like data/raw/asl_alphabet_train/A/*.jpg"
        )
    if not xs:
        raise SystemExit("No landmarks extracted (hands not detected).")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, x=np.stack(xs), y=np.array(ys))
    print(f"saved {len(xs)} samples -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "landmarks.npz")
    p.add_argument("--max-per-class", type=int, default=800)
    p.add_argument("--skip-clahe", action="store_true")
    args = p.parse_args()
    extract(args.data, args.out, args.max_per_class, args.skip_clahe)


if __name__ == "__main__":
    main()
