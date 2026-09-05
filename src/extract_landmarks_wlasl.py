"""Run MediaPipe hand landmark extraction over FiftyOne Voxel51/WLASL video dataset -> data/landmarks_wlasl.npz"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fiftyone as fo
from src.features import apply_clahe, landmarks_to_vector
from src.hands import HandTracker


def get_sample_label(sample) -> str | None:
    for attr in ("gloss", "label", "target", "ground_truth", "class_name"):
        val = getattr(sample, attr, None)
        if val is None:
            continue
        if isinstance(val, str) and val:
            return val
        label_str = getattr(val, "label", None)
        if isinstance(label_str, str) and label_str:
            return label_str
        if isinstance(val, dict) and "label" in val:
            return str(val["label"])
    return None


def load_wlasl_dataset(dataset_name: str = "Voxel51/WLASL"):
    datasets = fo.list_datasets()
    if dataset_name in datasets:
        return fo.load_dataset(dataset_name)
    
    sanitized_name = dataset_name.replace("/", "-")
    if sanitized_name in datasets:
        return fo.load_dataset(sanitized_name)

    if datasets:
        for name in datasets:
            if "wlasl" in name.lower():
                return fo.load_dataset(name)

    import fiftyone.utils.huggingface as fouh
    return fouh.load_from_hub(dataset_name)


def extract_wlasl(
    dataset_name: str = "Voxel51/WLASL",
    out_path: Path = ROOT / "data" / "landmarks_wlasl.npz",
    max_samples: int = 0,
    max_frames_per_video: int = 30,
    skip_clahe: bool = False,
) -> None:
    print(f"Loading WLASL FiftyOne dataset...")
    dataset = load_wlasl_dataset(dataset_name)

    print(f"Dataset '{dataset.name}' loaded with {len(dataset)} samples.")
    samples = dataset.limit(max_samples) if max_samples > 0 else dataset

    tracker = HandTracker(video=True)
    xs, ys = [], []

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(iterable, desc=""):
            print(desc)
            return iterable

    processed = 0
    detected_frames = 0
    skipped_no_label = 0
    skipped_no_file = 0

    for sample in tqdm(samples, desc="Processing WLASL videos"):
        label = get_sample_label(sample)
        if not label:
            skipped_no_label += 1
            continue

        video_path = getattr(sample, "filepath", None)
        if not video_path or not Path(video_path).exists():
            skipped_no_file += 1
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            skipped_no_file += 1
            continue

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if max_frames_per_video > 0 and frame_count > max_frames_per_video:
                break

            if not skip_clahe:
                frame = apply_clahe(frame)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            xyz = tracker.detect_rgb(rgb)
            if xyz is not None:
                vec = landmarks_to_vector(xyz)
                xs.append(vec)
                ys.append(label)
                detected_frames += 1

        cap.release()
        processed += 1

    tracker.close()

    print(f"\nExtraction summary: processed={processed}, skipped_no_label={skipped_no_label}, skipped_no_file={skipped_no_file}, detected_frames={detected_frames}")

    if not xs:
        raise SystemExit("No hand landmarks were detected across the processed videos.")

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, x=np.stack(xs), y=np.array(ys))
    print(f"\nDone! Extracted {len(xs)} landmark frames from {processed} videos across {len(set(ys))} classes.")
    print(f"Saved -> {out_path}")


def main():
    p = argparse.ArgumentParser(description="Extract landmarks from FiftyOne WLASL dataset")
    p.add_argument("--dataset", type=str, default="Voxel51/WLASL", help="FiftyOne dataset name")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "landmarks_wlasl.npz", help="Output .npz file")
    p.add_argument("--max-samples", type=int, default=0, help="Max videos to process (0 = all)")
    p.add_argument("--max-frames", type=int, default=30, help="Max frames per video to extract landmarks from")
    p.add_argument("--skip-clahe", action="store_true", help="Skip CLAHE image enhancement")
    args = p.parse_args()

    extract_wlasl(
        dataset_name=args.dataset,
        out_path=args.out,
        max_samples=args.max_samples,
        max_frames_per_video=args.max_frames,
        skip_clahe=args.skip_clahe,
    )


if __name__ == "__main__":
    main()
