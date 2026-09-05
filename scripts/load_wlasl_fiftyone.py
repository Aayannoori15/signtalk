#!/usr/bin/env python3
"""Load Voxel51/WLASL dataset from Hugging Face Hub using FiftyOne and launch FiftyOne App.

Usage:
    python scripts/load_wlasl_fiftyone.py [--max-samples N] [--token HF_TOKEN] [--no-wait]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fiftyone as fo
import fiftyone.utils.huggingface as fouh


def load_and_launch(
    max_samples: int | None = None,
    token: str | None = None,
    wait: bool = True,
):
    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    
    kwargs = {}
    if max_samples is not None and max_samples > 0:
        kwargs["max_samples"] = max_samples
        print(f"Limiting load to max_samples={max_samples}")

    if hf_token:
        kwargs["token"] = hf_token
        print("Using provided Hugging Face token for authentication.")
    else:
        print("Tip: If you encounter 429 Rate Limits, set HF_TOKEN environment variable or pass --token YOUR_TOKEN.")

    print("Loading dataset 'Voxel51/WLASL' from Hugging Face Hub using FiftyOne...")
    try:
        dataset = fouh.load_from_hub("Voxel51/WLASL", **kwargs)
    except Exception as e:
        print(f"\n[ERROR] Failed to load dataset: {e}")
        print("\n--- TROUBLESHOOTING HTTP 429 RATE LIMITS ---")
        print("1. Set a Hugging Face token: export HF_TOKEN=hf_... then re-run this script.")
        print("2. Download a smaller sample subset first: python scripts/load_wlasl_fiftyone.py --max-samples 100")
        print("3. Simply re-run: HF caches downloaded files, so re-running will resume where it stopped.")
        sys.exit(1)

    print(f"Dataset successfully loaded: '{dataset.name}' ({len(dataset)} samples)")

    print("Launching FiftyOne App...")
    session = fo.launch_app(dataset)

    if wait:
        print("FiftyOne App is running. Press Ctrl+C or call session.wait() to keep session active.")
        try:
            session.wait()
        except KeyboardInterrupt:
            print("\nClosing FiftyOne session.")

    return dataset, session


def main():
    parser = argparse.ArgumentParser(description="Load Voxel51/WLASL via FiftyOne")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of samples to load")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face User Access Token")
    parser.add_argument("--no-wait", action="store_true", help="Do not wait for process termination after launching app")
    args = parser.parse_args()

    load_and_launch(
        max_samples=args.max_samples,
        token=args.token,
        wait=not args.no_wait,
    )


if __name__ == "__main__":
    main()
