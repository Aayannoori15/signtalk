"""Enumerate which parquet files the ASL Signs mirror dataset actually holds.

The mirror (`najaf456ali/asl-100-google-slr`) re-uploads the competition's raw
landmark files byte-for-byte, but only ~30% of them, scattered rather than split
by participant — probing six files suggested a participant split and probing 21
disproved it. Guessing costs a failed download per miss, so the file list is
enumerated once, at 200 rows per page, and cached.

This exists because the competition's own per-file endpoint is rate-limited to
roughly 500 downloads a day, which makes fetching 4,600 clips a nine-day job.
The dataset endpoint serving the same bytes is not capped the same way.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

MIRROR = "najaf456ali/asl-100-google-slr"
OUT = Path(__file__).resolve().parents[1] / "data" / "asl_signs_mirror" / "files.json"


def enumerate_files(max_pages: int = 1000) -> list[str]:
    paths: list[str] = []
    token: str | None = None
    for page in range(max_pages):
        cmd = [sys.executable, "-m", "kaggle", "datasets", "files", MIRROR,
               "--page-size", "200", "--csv"]
        if token:
            cmd += ["--page-token", token]
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = res.stdout
        found = re.findall(r"(train_landmark_files/\d+/\d+\.parquet)", out)
        paths.extend(found)
        tok = re.search(r"Next Page Token = (\S+)", out)
        if page % 20 == 0:
            print(f"  page {page}: {len(paths)} files", flush=True)
        if not tok or not found:
            break
        token = tok.group(1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(sorted(set(paths))))
    print(f"{len(set(paths))} files indexed -> {OUT}", flush=True)
    return sorted(set(paths))


if __name__ == "__main__":
    enumerate_files()
