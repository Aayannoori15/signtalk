"""Pull every clip we need in ONE request, by streaming the competition archive.

Why this exists: the per-file endpoint is rate limited to a few hundred requests
per window, which degraded to ~4 files per 90 minutes and would have taken two
weeks to finish. The whole-archive download is a single API call returning a
presigned URL, and that URL is ordinary HTTPS with no limit — so one request
buys the entire dataset.

The archive is far bigger than this machine's free space, so it is never stored.
`stream_archive` reads it front-to-back off the socket; each wanted parquet is
decoded to its (32, 150) clip and dropped. Peak disk is the output, ~19 KB per
clip.

Decoding runs on worker threads because it must not stall the socket: pandas
takes ~80 ms per file and the stream delivers faster than that, so inline
decoding would throttle the download to the speed of the CPU.
"""

from __future__ import annotations

import argparse
import io
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asl_signs import RAW, SHARDS, TRAIN_CSV, parquet_to_clip
from stream_archive import archive_url, stream_entries
from vocab import UNKNOWN, label50_of


def wanted_paths(per_unknown: int = 20) -> dict:
    """path -> gloss for everything worth keeping.

    All clips of the 50 signs, because the stream passes them exactly once and
    a second pass costs another 47 GB. Negatives are capped per sign but spread
    across all 200 out-of-vocabulary signs: the reject class needs breadth.
    """
    import pandas as pd

    df = pd.read_csv(TRAIN_CSV)
    df["gloss"] = [label50_of(s) for s in df["sign"]]
    keep = {}
    for gloss, grp in df.groupby("gloss"):
        if gloss == UNKNOWN:
            for _, sub in grp.groupby("sign"):
                for r in sub.head(per_unknown).itertuples(index=False):
                    keep[r.path] = (UNKNOWN, str(r.participant_id), str(r.sequence_id))
            continue
        for r in grp.itertuples(index=False):
            keep[r.path] = (gloss, str(r.participant_id), str(r.sequence_id))
    return keep


def run(per_unknown: int = 20, workers: int = 4, shard_every: int = 500) -> dict:
    keep = wanted_paths(per_unknown)
    print(f"want {len(keep)} clips from the archive", flush=True)

    SHARDS.mkdir(parents=True, exist_ok=True)
    existing = len(list(SHARDS.glob("shard_*.npz")))

    q: queue.Queue = queue.Queue(maxsize=64)
    out_lock = threading.Lock()
    state = {"clips": [], "y": [], "part": [], "vid": [], "n": 0, "shards": existing,
             "bytes": 0, "errors": 0}

    def worker():
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                return
            name, data = item
            gloss, part, seq = keep[name]
            try:
                clip = parquet_to_clip(io.BytesIO(data))
            except Exception:
                with out_lock:
                    state["errors"] += 1
                q.task_done()
                continue
            with out_lock:
                state["clips"].append(clip); state["y"].append(gloss)
                state["part"].append(part); state["vid"].append(seq)
                state["n"] += 1
                if len(state["clips"]) >= shard_every:
                    _flush(state)
            q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()

    t0 = time.time()
    url = archive_url()
    print("got presigned url — streaming (no further api calls)", flush=True)
    last = t0
    for name, data in stream_entries(url, lambda n: n in keep):
        state["bytes"] += len(data)
        q.put((name, data))
        if time.time() - last > 60:
            el = time.time() - t0
            print(f"  {state['n']} clips · {el/60:.0f} min · {state['errors']} errors",
                  flush=True)
            last = time.time()

    q.join()
    for _ in threads:
        q.put(None)
    with out_lock:
        _flush(state)

    summary = {"clips": state["n"], "errors": state["errors"],
               "minutes": round((time.time() - t0) / 60, 1),
               "shards_written": state["shards"] - existing}
    print(json.dumps(summary, indent=2), flush=True)
    (ROOT / "models" / "stream_extract.json").write_text(json.dumps(summary, indent=2))
    return summary


def _flush(state: dict) -> None:
    """Write the buffered clips as a shard. Caller holds the lock."""
    if not state["clips"]:
        return
    out = SHARDS / f"shard_{state['shards']:04d}.npz"
    np.savez_compressed(out, X=np.stack(state["clips"]).astype(np.float32),
                        y=np.array(state["y"]), participant=np.array(state["part"]),
                        video=np.array(state["vid"]))
    state["shards"] += 1
    state["clips"], state["y"], state["part"], state["vid"] = [], [], [], []


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-unknown", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(per_unknown=a.per_unknown, workers=a.workers)
