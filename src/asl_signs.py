"""Google ASL Signs (PopSign / GISLR) -> the 150-D clip tensor this repo trains on.

Why this dataset: WLASL gives our 52 everyday words a median of ~7 videos each,
which is why `models/daily_report.json` reads 0.397 recall. ASL Signs has 175k
validated clips over 250 CDI words recorded on phone selfie cameras — hundreds
of examples per word, in our actual deployment domain, already released as
MediaPipe Holistic landmarks. So there is no video decode and no MediaPipe pass
here: the landmarks are the download.

Two things make this a *rewrite* of the coordinates rather than a copy:

  * The release stores 543 landmarks per frame (face 468 + hands 21+21 + pose
    33). `encode_frame` wants two hands and five pose points, and a hand that
    was not detected must arrive as None — the release marks those NaN.
  * Splits here are **participant-disjoint**, not merely video-disjoint. The
    release names its 47 signers, and a signer's own clips are far more alike
    than two signers' are; splitting on participant is the stronger form of the
    invariant in CLAUDE.md, so we use it.

Disk is the reason this streams. The full competition archive does not fit on
this machine, so each parquet is fetched, encoded to a (32, 150) clip, and
deleted before the next one is fetched.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from features import CLIP_LEN, FRAME_DIM, encode_frame, resample_clip
from vocab import UNKNOWN, label50_of

COMPETITION = "asl-signs"
# A third-party re-upload of 80 of the release's 250 signs, byte-identical to the
# competition's own parquet. It matters because the competition's per-file
# endpoint is rate-limited (~500 files per ~6 h) and the dataset endpoint serving
# these same bytes is not, so every file available here is a file the quota does
# not have to pay for.
MIRROR = "najaf456ali/asl-100-google-slr"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "asl_signs"
TRAIN_CSV = RAW / "train.csv"
LABEL_MAP = RAW / "sign_to_prediction_index_map.json"

# ASL Signs is a MediaPipe Holistic dump: 543 landmarks per frame, and the
# `pose` block is the standard 33-point model, so our POSE_KEEP indices carry
# over unchanged (nose, L/R shoulder, L/R elbow).
POSE_KEEP = [0, 11, 12, 13, 14]


def _sign_to_gloss(sign: str) -> str:
    """Release label -> our gloss, or UNKNOWN. See vocab.VOCAB50."""
    return label50_of(sign)


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------


class QuotaExceeded(RuntimeError):
    """Kaggle refused the request because we are over the per-file rate limit.

    Worth its own type because it is the one failure that must pause the whole
    run rather than skip a clip: retrying it immediately just deepens the
    throttle, and counting it as a failed sequence would silently drop hundreds
    of clips from the dataset.
    """


_LOCAL = threading.local()
_RATE_LOCK = threading.Lock()
_LAST_CALL = [0.0]
MIN_INTERVAL = 0.6  # seconds between requests, across all workers


def _throttle() -> None:
    """A global floor on the request interval.

    The first run of this extractor used 12 unpaced workers, got ~534 files and
    was then hard-limited for the rest of the run. The limit is on the account,
    not the connection, so pacing has to be shared across threads rather than
    left to each one.
    """
    with _RATE_LOCK:
        wait = MIN_INTERVAL - (time.time() - _LAST_CALL[0])
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL[0] = time.time()


def _api():
    """Authenticated Kaggle client."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def _thread_api():
    """One Kaggle client per worker thread.

    The client holds a requests.Session and mutable auth state, so sharing one
    instance across a pool corrupts responses under load.
    """
    api = getattr(_LOCAL, "api", None)
    if api is None:
        api = _LOCAL.api = _api()
    return api


def _fetch_mirror(api, name: str, dest_dir: Path) -> Path:
    """Download one file from the mirror dataset. Not rate-limited."""
    _throttle()
    dest_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_file(MIRROR, name, path=str(dest_dir), force=True, quiet=True)
    out = dest_dir / Path(name).name
    zipped = out.with_suffix(out.suffix + ".zip")
    if zipped.exists():
        with zipfile.ZipFile(zipped) as z:
            z.extractall(dest_dir)
        zipped.unlink()
    return out


def _fetch_file(api, name: str, dest_dir: Path) -> Path:
    """Download one competition file, unwrapping the zip the API sometimes returns.

    A 429 is the documented rate-limit response; a 404 on a path that train.csv
    lists is the *same* condition reported wrongly by the API, which cost this
    pipeline a full run before the 429 finally surfaced. Both are treated as the
    quota, not as a missing file.
    """
    _throttle()
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.competition_download_file(
            COMPETITION, name, path=str(dest_dir), force=True, quiet=True
        )
    except Exception as exc:
        text = str(exc)
        if "429" in text or "Too Many Requests" in text or "404" in text:
            raise QuotaExceeded(text) from exc
        raise
    out = dest_dir / Path(name).name
    zipped = out.with_suffix(out.suffix + ".zip")
    if zipped.exists():
        with zipfile.ZipFile(zipped) as z:
            z.extractall(dest_dir)
        zipped.unlink()
    return out


def fetch_index() -> tuple[Path, Path]:
    """Download train.csv and the label map (a few MB, no landmark data)."""
    api = _api()
    if not TRAIN_CSV.exists():
        _fetch_file(api, "train.csv", RAW)
    if not LABEL_MAP.exists():
        _fetch_file(api, "sign_to_prediction_index_map.json", RAW)
    return TRAIN_CSV, LABEL_MAP


# --------------------------------------------------------------------------
# parquet -> clip
# --------------------------------------------------------------------------


def parquet_to_clip(path: Path, clip_len: int = CLIP_LEN) -> np.ndarray:
    """One sequence parquet -> (clip_len, FRAME_DIM).

    The file is long-format: one row per (frame, landmark). Every frame holds
    the same 543 landmarks in the same order, so the block layout is read once
    off the first frame and reused, which keeps this a reshape rather than a
    groupby over ~50k rows per clip.
    """
    import pandas as pd

    df = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = df["frame"].to_numpy()
    uniq = np.unique(frames)
    per = len(df) // max(len(uniq), 1)

    xyz = df[["x", "y", "z"]].to_numpy(np.float32)
    if len(df) == len(uniq) * per:
        xyz = xyz.reshape(len(uniq), per, 3)
        kinds = df["type"].to_numpy()[:per]
        idx = df["landmark_index"].to_numpy()[:per]
    else:  # ragged file: fall back to an explicit per-frame gather
        rows, kinds, idx = [], None, None
        for f in uniq:
            m = frames == f
            rows.append(xyz[m])
            if kinds is None:
                kinds = df["type"].to_numpy()[m]
                idx = df["landmark_index"].to_numpy()[m]
        xyz = np.stack(rows)

    right = xyz[:, (kinds == "right_hand")]
    left = xyz[:, (kinds == "left_hand")]
    pose_all = xyz[:, (kinds == "pose")]
    pose_idx = idx[kinds == "pose"]
    keep = [int(np.where(pose_idx == k)[0][0]) for k in POSE_KEEP]
    pose = pose_all[:, keep]

    seq = np.empty((len(xyz), FRAME_DIM), np.float32)
    for t in range(len(xyz)):
        # A hand the tracker never found is all-NaN in this release; encode_frame
        # expects None there, and its "hand present" flag is what tells the model
        # the difference between a one-handed sign and a missed detection.
        r = right[t] if right.shape[1] and not np.isnan(right[t]).all() else None
        l = left[t] if left.shape[1] and not np.isnan(left[t]).all() else None
        p = pose[t] if pose.shape[1] and not np.isnan(pose[t]).all() else None
        seq[t] = encode_frame(
            np.nan_to_num(r) if r is not None else None,
            np.nan_to_num(l) if l is not None else None,
            np.nan_to_num(p) if p is not None else None,
        )
    return resample_clip(seq, clip_len)


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------


def select_rows(per_sign: int = 80, per_unknown: int = 3, seed: int = 0,
                in_mirror: set[str] | None = None):
    """Choose which sequences to download.

    Capped per sign because the download is rate-limited, not because the data
    runs out — every one of the 50 has 346-414 clips available. Sampling is
    round-robin over participants so the cap keeps all 21 signers rather than
    becoming one signer's version of each word.
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    mir = in_mirror or set()
    df = pd.read_csv(TRAIN_CSV)
    df["gloss"] = [_sign_to_gloss(s) for s in df["sign"]]

    picks = []
    for gloss, grp in df.groupby("gloss"):
        if gloss == UNKNOWN:
            # Negatives are drawn thin-and-wide across all 200 out-of-vocabulary
            # signs rather than thickly from a few: the reject class has to
            # generalise to signs it has never seen, which is the live failure
            # mode it exists to prevent.
            # Negatives are taken only from the mirror: the reject class needs
            # breadth of signs, not depth, and paying rate limit for it would
            # starve the 50 signs the model actually has to name.
            free = grp[grp.path.isin(mir)] if mir else grp
            for _, sub in free.groupby("sign"):
                take = min(per_unknown, len(sub))
                picks.append(sub.iloc[rng.permutation(len(sub))[:take]])
            continue
        grp = grp.iloc[rng.permutation(len(grp))]
        # Round-robin over participants keeps all 21 signers under the cap;
        # sorting mirror-backed rows first spends the rate limit only on signs
        # the mirror does not carry, without changing which signers are kept.
        grp = grp.assign(
            _rank=grp.groupby("participant_id").cumcount(),
            _free=[0 if p in mir else 1 for p in grp.path],
        ).sort_values(["_free", "_rank"])
        picks.append(grp.head(per_sign).drop(columns=["_rank", "_free"]))
    return pd.concat(picks, ignore_index=True).sample(frac=1.0, random_state=seed)


# --------------------------------------------------------------------------
# resumable streaming extraction
# --------------------------------------------------------------------------

SHARDS = RAW / "shards"
MIRROR_INDEX = ROOT / "data" / "asl_signs_mirror" / "files.json"


def mirror_files() -> set[str]:
    """Paths the mirror actually holds, from src/mirror_index.py."""
    try:
        return set(json.loads(MIRROR_INDEX.read_text()))
    except Exception:
        return set()


def _done_ids() -> set[str]:
    """Sequence ids already encoded into a shard, so a resume skips them."""
    done: set[str] = set()
    for f in sorted(SHARDS.glob("shard_*.npz")):
        try:
            done.update(np.load(f, allow_pickle=False)["video"].tolist())
        except Exception:
            continue  # a shard truncated by a kill is simply re-fetched
    return done


def _write_shard(clips, glosses, participants, seq_ids) -> Path | None:
    if not clips:
        return None
    SHARDS.mkdir(parents=True, exist_ok=True)
    out = SHARDS / f"shard_{len(list(SHARDS.glob('shard_*.npz'))):04d}.npz"
    np.savez_compressed(
        out,
        X=np.stack(clips).astype(np.float32),
        y=np.array(glosses),
        participant=np.array(participants),
        video=np.array(seq_ids),
    )
    return out


def merge_shards(out_path: Path) -> dict:
    """Concatenate the shards into the single npz the trainer reads."""
    files = sorted(SHARDS.glob("shard_*.npz"))
    if not files:
        raise SystemExit("no shards to merge")
    X, y, part, vid = [], [], [], []
    for f in files:
        d = np.load(f, allow_pickle=False)
        X.append(d["X"]); y.append(d["y"]); part.append(d["participant"]); vid.append(d["video"])
    X = np.concatenate(X); y = np.concatenate(y)
    part = np.concatenate(part); vid = np.concatenate(vid)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, y=y, participant=part, video=vid)
    per = {g: int((y == g).sum()) for g in sorted(set(y.tolist()))}
    return {
        "out": str(out_path),
        "n_clips": int(len(X)),
        "n_glosses": int(len(per)),
        "n_participants": int(len(set(part.tolist()))),
        "clip_len": CLIP_LEN,
        "frame_dim": FRAME_DIM,
        "min_per_gloss": int(min(per.values())),
        "median_per_gloss": int(np.median(list(per.values()))),
        "n_unknown": per.get(UNKNOWN, 0),
    }


def _shard_counts() -> dict:
    """How many clips per gloss are already encoded."""
    from collections import Counter
    c: Counter = Counter()
    for f in sorted(SHARDS.glob("shard_*.npz")):
        try:
            c.update(np.load(f, allow_pickle=False)["y"].tolist())
        except Exception:
            continue
    return dict(c)


def _remaining(rows, done: set, per_sign: int) -> list:
    """Rows still worth fetching, counting what is already on disk.

    Downloads happen in shuffled order so the network cost is spread evenly over
    the signs rather than finishing one word before starting the next. That means
    a target reached mid-run leaves clips selected but unfetched, and re-running
    with a SMALLER target must not re-download them. So the budget is per gloss
    and counts the shards, not the selection.
    """
    have = _shard_counts()
    budget = {g: max(0, per_sign - n) for g, n in have.items()}
    out = []
    for r in rows.itertuples(index=False):
        if str(r.sequence_id) in done:
            continue
        g = r.gloss
        if g == UNKNOWN:
            out.append(r)  # negatives are free (mirror-only) and uncapped
            continue
        left = budget.get(g, per_sign)
        if left <= 0:
            continue
        budget[g] = left - 1
        out.append(r)
    return out


def extract(out_path: Path, per_sign: int = 80, per_unknown: int = 3,
            workers: int = 3, seed: int = 0, shard_every: int = 150,
            cooldown_s: int = 900, max_cooldown_s: int = 5400) -> dict:
    """Download, encode and discard each sequence, checkpointing as it goes.

    Written to survive the rate limit rather than to avoid it. Progress is
    flushed to a shard every `shard_every` clips, so a limit hit — or a closed
    terminal — costs at most that many downloads. When the quota trips, the run
    sleeps and probes with a single request instead of retrying the batch, and
    the cooldown doubles until the account is served again; the observed
    recovery time is printed, since Kaggle does not document the window.
    """
    in_mirror = mirror_files()
    rows = select_rows(per_sign=per_sign, per_unknown=per_unknown, seed=seed,
                       in_mirror=in_mirror)
    done = _done_ids()
    records = _remaining(rows, done, per_sign)
    # Mirror-backed files first, always. They cost no quota, and interleaving
    # them with rate-limited ones means a competition-side pause stops the free
    # downloads too — which is how a run ends up fetching two files in twenty
    # minutes while several hundred were sitting there for free.
    records.sort(key=lambda r: r.path not in in_mirror)
    n_free = sum(1 for r in records if r.path in in_mirror)
    print(f"{len(rows)} selected, {len(done)} already on disk, {len(records)} to fetch "
          f"({n_free} free from mirror, {len(records) - n_free} rate-limited)", flush=True)

    tmp = RAW / "_stream"
    tmp.mkdir(parents=True, exist_ok=True)
    clips, glosses, participants, seq_ids = [], [], [], []
    failures: list[str] = []
    quota_hits = 0
    cooldown = cooldown_s
    i = 0

    def get(rec):
        try:
            api = _thread_api()
            dest = tmp / str(rec.participant_id)
            if rec.path in in_mirror:
                return rec, _fetch_mirror(api, rec.path, dest), None
            return rec, _fetch_file(api, rec.path, dest), None
        except QuotaExceeded as q:
            return rec, None, q
        except Exception:
            return rec, None, False

    while i < len(records):
        batch = records[i : i + max(workers * 8, 24)]
        hit_quota = False
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rec, local, err in pool.map(get, batch):
                if isinstance(err, QuotaExceeded):
                    hit_quota = True
                    continue
                if local is None or not local.exists():
                    failures.append(str(getattr(rec, "sequence_id", "?")))
                    continue
                try:
                    clips.append(parquet_to_clip(local))
                    glosses.append(rec.gloss)
                    participants.append(str(rec.participant_id))
                    seq_ids.append(str(rec.sequence_id))
                except Exception:
                    failures.append(str(rec.sequence_id))
                finally:
                    local.unlink(missing_ok=True)

        if len(clips) >= shard_every:
            f = _write_shard(clips, glosses, participants, seq_ids)
            print(f"  shard {f.name}: {len(clips)} clips", flush=True)
            clips, glosses, participants, seq_ids = [], [], [], []

        if hit_quota:
            quota_hits += 1
            _write_shard(clips, glosses, participants, seq_ids)
            clips, glosses, participants, seq_ids = [], [], [], []
            # Re-derive what is left rather than advancing i: the batch that hit
            # the limit was only partly downloaded.
            # Re-derive through the SAME per-sign budget used at startup. Using
            # the raw "not yet downloaded" list here silently discards the cap,
            # so a run told to fetch 40 per sign goes back to fetching every
            # selected clip the moment it is first rate limited.
            done = _done_ids()
            records = _remaining(rows, done, per_sign)
            records.sort(key=lambda r: r.path not in in_mirror)
            i = 0
            print(f"  rate limited ({quota_hits}x) — {len(records)} left, "
                  f"sleeping {cooldown // 60} min", flush=True)
            slept = 0
            while True:
                time.sleep(min(300, cooldown - slept) if cooldown - slept > 0 else 60)
                slept += 300
                try:
                    p = _fetch_file(_api(), records[0].path, tmp)
                    p.unlink(missing_ok=True)
                    print(f"  quota recovered after ~{slept // 60} min", flush=True)
                    break
                except QuotaExceeded:
                    if slept >= cooldown:
                        cooldown = min(cooldown * 2, max_cooldown_s)
                        print(f"  still limited, cooldown -> {cooldown // 60} min", flush=True)
                        slept = 0
                except Exception:
                    break
            continue

        i += len(batch)
        print(f"  {i}/{len(records)} fetched  ({len(failures)} failed, "
              f"{quota_hits} quota pauses)", flush=True)

    _write_shard(clips, glosses, participants, seq_ids)
    shutil.rmtree(tmp, ignore_errors=True)
    summary = merge_shards(out_path)
    summary["n_failed"] = len(failures)
    summary["quota_pauses"] = quota_hits
    print(json.dumps(summary, indent=2), flush=True)
    (ROOT / "models" / "asl_signs_extract.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "data" / "asl50_clips.npz"))
    ap.add_argument("--per-sign", type=int, default=80)
    ap.add_argument("--per-unknown", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--merge-only", action="store_true",
                    help="merge whatever shards exist and stop")
    a = ap.parse_args()

    fetch_index()
    if a.merge_only:
        print(json.dumps(merge_shards(Path(a.out)), indent=2))
        raise SystemExit(0)
    extract(Path(a.out), per_sign=a.per_sign, per_unknown=a.per_unknown, workers=a.workers)
