"""Tests for the ASL Signs path.

Every case here corresponds to a bug that actually occurred while building this
pipeline, not to a hypothetical one. They are cheap and they each cost real
hours to find by hand.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.build_asl50 import cap_per_gloss, clip_split, signer_split
from src.stream_archive import iter_zip_entries
from src.vocab import UNKNOWN, VOCAB50, label50_of


# --- vocabulary -----------------------------------------------------------

def test_vocab50_has_fifty_distinct_glosses():
    assert len(VOCAB50) == 50
    assert len(set(VOCAB50.values())) == 50, "two release signs map to one gloss"


def test_label50_maps_release_spellings():
    # CDI spellings differ from ours; a silent miss here drops a whole word.
    assert label50_of("thankyou") == "thank-you"
    assert label50_of("minemy") == "my"
    assert label50_of("callonphone") == UNKNOWN  # deliberately not in the 50
    assert label50_of("zebra") == UNKNOWN


def test_out_of_vocabulary_becomes_unknown_not_dropped():
    # The reject class is trained on these; mapping them to None would delete
    # the negatives entirely.
    assert label50_of("alligator") == UNKNOWN


# --- splits ---------------------------------------------------------------

def test_signer_split_never_shares_a_person():
    part = np.array([str(p) for p in range(21) for _ in range(5)])
    split = signer_split(part, n_val=3, n_test=4, seed=0)
    by = {s: set(part[split == s]) for s in ("train", "val", "test")}
    assert not (by["train"] & by["test"])
    assert not (by["train"] & by["val"])
    assert not (by["val"] & by["test"])
    assert len(by["test"]) == 4 and len(by["val"]) == 3


def test_clip_split_covers_every_class():
    y = np.array(["a"] * 20 + ["b"] * 20)
    split = clip_split(y, seed=0)
    for g in ("a", "b"):
        assert (split[y == g] == "test").sum() >= 1
        assert (split[y == g] == "train").sum() >= 1


# --- the cap --------------------------------------------------------------

def test_cap_limits_named_signs():
    y = np.array(["water"] * 100 + ["food"] * 5)
    keep = cap_per_gloss(y, cap=40, seed=0)
    assert (y[keep] == "water").sum() == 40
    assert (y[keep] == "food").sum() == 5


def test_cap_exempts_the_reject_class():
    """The bug: capping `unknown` to one word's worth guts rejection.

    The reject class stands in for ~200 signs the model must refuse. Trimming it
    to 40 clips turns "stays quiet on signs it was not taught" back into
    "confidently names the nearest of the 50".
    """
    y = np.array([UNKNOWN] * 600 + ["water"] * 100)
    keep = cap_per_gloss(y, cap=40, seed=0)
    assert (y[keep] == UNKNOWN).sum() == 600
    assert (y[keep] == "water").sum() == 40


# --- streaming zip reader -------------------------------------------------

def _zip_of(payload: dict, method=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as z:
        for k, v in payload.items():
            z.writestr(k, v)
    return buf.getvalue()


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
@pytest.mark.parametrize("chunk", [1, 7, 4096])
def test_stream_reader_extracts_only_wanted_entries(method, chunk):
    """Must survive arbitrary chunk boundaries: the real input is a socket."""
    payload = {f"f{i}.parquet": bytes(range(256)) * (i + 1) for i in range(6)}
    blob = _zip_of(payload, method)
    want = {"f1.parquet", "f4.parquet"}
    got = dict(iter_zip_entries(
        (blob[i : i + chunk] for i in range(0, len(blob), chunk)),
        lambda n: n in want,
    ))
    assert set(got) == want
    for k in want:
        assert got[k] == payload[k]


def test_stream_reader_stops_at_central_directory():
    blob = _zip_of({"a.txt": b"x"})
    got = list(iter_zip_entries(iter([blob]), lambda n: True))
    assert len(got) == 1, "reader ran past the end of the file records"


def test_stream_reader_handles_zip64():
    """The real archive is 40 GB, so its headers are ZIP64.

    A parser that trusts the 32-bit size field reads the 0xFFFFFFFF placeholder
    as a 4 GB entry and skips past the whole file, finding nothing and exiting
    cleanly — a silent failure that costs a full download to discover.
    """
    buf = io.BytesIO()
    payload = {"a.bin": b"A" * 1000, "b.bin": b"B" * 1000}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for name, data in payload.items():
            info = zipfile.ZipInfo(name)
            with z.open(info, "w", force_zip64=True) as fh:
                fh.write(data)
    blob = buf.getvalue()
    assert b"\xff\xff\xff\xff" in blob[:200], "test did not actually produce zip64"

    got = dict(iter_zip_entries(
        (blob[i : i + 13] for i in range(0, len(blob), 13)),
        lambda n: n in payload,
    ))
    assert got == payload
