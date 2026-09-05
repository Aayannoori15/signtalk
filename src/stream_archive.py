"""Read the ASL Signs archive as a stream, keeping only the clips we want.

The per-file endpoint is rate limited to a few hundred files per window, which
makes fetching thousands of clips a multi-day job. The whole-archive download is
a SINGLE api call that returns a presigned URL, and that URL is ordinary HTTPS
with no limit attached — so one request buys the entire dataset.

The obstacle is size, not permission: the archive is far larger than the free
space on this machine. So it is never stored. A zip is laid out as a sequence of
[local header][data] records, which means it can be parsed front-to-back off a
socket: each parquet is decompressed in memory, encoded to its (32, 150) clip,
and dropped before the next one arrives. Peak memory is one file; peak disk is
the output.

`zipfile` cannot do this — it seeks to the central directory at the end, which
requires the whole archive on disk first. Hence the hand-rolled reader below.
"""

from __future__ import annotations

import io
import struct
import zlib
from typing import Callable, Iterator

LOCAL_HEADER = b"PK\x03\x04"
CENTRAL_HEADER = b"PK\x01\x02"


class _Reader:
    """Byte-oriented view over a chunk iterator, so the parser can ask for exactly n bytes."""

    def __init__(self, chunks: Iterator[bytes]):
        self._chunks = chunks
        self._buf = bytearray()
        self.consumed = 0

    def read(self, n: int) -> bytes:
        while len(self._buf) < n:
            try:
                self._buf += next(self._chunks)
            except StopIteration:
                break
        out = bytes(self._buf[:n])
        del self._buf[: len(out)]
        self.consumed += len(out)
        return out

    def skip(self, n: int) -> None:
        # Discard without materialising: a skipped 2 MB parquet must not be held.
        while n > 0:
            got = self.read(min(n, 1 << 20))
            if not got:
                return
            n -= len(got)


def _zip64_sizes(extra: bytes, comp: int, uncomp: int) -> tuple[int, int]:
    """Pull the true sizes out of the ZIP64 extended information field.

    The field lists only the values that overflowed, in a fixed order —
    uncompressed size, then compressed size — so which ones are present depends
    on which were 0xFFFFFFFF in the header.
    """
    off = 0
    while off + 4 <= len(extra):
        hid, size = struct.unpack("<HH", extra[off : off + 4])
        body = extra[off + 4 : off + 4 + size]
        off += 4 + size
        if hid != 0x0001:
            continue
        pos = 0
        if uncomp == 0xFFFFFFFF and pos + 8 <= len(body):
            uncomp = struct.unpack("<Q", body[pos : pos + 8])[0]
            pos += 8
        if comp == 0xFFFFFFFF and pos + 8 <= len(body):
            comp = struct.unpack("<Q", body[pos : pos + 8])[0]
        break
    if comp == 0xFFFFFFFF:
        raise RuntimeError("zip64 extra field missing the compressed size")
    return comp, uncomp


def iter_zip_entries(chunks: Iterator[bytes], want: Callable[[str], bool]):
    """Yield (name, bytes) for entries `want` accepts; skip the rest.

    Only entries whose local header carries its own compressed size are read.
    An entry written with a streaming data descriptor (flag bit 3) has size 0 in
    the header and can only be delimited by scanning for the descriptor — the
    archive is not written that way, and guessing there would silently corrupt
    the output, so such an entry is reported rather than assumed.
    """
    r = _Reader(chunks)
    while True:
        sig = r.read(4)
        if len(sig) < 4 or sig == CENTRAL_HEADER:
            return  # central directory reached: every file has been seen
        if sig != LOCAL_HEADER:
            return
        head = r.read(26)
        if len(head) < 26:
            return
        (_ver, flags, method, _t, _d, _crc,
         comp_size, uncomp_size, name_len, extra_len) = struct.unpack("<HHHHHIIIHH", head)
        name = r.read(name_len).decode("utf-8", "replace")
        extra = r.read(extra_len)

        # ZIP64. Archives over 4 GB store 0xFFFFFFFF as the size in the local
        # header and carry the real 64-bit value in the extra field, so a parser
        # that trusts the header reads "this entry is 4 GB", skips 4 GB, and
        # silently runs off the end of the file — which is exactly what happened
        # here: 40 GB streamed, zero entries found, exit code 0.
        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF:
            comp_size, uncomp_size = _zip64_sizes(extra, comp_size, uncomp_size)

        if flags & 0x08 and comp_size == 0:
            raise RuntimeError(f"{name}: streaming data descriptor, size unknown")

        if not want(name):
            r.skip(comp_size)
            continue

        raw = r.read(comp_size)
        if method == 0:
            data = raw
        elif method == 8:
            data = zlib.decompress(raw, -zlib.MAX_WBITS)
        else:
            r.skip(0)
            continue  # unsupported method: skip rather than emit garbage
        yield name, data


def archive_url(competition: str = "asl-signs") -> str:
    """One API call. Everything after this is plain HTTPS with no rate limit."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.competitions.types.competition_api_service import (
        ApiDownloadDataFilesRequest,
    )

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as kaggle:
        req = ApiDownloadDataFilesRequest()
        req.competition_name = competition
        return kaggle.competitions.competition_api_client.download_data_files(req).url


def stream_entries(url: str, want: Callable[[str], bool], chunk: int = 1 << 20):
    import requests

    with requests.get(url, stream=True, timeout=(30, 300)) as resp:
        resp.raise_for_status()
        yield from iter_zip_entries(resp.iter_content(chunk_size=chunk), want)


if __name__ == "__main__":
    # Self-test on a zip built here, so the parser is proven before it is pointed
    # at a 47 GB stream that takes hours to fail.
    import zipfile

    buf = io.BytesIO()
    payload = {f"train_landmark_files/1/{i}.parquet": bytes(range(256)) * (i + 1)
               for i in range(5)}
    payload["train.csv"] = b"a,b,c\n1,2,3\n"
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in payload.items():
            z.writestr(k, v)
    blob = buf.getvalue()

    def chunks():
        for i in range(0, len(blob), 7):  # deliberately awkward chunk boundaries
            yield blob[i : i + 7]

    wanted = {"train_landmark_files/1/2.parquet", "train.csv"}
    got = dict(iter_zip_entries(chunks(), lambda n: n in wanted))
    assert set(got) == wanted, got.keys()
    for k in wanted:
        assert got[k] == payload[k], k
    print(f"self-test passed: {len(got)}/{len(payload)} entries extracted, "
          f"others skipped without buffering")
