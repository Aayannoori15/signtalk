"""Guards for the invariants in CLAUDE.md.

These are cheap and catch exactly the failures that are invisible in accuracy
numbers: a feature layout that drifts out of sync, an in-place mutation, or a
split that lets a test video's frames into training.

    /opt/anaconda3/bin/python -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import (  # noqa: E402
    FRAME_DIM,
    IDX_LEFT_FLAG,
    IDX_POSE_FLAG,
    IDX_RIGHT_FLAG,
    POOL_DIM,
    SL_LEFT_SHAPE,
    SL_LEFT_WRIST,
    SL_RIGHT_SHAPE,
    SL_RIGHT_WRIST,
    encode_frame,
    landmarks_to_vector,
    mirror_clip,
    pool_clip_features,
    resample_clip,
    with_velocity,
)

POSE = np.array(
    [[0.5, 0.2, 0.0], [0.4, 0.4, 0.0], [0.6, 0.4, 0.0], [0.35, 0.6, 0.0], [0.65, 0.6, 0.0]],
    np.float32,
)


@pytest.fixture
def hand() -> np.ndarray:
    return np.random.default_rng(0).random((21, 3)).astype(np.float32)


def test_landmarks_to_vector_does_not_mutate_input(hand):
    """Invariant 5: the in-place wrist subtraction must not reach the caller."""
    before = hand.copy()
    landmarks_to_vector(hand)
    assert np.array_equal(hand, before)


def test_frame_layout_matches_constants(hand):
    f = encode_frame(hand, None, POSE)
    assert f.shape == (FRAME_DIM,)
    assert f[IDX_RIGHT_FLAG] == 1.0 and f[IDX_LEFT_FLAG] == 0.0
    assert f[IDX_POSE_FLAG] == 1.0
    # the position block must carry signal, not the zeros left by a mutated wrist
    assert np.abs(f[SL_RIGHT_WRIST]).sum() > 0
    assert np.allclose(f[SL_LEFT_SHAPE], 0) and np.allclose(f[SL_LEFT_WRIST], 0)


def test_encode_frame_separates_shape_from_position(hand):
    """Same handshape at two body locations must differ only in the position block."""
    moved = hand + np.array([0.15, -0.1, 0.0], np.float32)
    a, b = encode_frame(hand, None, POSE), encode_frame(moved, None, POSE)
    assert np.allclose(a[SL_RIGHT_SHAPE], b[SL_RIGHT_SHAPE], atol=1e-5)
    assert not np.allclose(a[SL_RIGHT_WRIST], b[SL_RIGHT_WRIST], atol=1e-3)


def test_mirror_is_an_involution(hand):
    other = np.random.default_rng(1).random((21, 3)).astype(np.float32)
    clip = np.stack([encode_frame(hand, other, POSE) for _ in range(5)])
    assert np.allclose(mirror_clip(mirror_clip(clip)), clip, atol=1e-5)


def test_mirror_swaps_hand_presence(hand):
    clip = np.stack([encode_frame(hand, None, POSE) for _ in range(3)])
    m = mirror_clip(clip)
    assert m[0, IDX_RIGHT_FLAG] == 0.0 and m[0, IDX_LEFT_FLAG] == 1.0


def test_clip_helpers_shapes(hand):
    seq = np.stack([encode_frame(hand, None, POSE) for _ in range(70)])
    clip = resample_clip(seq, 32)
    assert clip.shape == (32, FRAME_DIM)
    assert with_velocity(clip).shape == (32, FRAME_DIM * 2)
    assert pool_clip_features(clip).shape == (POOL_DIM,)


def test_velocity_is_a_time_derivative_not_a_batch_derivative():
    """Invariant 2: training and inference must see the same movement channel.

    Both callers hand `with_velocity` a batch of clips. Differencing axis 0 there
    subtracts unrelated clips from each other, and leaves the velocity half of a
    single-clip batch — which is exactly what inference builds — identically
    zero. The model then trains on noise and serves on zeros.
    """
    rng = np.random.default_rng(0)
    batch = rng.random((4, 32, FRAME_DIM)).astype(np.float32)

    stacked = with_velocity(batch)
    per_clip = np.stack([with_velocity(c) for c in batch])
    assert np.allclose(stacked, per_clip)

    # a single clip carries real movement, not zeros
    vel = with_velocity(batch[:1])[..., FRAME_DIM:]
    assert np.abs(vel[0, 1:]).max() > 0.0


def test_resample_covers_the_whole_clip():
    """Invariant 4: sampling must not be biased toward the start of the video."""
    seq = np.arange(70, dtype=np.float32)[:, None].repeat(FRAME_DIM, 1)
    out = resample_clip(seq, 32)
    assert out[0, 0] == pytest.approx(0.0)
    assert out[-1, 0] == pytest.approx(69.0)


def test_split_is_video_disjoint():
    """Invariant 1: no video id may appear in two splits."""
    from src.wlasl_index import DEFAULT_HUB, load_clips, split_by_video, subset

    if not (DEFAULT_HUB / "samples.json").is_file():
        pytest.skip("WLASL cache not present")
    clips, _ = subset(load_clips(), 100)
    assign = split_by_video(clips)
    by_split: dict[str, set[str]] = {}
    for c in clips:
        by_split.setdefault(assign[c.video_id], set()).add(c.video_id)
    ids = list(by_split.values())
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert not ids[i] & ids[j]
    # and every gloss must still be trainable and testable
    train = {c.gloss for c in clips if assign[c.video_id] == "train"}
    test = {c.gloss for c in clips if assign[c.video_id] == "test"}
    assert train == test == {c.gloss for c in clips}


def _stream(hand, still_before=10, moving=30, still_after=15):
    frames = [encode_frame(hand, None, POSE) for _ in range(still_before)]
    moved = hand
    for i in range(moving):
        moved = hand + np.array([0.02 * i, 0.0, 0.0], np.float32)
        frames.append(encode_frame(moved, None, POSE))
    frames += [encode_frame(moved, None, POSE) for _ in range(still_after)]
    return frames


def test_segmenter_flush_closes_an_open_segment(hand):
    """Stop must classify a sign in progress, not drop it.

    Without flush, a stream that ends mid-sign produced nothing at all: on real
    WLASL playback only 1 of 12 videos ever yielded a prediction.
    """
    from src.segmenter import SignSegmenter

    seg = SignSegmenter()
    for f in _stream(hand, still_after=0):  # ends while still moving
        seg.push(f)
    assert seg.active
    out = seg.flush()
    assert out is not None and len(out) >= seg.min_frames
    assert seg.flush() is None  # nothing left to close


def test_segmenter_flush_falls_back_to_the_tail(hand):
    """A signer who never clears the start threshold still gets a guess."""
    from src.segmenter import SignSegmenter

    seg = SignSegmenter()
    for _ in range(40):  # perfectly still: no segment can open
        seg.push(encode_frame(hand, None, POSE))
    assert not seg.active
    out = seg.flush()
    assert out is not None and len(out) >= seg.min_frames


def test_segmenter_finds_a_moving_span(hand):
    from src.segmenter import SignSegmenter

    seg = SignSegmenter()
    captured = [s for s in (seg.push(f) for f in _stream(hand)) if s is not None]
    assert len(captured) == 1
    assert seg.min_frames <= len(captured[0]) <= 35


def test_normalisation_floor_survives_perturbation():
    """Constant-by-construction dims must not amplify a perturbation.

    Several dims (a wrist-centred block's own wrist) are exactly zero, so an
    unfloored standard deviation is ~0 there. Dividing augmentation noise by it
    produced inputs of magnitude 1e4 and silently destroyed training — the model
    stayed at chance while the identical pipeline without augmentation reached
    54% validation accuracy.
    """
    from src.augment import augment
    from src.features import CONSTANT_DIMS, feature_stats

    rng = np.random.default_rng(0)
    hand = rng.random((21, 3)).astype(np.float32)
    clips = np.stack(
        [np.stack([encode_frame(hand, None, POSE) for _ in range(32)]) for _ in range(8)]
    )
    mu, sd = feature_stats(clips)
    assert sd.min() >= 1e-2, "standard deviation must be floored"

    aug = augment(clips[0], rng)
    assert np.allclose(aug[:, CONSTANT_DIMS], clips[0][:, CONSTANT_DIMS]), (
        "augmentation must not touch dims that are zero by construction"
    )
    assert np.abs((aug - mu) / sd).max() < 50.0


def test_conf_threshold_follows_the_checkpoint(tmp_path, monkeypatch):
    """The confidence gate must be read from the model's own calibration.

    Correct predictions sit at median confidence 0.55 for the WLASL model and
    0.905 for the ASL-50 one. A threshold tuned for one and applied to the
    other is wrong in both directions and shows up in no offline metric, so
    the sidecar written next to the checkpoint is the source of truth.
    """
    import backend.app as app

    side = tmp_path / "conf_calibration.json"
    monkeypatch.setattr(app, "WORD_MODEL", tmp_path / "sign_gru.pt")
    monkeypatch.delenv("WORD_CONF_MIN", raising=False)

    # no sidecar -> the documented fallback, not a crash
    assert app._calibrated_conf_min(default=0.15) == 0.15

    side.write_text('{"recommended_WORD_CONF_MIN": 0.372}')
    assert app._calibrated_conf_min(default=0.15) == 0.372

    # an env override still wins, for a machine that needs to differ
    monkeypatch.setenv("WORD_CONF_MIN", "0.5")
    assert app._calibrated_conf_min(default=0.15) == 0.5

    # a corrupt sidecar must not stop the server booting
    monkeypatch.delenv("WORD_CONF_MIN")
    side.write_text("{ not json")
    assert app._calibrated_conf_min(default=0.15) == 0.15


def test_reject_class_never_reaches_the_sentence(monkeypatch):
    """`unknown` is a reject decision, not a word to speak.

    The ASL-50 model carries the reject class as a real 51st class — the
    largest one — so it wins the argmax often. Naming it the way any other
    label is named appended the literal string "unknown" to the buffer, and
    /compose then handed it to Ollama and Piper said it out loud. Offline
    metrics cannot see this: `eval_daily.py` scores `unknown` as a correct
    rejection at exactly the moment the demo speaks it.

    Both the classifier and the compose path are checked, because the buffer
    can also arrive from an older client or a replay script.
    """
    import backend.app as app
    from src.vocab import UNKNOWN

    class _Stub:
        def __init__(self, top):
            self._top = top

        def predict(self, segment, top_k=3):
            return self._top

    seg = np.zeros((8, 4), dtype=np.float32)

    monkeypatch.setattr(app, "word_model", lambda: _Stub([(UNKNOWN, 0.91), ("water", 0.05)]))
    out = app._classify(seg)
    assert out["rejected"] is True
    assert out["label"] is None, "a rejected sign must carry no label to commit"
    # the runner-up must NOT be promoted: declining is the point of the class
    assert out["alternatives"][1]["label"] == "water"

    monkeypatch.setattr(app, "word_model", lambda: _Stub([("water", 0.88), (UNKNOWN, 0.07)]))
    out = app._classify(seg)
    assert out["rejected"] is False
    assert out["label"] == "water"

    # last line of defence, immediately before Ollama and the TTS
    class _Body:
        glosses = ["water", UNKNOWN, "please"]
        text = None

    assert app._glosses_of(_Body()) == ["water", "please"]

    class _TextBody:
        glosses = None
        text = f"water {UNKNOWN} please"

    assert app._glosses_of(_TextBody()) == ["water", "please"]


def test_soft_reset_keeps_motion_calibration():
    """`reset(keep_calibration=True)` must not wipe the adaptive thresholds.

    The study harness resets between trials of one continuous session. Clearing
    `_scale` there leaves the start/stop thresholds with no reference, so the
    only remaining gate is the absolute floor and a few frames of the hands
    travelling into position get emitted as a sign. That produced a live trial
    of 9 frames classified as `unknown` before the participant had begun.
    """
    from src.segmenter import SignSegmenter

    seg = SignSegmenter()
    rng = np.random.default_rng(0)
    for _ in range(150):
        seg.push(rng.normal(0, 0.4, FRAME_DIM).astype(np.float32))
    calibrated = seg._reference
    assert calibrated > 0, "no calibration to preserve — test is vacuous"

    seg.reset(keep_calibration=True)
    assert seg._reference == pytest.approx(calibrated), "soft reset lost calibration"
    assert not seg.active and not seg._buf, "soft reset must still drop the open sign"

    seg.reset()
    assert seg._reference == 0.0, "a full reset must still clear calibration"
