"""Guards for the how-to-sign reference animations.

The guides are decoded from the training clips with the inverse of
`encode_frame`, so they are exposed to the same drift invariant 2 describes:
change the frame layout and the guide silently draws a body out of what is now
hand data. That failure is not visible in any accuracy metric, only in a
picture nobody is looking at while a model trains.

The second risk is staleness. The vocabulary is a property of the promoted
checkpoint, so a promotion that adds or renames a sign leaves the UI offering
a word the model no longer knows -- or silently omitting one it does.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.build_sign_guides import (  # noqa: E402
    HAND_SCALE,
    UNKNOWN,
    decode_frame,
    pick_example,
    presence,
)
from src.features import NUM_LANDMARKS, POSE_PTS, encode_frame  # noqa: E402

GUIDES = ROOT / "frontend" / "sign_guides.json"
MODEL = ROOT / "models" / "sign_gru.pt"


def test_decode_frame_inverts_encode_frame():
    """A frame encoded then decoded returns the landmarks that went in.

    Exact for pose and for the wrist, which are stored in body-frame units;
    the handshape only up to the scale encode_frame normalises away, so the
    hand is checked after removing that scale.
    """
    rng = np.random.default_rng(0)
    right = rng.uniform(0.2, 0.8, (NUM_LANDMARKS, 3)).astype(np.float32)
    pose = np.array(
        [[0.5, 0.2, 0.0], [0.7, 0.4, 0.0], [0.3, 0.4, 0.0],
         [0.8, 0.6, 0.0], [0.2, 0.6, 0.0]], np.float32
    )
    out = decode_frame(encode_frame(right, None, pose))

    origin = (pose[1] + pose[2]) / 2.0
    scale = float(np.linalg.norm(pose[1][:2] - pose[2][:2]))
    want_pose = ((pose[:POSE_PTS] - origin) / scale)[:, :2]
    assert np.allclose(np.array(out["p"]).reshape(POSE_PTS, 2), want_pose, atol=2e-3)

    got = np.array(out["r"]).reshape(NUM_LANDMARKS, 2)
    want_wrist = ((right[0] - origin) / scale)[:2]
    assert np.allclose(got[0], want_wrist, atol=2e-3)

    # handshape: same geometry up to the normalisation encode_frame applied
    rel = right[:, :2] - right[0, :2]
    rel = rel / np.max(np.linalg.norm(right - right[0], axis=1)) * HAND_SCALE
    assert np.allclose(got - got[0], rel, atol=2e-3)

    # a missing hand must produce no key at all, not a hand at the origin
    assert "l" not in out


def test_absent_pose_yields_no_body():
    out = decode_frame(encode_frame(None, None, None))
    assert out["p"] == []


def test_presence_and_medoid_prefer_tracked_clips():
    """The medoid must be chosen among well-tracked clips, not over all of them.

    A clip where tracking dropped out renders as a skeleton that blinks, and
    nothing else in the pipeline would reject it.
    """
    from src.features import FRAME_DIM, IDX_POSE_FLAG, IDX_RIGHT_FLAG

    good = np.zeros((4, 8, FRAME_DIM), np.float32)
    good[:, :, IDX_RIGHT_FLAG] = 1.0
    good[:, :, IDX_POSE_FLAG] = 1.0
    good[3] += 9.0  # an outlier, but fully tracked
    dropout = good[0].copy()
    dropout[:, IDX_POSE_FLAG] = 0.0

    assert presence(good[0]) == pytest.approx(1.0)
    assert presence(dropout) == pytest.approx(0.0)

    clips = np.concatenate([dropout[None], good])
    assert pick_example(clips) != 0  # never the untracked clip


@pytest.mark.skipif(not GUIDES.is_file(), reason="run: bash scripts/build_guides.sh")
def test_guides_cover_the_deployed_vocabulary():
    """Every sign the model can emit has a guide, and nothing else does.

    `unknown` is the exception on purpose: there is no sign for a reject class.
    """
    torch = pytest.importorskip("torch")
    if not MODEL.is_file():
        pytest.skip("no promoted word model")
    classes = torch.load(MODEL, map_location="cpu", weights_only=False)["classes"]
    guides = json.loads(GUIDES.read_text())["signs"]
    assert set(guides) == set(classes) - {UNKNOWN}


@pytest.mark.skipif(not GUIDES.is_file(), reason="run: bash scripts/build_guides.sh")
def test_guide_frames_are_drawable():
    g = json.loads(GUIDES.read_text())
    v = g["view"]
    assert v["x0"] < v["x1"] and v["y0"] < v["y1"]
    for word, sign in g["signs"].items():
        assert sign["frames"], word
        for f in sign["frames"]:
            assert len(f["p"]) in (0, POSE_PTS * 2), word
            for hand in ("r", "l"):
                assert len(f.get(hand, [])) in (0, NUM_LANDMARKS * 2), word
        # a guide with no hand in any frame teaches nothing
        assert any(f.get("r") or f.get("l") for f in sign["frames"]), word
