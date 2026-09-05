"""End-to-end WebSocket checks for the live path.

Catches the failure mode that offline metrics cannot see: the browser and the
server disagreeing about the message shape or the feature layout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import backend.app as app_mod  # noqa: E402
from src.features import encode_frame  # noqa: E402

POSE = [[0.5, 0.2, 0.0], [0.4, 0.4, 0.0], [0.6, 0.4, 0.0], [0.35, 0.6, 0.0], [0.65, 0.6, 0.0]]


@pytest.fixture
def client():
    return TestClient(app_mod.app)


def test_health_reports_both_models(client):
    body = client.get("/health").json()
    assert {"letter_model", "word_model", "piper"} <= body.keys()


class FakeRecognizer:
    classes = ["hello", "thanks", "please"]

    def predict(self, segment, top_k=3):
        assert segment.ndim == 2 and segment.shape[1] == 150
        return [("hello", 0.9), ("thanks", 0.05), ("please", 0.03)]


def _drain(ws):
    """Read everything the server produced for the frames sent so far.

    The server no longer answers every frame with a status line — it reports
    state only when state changes, and adds provisional guesses mid-sign — so a
    test cannot pair one receive with one send. Messages are ordered, so a
    `reset` round-trip is a reliable fence to read up to.
    """
    ws.send_json({"type": "reset"})
    out = []
    while True:
        msg = ws.receive_json()
        if msg.get("type") == "reset":
            return out
        out.append(msg)


def _moving_stream():
    rng = np.random.default_rng(0)
    hand = rng.random((21, 3)).astype(np.float32)
    frames = [hand] * 10
    for i in range(30):
        frames.append(hand + np.array([0.02 * i, 0.0, 0.0], np.float32))
    return frames


def test_word_stream_segments_and_classifies(client, monkeypatch):
    """A still → moving → still stream must produce exactly one word event."""
    monkeypatch.setattr(app_mod, "_word", FakeRecognizer())
    frames = _moving_stream()
    frames += [frames[-1]] * 15

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "mode", "mode": "word"})
        assert ws.receive_json()["mode"] == "word"
        for f in frames:
            ws.send_json(
                {"type": "frame", "right": f.reshape(-1).tolist(), "left": None, "pose": POSE}
            )
        msgs = _drain(ws)

    words = [m for m in msgs if m["type"] == "word"]
    assert len(words) == 1
    assert words[0]["label"] == "hello"
    assert [a["label"] for a in words[0]["alternatives"]] == ["hello", "thanks", "please"]


def test_a_sign_in_progress_gets_a_provisional_answer(client, monkeypatch):
    """The user should see a guess during the sign, not only after the pause."""
    monkeypatch.setattr(app_mod, "_word", FakeRecognizer())

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "mode", "mode": "word"})
        ws.receive_json()
        for f in _moving_stream():  # no trailing stillness: the sign is still open
            ws.send_json(
                {"type": "frame", "right": f.reshape(-1).tolist(), "left": None, "pose": POSE}
            )
        msgs = _drain(ws)

    previews = [m for m in msgs if m["type"] == "word_preview"]
    assert previews, "no provisional guess while the sign was in progress"
    assert previews[0]["label"] == "hello"
    assert not [m for m in msgs if m["type"] == "word"], "an open sign must not be committed"


def test_dropping_the_hands_ends_the_sign(client, monkeypatch):
    """Lowering the hands must close the segment, not leave it open until Stop."""
    monkeypatch.setattr(app_mod, "_word", FakeRecognizer())

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "mode", "mode": "word"})
        ws.receive_json()
        for f in _moving_stream():
            ws.send_json(
                {"type": "frame", "right": f.reshape(-1).tolist(), "left": None, "pose": POSE}
            )
        for _ in range(6):  # hands out of frame — no landmarks at all
            ws.send_json({"type": "frame", "right": None, "left": None, "pose": POSE})
        msgs = _drain(ws)

    assert [m for m in msgs if m["type"] == "word"], "hands leaving the frame never ended the sign"


def test_letter_mode_contract_is_unchanged(client, monkeypatch):
    class FakeEnsemble:
        def predict(self, feat):
            assert feat.shape == (63,)
            return "A", 0.87

    monkeypatch.setattr(app_mod, "_letter", FakeEnsemble())
    xyz = np.random.default_rng(1).random((21, 3)).astype(np.float32).reshape(-1).tolist()

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "features", "xyz": xyz})
        msg = ws.receive_json()
    assert msg["type"] == "letter" and msg["label"] == "A"


def test_bad_feature_size_is_reported_not_crashed(client, monkeypatch):
    monkeypatch.setattr(app_mod, "_letter", object())
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "features", "xyz": [0.0] * 10})
        assert "error" in ws.receive_json()


def test_compose_turns_glosses_into_a_sentence(client, monkeypatch):
    """/compose and /speak?compose must route through the local Ollama stage."""

    class FakeComposer:
        model = "fake"

        def compose(self, glosses, context=None):
            assert glosses == ["ME", "HUNGRY"]
            assert context == ["Hello there."]
            return {"text": "I am hungry.", "source": "ollama", "model": self.model}

        def available(self):
            return True

    monkeypatch.setattr(app_mod, "_composer", FakeComposer())
    spoken = []
    monkeypatch.setattr(app_mod.speaker, "say", spoken.append)

    body = {"glosses": ["ME", "HUNGRY"], "context": ["Hello there."]}
    assert client.post("/compose", json=body).json()["text"] == "I am hungry."

    out = client.post("/speak", json={**body, "compose": True}).json()
    assert out["text"] == "I am hungry."
    assert spoken == ["I am hungry."], "the sentence is spoken, not the glosses"


def test_speak_without_compose_is_literal(client, monkeypatch):
    """Letter mode spells actual text; it must not be run through the model."""
    spoken = []
    monkeypatch.setattr(app_mod.speaker, "say", spoken.append)
    client.post("/speak", json={"text": "HELLO"})
    assert spoken == ["HELLO"]


def test_frontend_pose_indices_match_the_extractor():
    """The browser must send the same pose landmarks the model was trained on."""
    from src.holistic import POSE_KEEP

    html = (ROOT / "frontend" / "index.html").read_text()
    expected = "const POSE_KEEP = [" + ", ".join(str(i) for i in POSE_KEEP) + "]"
    assert expected in html, f"frontend POSE_KEEP must be {POSE_KEEP}"


def test_word_recognizer_round_trips_a_checkpoint(tmp_path):
    """A saved checkpoint must load and score a variable-length segment.

    Guards the train/serve contract: the checkpoint carries the normalisation
    statistics and clip length, so inference cannot silently disagree with
    training about either.
    """
    import torch

    from src.infer import WordRecognizer
    from src.models.temporal import SignGRU

    classes = ["hello", "thanks", "please"]
    torch.save(
        {
            "state_dict": SignGRU(300, len(classes)).state_dict(),
            "classes": classes,
            "mu": np.zeros(150, np.float32),
            "sd": np.ones(150, np.float32),
            "in_dim": 300,
            "clip_len": 32,
        },
        tmp_path / "sign_gru.pt",
    )
    rec = WordRecognizer(tmp_path / "sign_gru.pt", device="cpu")

    for n_frames in (9, 32, 77):  # shorter, exact, and longer than clip_len
        top = rec.predict(np.random.default_rng(0).random((n_frames, 150)).astype(np.float32))
        assert len(top) == 3
        assert {label for label, _ in top} == set(classes)
        assert abs(sum(c for _, c in top) - 1.0) < 1e-4
