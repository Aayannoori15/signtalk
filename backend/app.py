"""FastAPI + WebSocket inference for SignTalk Live.

Two recognition modes share one server:

  letter  fingerspelling. One frame -> one 63-D vector -> one letter, committed
          by holding it steady. This is the original path and still works.
  word    WLASL glosses. Landmarks stream into a motion segmenter; a completed
          sign segment is classified as a whole clip by the temporal model.

Word mode is not letter mode with a bigger label set: a word sign is a
trajectory, so it must be segmented and classified as a sequence.

Recognised glosses are then composed into English by a local Ollama model
(backend/gloss_to_text.py) before they are spoken, because ASL gloss order is
not English word order.

Everything that can block for more than a frame — torch inference, Ollama,
Piper — runs off the event loop via `asyncio.to_thread`. The socket has to keep
draining while a sign is being classified, or the landmarks that arrive during
inference are the ones that get delayed.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.gloss_to_text import GlossComposer
from backend.tts import Speaker
from src.ensemble import load_ensemble
from src.features import EMA, encode_frame, landmarks_to_vector
from src.segmenter import SignSegmenter
from src.vocab import UNKNOWN

LETTER_MODEL = ROOT / "models" / "ensemble.joblib"
WORD_MODEL = ROOT / "models" / "sign_gru.pt"
FRONTEND = ROOT / "frontend"

# Calibrated, not guessed — and calibrated *per model*, which is why this is
# read from a file rather than written as a literal. The threshold decides
# whether a recognised sign reaches the user at all, and the right value is a
# property of the checkpoint, not of the pipeline: the WLASL model's correct
# predictions have median confidence 0.55 (threshold 0.15), the ASL-50 model's
# have 0.905 (threshold 0.372). Carrying one model's threshold onto the other
# is silent in every offline metric — too low and the model speaks on signs it
# was never taught, too high and correct answers vanish with nothing shown in
# their place, which users read as "it doesn't work" rather than "unsure".
#
# `scripts/promote.py` copies conf_calibration.json next to the model it
# promotes, so the two can never drift apart. The literal below is only the
# fallback for a checkpoint that has never been calibrated.
def _calibrated_conf_min(default: float = 0.15) -> float:
    env = os.environ.get("WORD_CONF_MIN")
    if env is not None:
        return float(env)
    side = WORD_MODEL.with_name("conf_calibration.json")
    if side.exists():
        try:
            return float(json.loads(side.read_text())["recommended_WORD_CONF_MIN"])
        except (ValueError, KeyError, OSError):
            pass  # a malformed sidecar must not stop the server booting
    return default


WORD_CONF_MIN = _calibrated_conf_min()

# A provisional guess is sent every this-many frames while a sign is still in
# progress. Classification costs ~5 ms, so at ~20 fps this is under 3% of a
# core, and it is what makes the demo answer *during* the sign instead of only
# after the closing pause.
PREVIEW_EVERY = int(os.environ.get("WORD_PREVIEW_EVERY", "5"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    for loader, name in ((letter_model, "letter"), (word_model, "word")):
        try:
            loader()
            print(f"[model] {name} ready", flush=True)
            if name == "word":
                # warm on a segment the shape of a real one, so the first user
                # sign does not pay for lazy kernel initialisation
                word_model().predict(np.zeros((24, 150), np.float32))
                print("[model] word warmed", flush=True)
        except Exception as exc:
            print(f"[model] {name} unavailable: {exc}", flush=True)
    # Ollama holds several GB of weights; loading them takes ~60 s cold. Do it
    # now, in the background, rather than on the first sentence someone speaks.
    asyncio.get_running_loop().run_in_executor(None, composer().warm)
    yield


app = FastAPI(title="SignTalk Live", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# sign_guides.json is 1.6 MB of landmark coordinates and compresses ~7x. It is
# the only large static asset, but it is fetched on every page load.
app.add_middleware(GZipMiddleware, minimum_size=1024)

_letter = None
_word = None
_composer: GlossComposer | None = None
speaker = Speaker()


def letter_model():
    global _letter
    if _letter is None:
        if not LETTER_MODEL.is_file():
            raise RuntimeError("no letter model — run: bash scripts/train_letters.sh")
        _letter = load_ensemble(LETTER_MODEL)
    return _letter


def word_model():
    global _word
    if _word is None:
        if not WORD_MODEL.is_file():
            raise RuntimeError("no word model — run: bash scripts/train_words.sh")
        from src.infer import WordRecognizer

        _word = WordRecognizer(WORD_MODEL)
    return _word


def composer() -> GlossComposer:
    global _composer
    if _composer is None:
        _composer = GlossComposer()
    return _composer


class SpeakIn(BaseModel):
    text: str = ""
    glosses: list[str] = []
    context: list[str] = []
    # Speak the English sentence rather than the raw glosses. Off for letter
    # mode, where the buffer is already spelled-out text.
    compose: bool = False


class ComposeIn(BaseModel):
    glosses: list[str] = []
    text: str = ""
    context: list[str] = []


@app.get("/health")
def health():
    comp = composer()
    return {
        "letter_model": LETTER_MODEL.is_file(),
        "word_model": WORD_MODEL.is_file(),
        "piper": bool(speaker.ok),
        "ollama": comp.available(),
        "ollama_model": comp.model,
    }


def _glosses_of(body) -> list[str]:
    # The reject label is filtered here as well as at classification time. This
    # is the last point before the glosses reach Ollama and then Piper, and a
    # buffer built by an older client — or by a replay script — can still carry
    # one. "unknown" composed into a sentence is spoken aloud, so the cost of
    # missing it is a wrong word in the user's mouth.
    words = body.glosses or [w for w in (body.text or "").split() if w]
    return [w for w in words if w != UNKNOWN]


@app.post("/compose")
def compose_endpoint(body: ComposeIn):
    """Glosses -> one English sentence, via the local Ollama model.

    A plain `def` on purpose: FastAPI runs it in a worker thread, so a ~2 s
    Ollama call does not stall the WebSocket carrying landmarks.
    """
    return composer().compose(_glosses_of(body), body.context)


@app.post("/speak")
def speak(body: SpeakIn):
    out = {"text": body.text, "source": "raw"}
    if body.compose:
        out = composer().compose(_glosses_of(body), body.context)
    speaker.say(out["text"])
    return {"ok": True, **out}


def _classify(segment: np.ndarray, kind: str = "word") -> dict:
    t0 = time.perf_counter()
    top = word_model().predict(segment, top_k=3)
    ms = (time.perf_counter() - t0) * 1000.0
    label, conf = top[0]
    # `unknown` is a reject decision, not a word. The ASL-50 model carries it as
    # a real 51st class — the largest one — so it wins the argmax often, and
    # naming it the way any other label is named appends the literal string
    # "unknown" to the sentence and then speaks it. Send no label at all: the
    # client already treats a missing label as "nothing to commit", so the
    # reject path stays silent in the buffer, in /compose and in the TTS.
    #
    # Deliberately no fallback to the runner-up. The reject class exists so the
    # system can decline a sign it was never taught; answering with second place
    # is exactly the behaviour it was added to prevent.
    rejected = label == UNKNOWN
    return {
        "type": kind,
        # name the best guess unless it is the reject class; the UI marks an
        # unsure one rather than hiding it, so the user can see the system is
        # working and pick from the alternatives
        "label": None if rejected else label,
        "rejected": rejected,
        "low_confidence": conf < WORD_CONF_MIN,
        "conf": conf,
        "alternatives": [{"label": l, "conf": c} for l, c in top],
        "frames": int(len(segment)),
        "infer_ms": round(ms, 2),
    }


def _as_landmarks(raw) -> np.ndarray | None:
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size % 3 or arr.size == 0:
        return None
    return arr.reshape(-1, 3)


@app.websocket("/ws")
async def ws_infer(ws: WebSocket):
    await ws.accept()
    ema = EMA(alpha=0.4)
    seg = SignSegmenter()
    mode = "letter"
    last_state: tuple[bool, int] | None = None

    async def send_state():
        """Only on change. A status line per frame is 20 messages a second of
        JSON the browser parses and throws away."""
        nonlocal last_state
        state = (seg.active, len(seg.pending))
        if state == last_state:
            return
        last_state = state
        await ws.send_json({"type": "state", "active": state[0], "frames": state[1]})

    async def commit(segment: np.ndarray) -> dict:
        """Classify a finished sign. The segmenter has reset itself, so the next
        frame's state is worth announcing whatever it says."""
        nonlocal last_state
        last_state = None
        return await asyncio.to_thread(_classify, segment, "word")

    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type", "features")

            if kind == "mode":
                mode = msg.get("mode", "letter")
                ema.reset()
                seg.reset()
                last_state = None
                await ws.send_json({"type": "mode", "mode": mode})
                continue

            if kind == "flush":
                # explicit Stop, or end of stream: classify whatever is open
                done = seg.flush()
                last_state = None
                if done is None:
                    await ws.send_json({"type": "state", "active": False, "frames": 0})
                    continue
                await ws.send_json(await commit(done))
                continue

            if kind == "reset":
                ema.reset()
                seg.reset()
                last_state = None
                await ws.send_json({"type": "reset"})
                continue

            if mode == "word":
                right = _as_landmarks(msg.get("right"))
                left = _as_landmarks(msg.get("left"))
                pose = _as_landmarks(msg.get("pose"))
                if right is None and left is None:
                    # No hand in frame. Lowering the hands is how a sign ends,
                    # so this has to advance the segmenter — skipping it left an
                    # open sign open until Stop.
                    done = seg.push_idle()
                    if done is None:
                        await send_state()
                        continue
                    await ws.send_json(await commit(done))
                    continue
                frame = encode_frame(right, left, pose)
                done = seg.push(frame)
                if done is None:
                    await send_state()
                    n = len(seg.pending)
                    # A provisional read of the sign so far. It does not touch
                    # the segmenter, so it is not a commit and must not reset
                    # the reported state.
                    if seg.active and n >= seg.min_frames and n % PREVIEW_EVERY == 0:
                        prov = await asyncio.to_thread(
                            _classify, np.stack(seg.pending), "word_preview"
                        )
                        await ws.send_json(prov)
                    continue
                await ws.send_json(await commit(done))
                continue

            # --- letter mode (unchanged contract) ---
            raw = msg.get("data") or msg.get("xyz")
            if raw is None:
                continue
            arr = np.asarray(raw, dtype=np.float32).reshape(-1)
            if arr.size != 63:
                await ws.send_json({"error": f"bad feature size {arr.size}"})
                continue
            feat = ema.update(landmarks_to_vector(arr))
            t0 = time.perf_counter()
            label, conf = letter_model().predict(feat)
            ms = (time.perf_counter() - t0) * 1000.0
            await ws.send_json(
                {"type": "letter", "label": label, "conf": conf, "infer_ms": round(ms, 2)}
            )
    except WebSocketDisconnect:
        return


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
