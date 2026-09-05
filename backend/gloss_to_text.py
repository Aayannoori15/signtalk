"""Gloss-to-English composition with a local Ollama model.

The recogniser emits ASL *glosses*, which are not English. ASL is its own
language: it uses topic-comment order, omits articles and the copula, does not
inflect verbs, and places time markers first. So a recognised sequence like

    YESTERDAY ME STORE GO

is not a broken English sentence, it is a well-formed ASL one. Speaking the
glosses verbatim through TTS produces telegraphic output; translating them
produces "I went to the store yesterday."

This stage runs on a local Ollama server, so the system stays fully offline —
the same property that motivated local Piper TTS rather than a cloud voice.
If Ollama is unavailable the glosses are spoken as-is; degraded, never broken.

Latency is the whole design constraint here, because this sits between the
signer and the listener hearing them. Measured against gemma4:e2b on an
M-series Mac:

    first call, model not resident   61.1 s   (weights loading from disk)
    warm, keep_alive held             1.3-2.1 s per sentence

So the model is pinned in memory with `keep_alive` and warmed in the background
at server start. Without that pinning the first sentence a user ever speaks
takes a minute, which reads as a hang.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "")
# How long Ollama should hold the weights in RAM between sentences. A demo sits
# idle between utterances far longer than Ollama's 5-minute default.
KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")

SYSTEM = (
    "Translate American Sign Language gloss into one natural English sentence.\n"
    "Glosses are uninflected words in ASL order: ASL drops articles and the verb "
    "'to be', does not mark tense on verbs, and puts time markers first.\n"
    "Add only the grammar English requires. Never add facts, names or numbers that "
    "are not in the glosses. If the glosses are too few or incoherent, just join "
    "them as a short phrase.\n"
    # Without this the model reads a trailing ME as the addressee: "DRINK WANT
    # ME" came back as "Do you want me to drink?". The signer is speaking for
    # themselves, so first person is the most common construction there is, and
    # the 33 extra prompt tokens (~0.15 s) buy it.
    "ME and I are the signer: translate them as first person 'I' or 'me', never "
    "as 'you'. YOU is the person being spoken to.\n"
    "Reply with the sentence only."
)

# Four shots, not more. The prompt is re-evaluated on every call — Ollama's KV
# cache only helps when the whole prompt repeats — so prompt length is paid per
# sentence: 258 tokens cost 2.4 s, 189 tokens cost 1.8 s, and dropping the shots
# entirely got to 1.2 s but stopped translating ("TOMORROW WORK GO ME" came back
# unchanged). These four cover the constructions the shots actually buy:
# past tense, wh-question, yes/no question, and completive FINISH.
EXAMPLES = [
    ("YESTERDAY ME STORE GO", "I went to the store yesterday."),
    ("ME NAME WHAT", "What is my name?"),
    ("YOU HUNGRY", "Are you hungry?"),
    ("BOOK ME FINISH READ", "I have finished reading the book."),
]

# The recogniser is ~62% top-1, so a gloss list is a noisy transcript. The
# preceding utterances are given to the model as context because they are the
# cheapest available evidence for which reading of an ambiguous gloss is meant.
# They are context only: the rules above still forbid importing facts from them.
CONTEXT_HEADER = "Earlier in this conversation the signer said:"


class GlossComposer:
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        model: str = DEFAULT_MODEL,
        timeout: float = 12.0,
        cache_size: int = 64,
    ):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.model = model or self._first_model()
        self._cache: dict[tuple, dict] = {}
        self._cache_size = cache_size
        self._warm = False
        self._lock = threading.Lock()

    # -- ollama plumbing ---------------------------------------------------
    def _get(self, path: str) -> dict | None:
        try:
            with urllib.request.urlopen(f"{self.host}{path}", timeout=3) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            return None

    def _first_model(self) -> str:
        """Pick whatever the local Ollama already has, rather than hardcoding."""
        tags = self._get("/api/tags") or {}
        names = [m.get("name") for m in tags.get("models", []) if m.get("name")]
        if not names:
            return ""
        # prefer a small instruct-ish model when several are installed
        for want in ("llama", "qwen", "mistral", "phi", "gemma"):
            for n in names:
                if want in n.lower():
                    return n
        return names[0]

    def available(self) -> bool:
        return bool(self.model) and self._get("/api/tags") is not None

    def _generate(self, prompt: str, timeout: float, num_predict: int = 64) -> str | None:
        body = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "system": SYSTEM,
                "stream": False,
                "think": False,  # thinking models would otherwise emit reasoning
                "keep_alive": KEEP_ALIVE,
                "options": {
                    "temperature": 0.2,
                    "num_predict": num_predict,
                    "stop": ["\n", "Glosses:"],
                },
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return (json.loads(r.read()).get("response") or "")
        except Exception as exc:
            print(f"[compose] ollama failed: {exc}", flush=True)
            return None

    def warm(self, timeout: float = 180.0) -> bool:
        """Load the weights and hold them, before any user is waiting on it.

        Called in a background thread at server start. The timeout is long on
        purpose: this is the one call that legitimately takes a minute, and it
        is the call that stops every later one from taking a minute.
        """
        if not self.model:
            self.model = self._first_model()
        if not self.model:
            return False
        with self._lock:
            t0 = time.perf_counter()
            ok = self._generate(self._prompt(["HELLO"], []), timeout, num_predict=8) is not None
            self._warm = ok
            print(
                f"[compose] {self.model} warm in {time.perf_counter() - t0:.1f}s"
                if ok
                else f"[compose] could not warm {self.model}",
                flush=True,
            )
        return ok

    # -- composition -------------------------------------------------------
    def _prompt(self, glosses: list[str], context: list[str]) -> str:
        shots = "\n\n".join(f"Glosses: {g}\nEnglish: {e}" for g, e in EXAMPLES)
        text = " ".join(g.upper() for g in glosses)
        head = ""
        if context:
            recent = " ".join(f'"{c}"' for c in context[-3:])
            head = f"{CONTEXT_HEADER} {recent}\n\n"
        return f"{shots}\n\n{head}Glosses: {text}\nEnglish:"

    def compose(self, glosses: list[str], context: list[str] | None = None) -> dict:
        """Glosses -> one English sentence. Always returns something speakable."""
        glosses = [g.strip() for g in glosses if g and g.strip()]
        context = [c.strip() for c in (context or []) if c and c.strip()]
        fallback = " ".join(glosses)
        if not glosses:
            return {"text": "", "source": "empty", "model": self.model}

        key = (tuple(glosses), tuple(context[-3:]))
        hit = self._cache.get(key)
        if hit is not None:
            return {**hit, "source": "cache"}

        if not self.available():
            return {"text": fallback, "source": "fallback", "model": ""}

        t0 = time.perf_counter()
        # A cold server would blow any interactive timeout, so the first call
        # after start is allowed the full load; warm() normally got there first.
        raw = self._generate(
            self._prompt(glosses, context), self.timeout if self._warm else 180.0
        )
        if raw is None:
            return {"text": fallback, "source": "fallback", "model": self.model}
        self._warm = True

        text = raw.strip().strip('"').split("\n")[0].strip()
        if not text:
            return {"text": fallback, "source": "fallback", "model": self.model}
        out = {
            "text": text,
            "source": "ollama",
            "model": self.model,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "glosses": glosses,
        }
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = out
        return out
