"""Piper TTS: Mac = wav + afplay (fallback: say); Jetson = aplay raw PCM."""

from __future__ import annotations

import os
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _piper_bin() -> str:
    local = ROOT / "tools" / "piper" / "piper"
    if local.is_file():
        return str(local)
    return shutil.which("piper") or "piper"


def _voice_paths() -> tuple[Path, Path]:
    model = Path(os.environ.get("PIPER_MODEL", ROOT / "models" / "en_US-lessac-medium.onnx"))
    cfg = Path(os.environ.get("PIPER_CONFIG", ROOT / "models" / "en_US-lessac-medium.onnx.json"))
    return model, cfg


def _piper_env(bin_path: str) -> dict:
    env = os.environ.copy()
    libdir = str(Path(bin_path).resolve().parent)
    for key in ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env[key] = libdir + os.pathsep + env.get(key, "")
    return env


class Speaker:
    def __init__(self, queue_size: int = 4):
        self.bin = _piper_bin()
        self.model, self.config = _voice_paths()
        self.mac = platform.system() == "Darwin"
        self.libdir = str(Path(self.bin).resolve().parent)
        self._q: queue.Queue[str] = queue.Queue(maxsize=queue_size)
        threading.Thread(target=self._worker, daemon=True).start()
        self.ok = Path(self.bin).is_file() or bool(shutil.which(self.bin))
        if not self.ok:
            print("[TTS] piper not found — Mac will use `say`; Jetson needs scripts/download_piper.sh")
        if not self.model.is_file():
            print(f"[TTS] voice missing: {self.model}")

    def say(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        try:
            self._q.put_nowait(text)
        except queue.Full:
            pass

    def _worker(self) -> None:
        while True:
            self._speak(self._q.get())

    def _speak_mac_say(self, text: str) -> None:
        subprocess.run(["say", text], check=False)

    def _speak_linux(self, text: str, env: dict) -> None:
        fd, wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            proc = subprocess.run(
                [
                    self.bin,
                    "--model", str(self.model),
                    "--config", str(self.config),
                    "--output_file", wav,
                ],
                input=text.encode(),
                capture_output=True,
                env=env,
                cwd=self.libdir,
            )
            ok_wav = Path(wav).is_file() and Path(wav).stat().st_size > 64
            if proc.returncode != 0 or not ok_wav:
                err = (proc.stderr or b"").decode(errors="replace")[:400]
                print(f"[TTS] piper failed (rc={proc.returncode}): {err}")
                if shutil.which("espeak"):
                    subprocess.run(["espeak", text], check=False)
                return
            play = subprocess.run(["aplay", wav], capture_output=True)
            if play.returncode != 0:
                print("[TTS] aplay failed", (play.stderr or b"").decode(errors="replace")[:200])
                if shutil.which("espeak"):
                    subprocess.run(["espeak", text], check=False)
        finally:
            Path(wav).unlink(missing_ok=True)

    def _speak(self, text: str) -> None:
        if self.mac and (not self.ok or not self.model.is_file()):
            self._speak_mac_say(text)
            return
        if not self.ok or not self.model.is_file():
            if shutil.which("espeak"):
                subprocess.run(["espeak", text], check=False)
            else:
                print(f"[TTS skip] {text}")
            return
        env = _piper_env(self.bin)
        try:
            if self.mac:
                fd, wav = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                try:
                    proc = subprocess.run(
                        [
                            self.bin,
                            "--model", str(self.model),
                            "--config", str(self.config),
                            "--output_file", wav,
                        ],
                        input=text.encode(),
                        capture_output=True,
                        env=env,
                        cwd=self.libdir,
                    )
                    ok_wav = Path(wav).is_file() and Path(wav).stat().st_size > 64
                    if proc.returncode != 0 or not ok_wav:
                        err = (proc.stderr or b"").decode(errors="replace")[:400]
                        print(f"[TTS] piper failed (rc={proc.returncode}): {err}")
                        self._speak_mac_say(text)
                        return
                    play = subprocess.run(["afplay", wav], capture_output=True)
                    if play.returncode != 0:
                        print("[TTS] afplay failed, using say")
                        self._speak_mac_say(text)
                finally:
                    Path(wav).unlink(missing_ok=True)
            else:
                self._speak_linux(text, env)
        except Exception as e:
            print(f"[TTS] {e}")
            if self.mac:
                self._speak_mac_say(text)
            elif shutil.which("espeak"):
                subprocess.run(["espeak", text], check=False)
