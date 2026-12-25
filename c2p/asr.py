"""Speech recognition bundled with the app: faster-whisper (MIT) on the CPU, so checking what a clip says needs no
cloning app. Used to drop clips that do not say their sentence, and to write down what a voice sample says.

Settings (environment):
  C2P_WHISPER_MODEL   faster-whisper model name (default base.en, chosen by comparing Whisper sizes, 2026-12-19)
  C2P_ASR             whisper (default) | engine: use the cloning app's speech recognition instead
"""
from __future__ import annotations

import importlib.util
import logging
import os
import threading
from pathlib import Path

import numpy as np

from . import audio

log = logging.getLogger("c2p.asr")
MODEL = os.environ.get("C2P_WHISPER_MODEL", "base.en")
SR = 16000
_model = None
_lock = threading.Lock()  # one model in memory, shared by the preview and training threads


def to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Whisper's input: mono float32 at 16 kHz (linear resampling is enough for recognition)."""
    wav = np.asarray(wav, dtype=np.float32)
    if sr == SR or len(wav) == 0:
        return wav
    n = int(round(len(wav) * SR / sr))
    return np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)


def available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _load():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            log.info("loading Whisper %s (downloaded once on first use)", MODEL)
            _model = WhisperModel(MODEL, device="cpu", compute_type="int8")
        return _model


def transcribe(path: Path) -> str:
    m = _load()
    segs, _ = m.transcribe(to_16k(*audio.read_mono(path)), language="en", beam_size=1, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def words(wav: np.ndarray, sr: int, progress=None) -> list[dict]:
    """Every word with its timing and Whisper's confidence, for cutting a long recording (split.py).
    progress(seconds_done) after each stretch of speech."""
    m = _load()
    segs, _ = m.transcribe(to_16k(wav, sr), language="en", beam_size=5, word_timestamps=True, vad_filter=False,
                           condition_on_previous_text=False)  # one misheard stretch must not derail the rest
    out = []
    for s in segs:
        out += [{"start": float(w.start), "end": float(w.end), "word": w.word, "prob": float(w.probability)}
                for w in (s.words or []) if w.word.strip()]
        if progress:
            progress(float(s.end))
    return out


def transcriber(engine):
    """The bundled Whisper, unless C2P_ASR=engine or it is not installed (an install from before it was bundled)."""
    if os.environ.get("C2P_ASR", "whisper") == "engine":
        return engine.transcribe
    if available():
        return transcribe
    log.warning("faster-whisper is not installed; using the cloning app's speech recognition (run install.sh again)")
    return engine.transcribe


def describe(engine) -> str:
    return f"Whisper {MODEL} (bundled)" if transcriber(engine) is transcribe else f"{engine.name}'s"
