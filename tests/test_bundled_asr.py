"""Bundled speech recognition (faster-whisper): checking clips needs no cloning app."""
import numpy as np
import pytest

from c2p import asr, jobs, pipeline


class Engine:
    name = "voicebox"
    def transcribe(self, path): return "from the cloning app"


def test_resampling_to_16k_keeps_the_duration():
    out = asr.to_16k(np.zeros(22050, dtype=np.float32), 22050)
    assert out.dtype == np.float32 and len(out) == 16000


def test_bundled_whisper_is_used_when_installed(monkeypatch):
    monkeypatch.setattr(asr, "available", lambda: True)
    assert asr.transcriber(Engine()) is asr.transcribe
    assert "bundled" in asr.describe(Engine())


def test_the_cloning_apps_recognition_when_asked_or_not_installed(monkeypatch):
    e = Engine()
    monkeypatch.setattr(asr, "available", lambda: True)
    monkeypatch.setenv("C2P_ASR", "engine")
    assert asr.transcriber(e)("x.wav") == "from the cloning app"
    monkeypatch.delenv("C2P_ASR")
    monkeypatch.setattr(asr, "available", lambda: False)
    assert asr.transcriber(e)("x.wav") == "from the cloning app"


def test_transcribe_passes_16k_samples_to_whisper(monkeypatch, tmp_path):
    seen = {}

    class Seg:
        text = " Hello there. "

    class Model:
        def transcribe(self, samples, **kw):
            seen["n"], seen["kw"] = len(samples), kw
            return [Seg(), Seg()], None
    monkeypatch.setattr(asr, "_load", lambda: Model())
    monkeypatch.setattr(asr.audio, "read_mono", lambda p: (np.zeros(44100, dtype=np.float32), 44100))
    assert asr.transcribe(tmp_path / "a.wav") == "Hello there. Hello there."
    assert seen["n"] == 16000 and seen["kw"]["language"] == "en"


def test_clip_checks_use_the_bundled_recognition(tmp_path, monkeypatch):
    """The cloning app only speaks; Whisper (here a stand-in) decides which clips are clear."""
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    d = jobs.path(j)
    import soundfile as sf
    sf.write(str(d / "sample.wav"), np.zeros(16000 * 12, dtype=np.float32), 16000)
    jobs.update(j, mode="clone", engine_voice="v1", train={"status": "starting", "tier": "test"})

    class SpeakOnly:
        name = "voicebox"
        def speak(self, voice, text, out):
            sf.write(str(out), np.zeros(16000 * 2, dtype=np.float32), 16000)
            return out
        def transcribe(self, path): raise AssertionError("must use the bundled recognition")
        def clone(self, *a): return "v1"

    said = dict(pipeline.select_sentences(pipeline.TIERS["test"]["sentences"]))
    monkeypatch.setattr(asr, "available", lambda: True)
    monkeypatch.setattr(asr, "transcribe", lambda p: said.get(p.stem, ""))
    kept = pipeline._make_clips(j, "test", SpeakOnly(), jobs.load(j))
    assert kept == len(said)
