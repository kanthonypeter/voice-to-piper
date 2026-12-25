"""Regression tests for voice projects, job lifecycle and the training engine."""
import io
import os
import subprocess
import sys
import time
import wave
import zipfile

import numpy as np
import pytest

from c2p import jobs, pipeline


def _wav_bytes(seconds=1.5, sr=22050, f=220):
    t = np.arange(int(seconds * sr)) / sr
    pcm = (0.2 * np.sin(2 * np.pi * f * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _zip(n=60, bad=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("metadata.csv", "".join(f"c{i:03d}|Sentence number {i}.\n" for i in range(n)))
        for i in range(n):
            z.writestr(f"wav/c{i:03d}.wav", b"not a wav" if i == bad else _wav_bytes())
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from c2p import app as app_mod, speaker
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    monkeypatch.setattr(pipeline, "SPEED", tmp_path / "speed.json")
    monkeypatch.setattr(speaker, "embed", lambda wav, sr: np.ones(4))
    monkeypatch.setattr(speaker, "similarity", lambda a, b: 0.9)
    submitted = []
    monkeypatch.setattr(app_mod.worker, "submit", lambda *a: submitted.append(("preview", a)))
    monkeypatch.setattr(app_mod.train_worker, "submit", lambda *a: submitted.append(("train", a)))
    return TestClient(app_mod.app), app_mod, submitted


def _finished_own_job(c):
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    assert c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _zip())}).status_code == 200
    out = jobs.path(j) / "out"
    out.mkdir()
    (out / "en_US-v-low.onnx").write_bytes(b"onnx")
    (out / "en_US-v-low.onnx.json").write_text("{}")
    jobs.update(j, train={"status": "done", "voice_name": "en_US-v-low", "tier": "quick"})
    return j


# ---------------------------------------------------------------- a re-upload must not lose a finished voice
def test_a_bad_reupload_leaves_the_finished_voice_and_recordings_alone(client):
    c, _, _ = client
    j = _finished_own_job(c)
    d = jobs.path(j)
    r = c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _zip(bad=7))})
    assert r.status_code == 422 and "c007" in r.text
    assert (d / "out" / "en_US-v-low.onnx").exists()
    assert len(list((d / "dataset" / "wav").glob("*.wav"))) == 60
    assert not (d / "old").exists()


def test_a_good_reupload_starts_a_new_voice(client):
    c, _, _ = client
    j = _finished_own_job(c)
    job = c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _zip(n=70))}).json()
    assert job["dataset"]["clips"] == 70
    assert (job.get("train") or {}).get("status") != "done"
    assert c.get(f"/api/jobs/{j}/download").status_code == 409


def test_download_refuses_when_the_voice_file_is_missing(client):
    c, _, _ = client
    j = _finished_own_job(c)
    (jobs.path(j) / "out" / "en_US-v-low.onnx").unlink()
    assert c.get(f"/api/jobs/{j}/download").status_code == 409


# ---------------------------------------------------------------- one job at a time, preview included
def test_no_preview_while_another_voice_trains(client):
    c, _, submitted = client
    busy = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    jobs.update(busy, train={"status": "training", "tier": "quick"})
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    jobs.update(j, sample={"ok": True})
    assert c.post(f"/api/jobs/{j}/preview").status_code == 409
    assert not submitted


def test_no_training_while_another_voice_previews(client):
    c, app_mod, submitted = client
    other = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    jobs.update(other, preview={"status": "running"})
    j = _finished_own_job(c)
    jobs.update(j, train=None, approved=True)
    assert c.post(f"/api/jobs/{j}/train", json={"tier": app_mod.OFFERED_TIERS[0]}).status_code == 409
    assert not submitted


# ---------------------------------------------------------------- deleting recordings with the cloning app offline
def test_recordings_are_deleted_even_if_the_cloning_app_is_offline(client, monkeypatch):
    c, app_mod, _ = client
    from c2p.engines.base import EngineError
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    (jobs.path(j) / "sample.wav").write_bytes(_wav_bytes())
    jobs.update(j, engine_voice="v1")

    def offline(v):
        raise EngineError("connection refused")
    monkeypatch.setattr(app_mod.engine, "forget", offline)
    assert c.delete(f"/api/jobs/{j}/recordings").status_code == 200
    assert not (jobs.path(j) / "sample.wav").exists()


# ---------------------------------------------------------------- tiers and the engine's 50-clip minimum
def test_best_is_only_offered_on_a_known_gpu():
    from c2p.app import offered_tiers
    assert "best" not in offered_tiers("auto", None)
    assert "best" in offered_tiers("gpu", None)


def test_every_tier_makes_enough_sentences_for_the_engine():
    from c2p.tiers import TIERS
    assert all(t["sentences"] >= pipeline.MIN_CLIPS for t in TIERS.values())


def test_too_few_clear_clips_stops_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    jobs.update(j, mode="clone", acknowledged=True, approved=True, train={"status": "starting", "tier": "quick"})
    monkeypatch.setattr(pipeline, "_make_clips", lambda *a: pipeline.MIN_CLIPS - 1)
    monkeypatch.setattr(pipeline, "_train_direct", lambda *a: pytest.fail("must not train"))
    with pytest.raises(RuntimeError, match="at least"):
        pipeline._run(j, "quick", None)


# ---------------------------------------------------------------- the cloning model's card follows the engine
def test_voicestudio_card_does_not_claim_a_model_it_may_not_use():
    from c2p.cards import clone_card
    assert "VoiceStudio" in clone_card("voicestudio", None)["name"]
    assert clone_card("voicestudio", "omnivoice")["personal_only"]
    assert clone_card("voicebox", None)["name"] == "Qwen3-TTS 1.7B"


# ---------------------------------------------------------------- training runner robustness
class FakeEngine:
    """Stands in for the pvb.py process: runs for `polls` polls, then exits with `code`."""
    def __init__(self, polls=3, code=0):
        self.left, self.returncode, self.pid = polls, None, 999999
    def poll(self):
        self.left -= 1
        if self.left <= 0:
            self.returncode = self.returncode if self.returncode is not None else 0
            return self.returncode
        return None


@pytest.fixture
def own_job(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    monkeypatch.setattr(pipeline, "POLL_S", 0.0)
    j = jobs.create()["id"]
    (jobs.path(j) / "train").mkdir()
    jobs.update(j, mode="own", acknowledged=True, dataset={"clips": 60},
                train={"status": "training", "tier": "quick"})
    return j


def test_a_progress_read_error_does_not_stop_training(own_job, monkeypatch):
    d = jobs.path(own_job)
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda cmd, **kw: FakeEngine(polls=3))
    def broken(*a, **k):
        raise ValueError("Expecting value: line 1 column 1 (half-written progress.json)")
    monkeypatch.setattr(pipeline, "_progress", broken)
    pipeline._train_direct(own_job, "quick", d)
    assert (d / "train" / "trained.json").exists()


def test_half_written_progress_file_is_skipped(own_job):
    d = jobs.path(own_job)
    (d / "train" / "progress.json").write_text('{"stage": "train')
    pipeline._progress(own_job, d / "train")  # must not raise


def test_pause_during_export_keeps_the_finished_export(own_job, monkeypatch):
    d = jobs.path(own_job)
    (d / pipeline.CANCEL_FLAG).write_text("1")  # Pause pressed while the engine was exporting
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda cmd, **kw: FakeEngine(polls=1, code=0))
    pipeline._train_direct(own_job, "quick", d)
    assert (d / "train" / "trained.json").exists()


def test_a_restart_waits_for_the_trainer_still_running_from_before(own_job, monkeypatch):
    """The engine runs in its own session, so it outlives an app restart: wait for it, never start a second one."""
    d = jobs.path(own_job)
    (d / "train" / "engine.pid").write_text("4242")
    alive, events = iter([True, True, False]), []
    monkeypatch.setattr(pipeline, "_engine_alive", lambda pid: events.append(f"alive {pid}?") or next(alive))
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda cmd, **kw: events.append("start") or FakeEngine(polls=1))
    pipeline._train_direct(own_job, "quick", d)
    assert events == ["alive 4242?"] * 3 + ["start"]


def test_a_recycled_pid_is_not_mistaken_for_the_engine():
    assert not pipeline._engine_alive(os.getpid())  # this test process is not pvb.py


def test_model_card_names_the_model_that_cloned_the_voice(own_job, monkeypatch):
    seen = {}
    monkeypatch.setattr(pipeline.trainer, "build_command", lambda *a, **k: seen.update(k) or ["x"])
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda cmd, **kw: FakeEngine(polls=1))
    monkeypatch.setenv("C2P_CLONE_MODEL", "qwen-tts-1.7B")  # the setting says one thing...
    from c2p.cards import card_for
    jobs.update(own_job, mode="clone", clone_model=card_for("omnivoice"))  # ...the preview was made with another
    pipeline._train_direct(own_job, "quick", jobs.path(own_job))
    assert "OmniVoice" in seen["source"] and "Noncommercial use only" in seen["data_license"]


def test_the_engine_pid_is_recorded_and_cleared(own_job, monkeypatch):
    d = jobs.path(own_job)
    seen = []
    def popen(cmd, **kw):
        p = FakeEngine(polls=2)
        seen.append((d / "train" / "engine.pid").exists())
        return p
    monkeypatch.setattr(pipeline.subprocess, "Popen", popen)
    orig_poll = FakeEngine.poll
    def poll(self):
        seen.append((d / "train" / "engine.pid").read_text() if (d / "train" / "engine.pid").exists() else None)
        return orig_poll(self)
    monkeypatch.setattr(FakeEngine, "poll", poll)
    pipeline._train_direct(own_job, "quick", d)
    assert "999999" in seen
    assert not (d / "train" / "engine.pid").exists()


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_stop_reaches_the_engines_child_processes(tmp_path):
    """pvb.py starts train_auto.py, which starts data-loader workers: a forced stop must reach all of them."""
    pidfile = tmp_path / "child.pid"
    script = ("import subprocess, sys, time; "
              f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)']); "
              f"open({str(pidfile)!r}, 'w').write(str(c.pid)); time.sleep(300)")
    p = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text():
            break
        time.sleep(0.05)
    child = int(pidfile.read_text())
    pipeline.stop_process(p, grace=5)
    for _ in range(100):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail("the engine's child process survived the stop")


# ---------------------------------------------------------------- an engine installed with PVB_VENV keeps its device
def test_device_is_read_beside_the_engine_python(tmp_path, monkeypatch):
    import importlib
    from c2p import trainer
    venv = tmp_path / "custom-venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    (venv / "pvb-device.txt").write_text("cpu\n")
    monkeypatch.delenv("C2P_DEVICE", raising=False)
    monkeypatch.setenv("C2P_PIPER_PY", str(venv / "bin" / "python"))
    monkeypatch.setenv("C2P_ENGINE_DIR", str(tmp_path / "engine-without-venv"))
    try:
        assert importlib.reload(trainer).DEVICE == "cpu"
    finally:
        monkeypatch.undo()
        importlib.reload(trainer)


# ---------------------------------------------------------------- setup regression tests
def test_a_restart_during_a_preview_does_not_block_other_voices(client):
    """A preview left "running" by a restart used to block every other voice's training for good."""
    c, app_mod, submitted = client
    stuck = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    jobs.update(stuck, preview={"status": "running", "step": "Cloning sentence 2 of 3"})
    app_mod.resume_training()
    assert jobs.load(stuck)["preview"]["status"] not in ("queued", "running")
    assert "restarted" in jobs.load(stuck)["preview"].get("message", "")
    j = _finished_own_job(c)
    jobs.update(j, train=None, approved=True)
    assert c.post(f"/api/jobs/{j}/train", json={"tier": app_mod.OFFERED_TIERS[0]}).status_code == 200


@pytest.mark.parametrize("state", [{"preview": {"status": "running"}}, {"split": {"status": "running"}}])
def test_a_voice_is_not_deleted_while_its_preview_or_recording_is_being_made(client, state):
    """The background work would keep writing into the deleted folder."""
    c, _, _ = client
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    jobs.update(j, **state)
    assert c.delete(f"/api/jobs/{j}").status_code == 409
    assert c.delete(f"/api/jobs/{j}/recordings").status_code == 409
    assert jobs.path(j).exists()


def test_start_training_saves_review_corrections_first():
    """Corrections typed into the review list were lost if Start training was pressed without Save. A browser
    check was run on 2026-12-21; this keeps the train button wired to the save."""
    from pathlib import Path
    js = (Path(__file__).resolve().parent.parent / "ui" / "app.js").read_text(encoding="utf-8")
    train = js[js.index('$("#train-btn").addEventListener'):]
    train = train[: train.index("});") + 3]
    assert "saveReview()" in train
