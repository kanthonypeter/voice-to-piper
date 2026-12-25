"""Projects require an acknowledgement before audio upload, preview or training."""
import io
import wave
import zipfile

import numpy as np
import pytest

from c2p import jobs, pipeline


def _wav_bytes(seconds=6.0, sr=22050, f=220):
    t = np.arange(int(seconds * sr)) / sr
    pcm = (0.2 * np.sin(2 * np.pi * f * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _dataset_zip(n=60):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("metadata.csv", "".join(f"c{i:03d}|Sentence number {i}.\n" for i in range(n)))
        for i in range(n):
            z.writestr(f"wav/c{i:03d}.wav", _wav_bytes(1.5))
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from c2p import app as app_mod, audio, speaker
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    monkeypatch.setattr(pipeline, "SPEED", tmp_path / "speed.json")
    monkeypatch.setattr(speaker, "embed", lambda wav, sr: np.ones(4))
    monkeypatch.setattr(speaker, "similarity", lambda a, b: 0.9)
    monkeypatch.setattr(audio, "check_quality", lambda wav, sr: type("Q", (), {"to_dict": lambda s: {"ok": True}})())
    submitted = []
    monkeypatch.setattr(app_mod.worker, "submit", lambda *a: submitted.append(("preview", a)))
    monkeypatch.setattr(app_mod.train_worker, "submit", lambda *a: submitted.append(("train", a)))
    return TestClient(app_mod.app), app_mod, submitted


def test_clone_mode_goes_from_a_good_sample_straight_to_the_preview(client):
    c, _, submitted = client
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    job = c.post(f"/api/jobs/{j}/sample", files={"file": ("s.wav", _wav_bytes())}).json()
    assert job["stage"] == "preview"
    r = c.post(f"/api/jobs/{j}/preview")
    assert r.status_code == 200, r.text
    assert submitted and submitted[0][0] == "preview"


def test_own_recordings_can_train_right_after_the_upload(client):
    c, app_mod, submitted = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    job = c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _dataset_zip())}).json()
    assert job["stage"] == "train" and job["approved"] is True
    r = c.post(f"/api/jobs/{j}/train", json={"tier": app_mod.OFFERED_TIERS[0]})
    assert r.status_code == 200, r.text
    assert submitted and submitted[0][0] == "train"


def test_there_is_no_spoken_consent_step(client):
    c, _, _ = client
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    r = c.post(f"/api/jobs/{j}/consent", files={"file": ("c.wav", _wav_bytes())})
    assert r.status_code in (404, 405)


def test_own_recordings_keep_the_sample_made_from_their_clips(client):
    c, _, _ = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _dataset_zip())})
    before = (jobs.path(j) / "sample.wav").read_bytes()
    r = c.post(f"/api/jobs/{j}/sample", files={"file": ("s.wav", _wav_bytes(f=440))})
    assert r.status_code == 409
    assert (jobs.path(j) / "sample.wav").read_bytes() == before


def test_a_job_without_the_tick_cannot_preview_or_train(client):
    c, app_mod, submitted = client
    j = jobs.create()["id"]  # made by an older version of the app
    jobs.update(j, mode="clone", sample={"ok": True}, consent={"ok": True}, preview={"status": "done"}, approved=True)
    assert c.post(f"/api/jobs/{j}/preview").status_code == 409
    assert c.post(f"/api/jobs/{j}/train", json={"tier": app_mod.OFFERED_TIERS[0]}).status_code == 409
    assert not submitted


def test_the_model_card_records_the_tick(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    d = jobs.path(j)
    (d / "train").mkdir()
    jobs.update(j, mode="own", acknowledged=True, acknowledged_at=1.0, approved=True)
    seen = []

    class Done:
        returncode, pid = 0, 999999
        def poll(self): return 0

    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda cmd, **kw: seen.append(cmd) or Done())
    pipeline._train_direct(j, "quick", d)
    assert "--consent" in seen[0]
