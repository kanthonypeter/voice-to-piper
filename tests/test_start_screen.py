"""Step 4: the first screen (own recordings or clone), consent (the tick box) before any audio is stored, the cloning
model's card, a time estimate before recording, and no "best" tier on a CPU."""
import io
import json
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


def _dataset_zip(n=60, drop=None, top="myvoice/"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(top + "metadata.csv", "".join(f"c{i:03d}|Sentence number {i}.\n" for i in range(n)))
        for i in range(n):
            if i != drop:
                z.writestr(f"{top}wav/c{i:03d}.wav", _wav_bytes())
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from c2p import app as app_mod, speaker
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    monkeypatch.setattr(pipeline, "SPEED", tmp_path / "speed.json")
    monkeypatch.setattr(speaker, "embed", lambda wav, sr: np.ones(4))
    monkeypatch.setattr(speaker, "similarity", lambda a, b: 0.9)
    return TestClient(app_mod.app), app_mod


# ---------------------------------------------------------------- consent acknowledged before any audio is stored
def test_a_voice_cannot_be_started_without_the_acknowledgement(client):
    c, _ = client
    assert c.post("/api/jobs", json={"mode": "clone"}).status_code == 422
    assert c.post("/api/jobs", json={"mode": "clone", "acknowledged": False}).status_code == 422
    r = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True})
    assert r.status_code == 200 and r.json()["mode"] == "clone" and r.json()["acknowledged"]


def test_no_audio_is_stored_for_a_job_without_the_acknowledgement(client):
    c, _ = client
    j = jobs.create()["id"]  # e.g. made by an older version of the app
    r = c.post(f"/api/jobs/{j}/sample", files={"file": ("s.wav", _wav_bytes())})
    assert r.status_code == 409
    assert not (jobs.path(j) / "sample.wav").exists()


# ---------------------------------------------------------------- own recordings
def test_own_recordings_upload_builds_the_dataset_and_skips_the_preview(client, monkeypatch):
    c, app_mod = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    r = c.post(f"/api/jobs/{j}/dataset", files={"file": ("myvoice.zip", _dataset_zip())})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["dataset"]["clips"] == 60 and job["stage"] == "train" and job["approved"] is True
    d = jobs.path(j)
    assert len(list((d / "dataset" / "wav").glob("*.wav"))) == 60
    assert (d / "dataset" / "metadata.csv").read_text().count("\n") == 60
    assert (d / "sample.wav").exists(), "a sample is built from the recordings, for the similarity score"


def test_own_recordings_with_missing_clips_are_refused(client):
    c, _ = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    r = c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _dataset_zip(drop=5))})
    assert r.status_code == 422 and "c005" in r.text


def test_own_recordings_never_go_to_clone_preview(client, monkeypatch):
    c, app_mod = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    jobs.update(j, sample={"ok": True}, approved=True, stage="train")
    calls = []
    monkeypatch.setattr(app_mod.worker, "submit", lambda *args: calls.append(args))
    assert c.post(f"/api/jobs/{j}/preview").status_code == 409
    assert not calls and jobs.load(j)["approved"]


@pytest.mark.parametrize("state", [{"preview": {"status": "queued"}}, {"train": {"status": "training"}}])
def test_busy_voice_keeps_its_sample(client, state):
    c, _ = client
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    jobs.update(j, **state)
    sample = jobs.path(j) / "sample.wav"
    sample.write_bytes(b"original")
    assert c.post(f"/api/jobs/{j}/sample", files={"file": ("new.wav", _wav_bytes())}).status_code == 409
    assert sample.read_bytes() == b"original"


def test_bad_replacement_keeps_the_previous_sample(client, monkeypatch):
    from c2p import audio
    c, _ = client
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    sample = jobs.path(j) / "sample.wav"
    sample.write_bytes(b"original")

    def incomplete(src, dst):
        dst.write_bytes(b"partial")
        raise audio.AudioError("incomplete audio")

    monkeypatch.setattr(audio, "to_wav", incomplete)
    assert c.post(f"/api/jobs/{j}/sample", files={"file": ("new.wav", b"x")}).status_code == 422
    assert sample.read_bytes() == b"original"


def test_own_recordings_need_enough_clips(client):
    c, _ = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    r = c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _dataset_zip(n=10))})
    assert r.status_code == 422


def test_own_recordings_train_without_cloning(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    d = jobs.path(j)
    (d / "dataset" / "wav").mkdir(parents=True)
    (d / "dataset" / "metadata.csv").write_text("a|Hello.\n")
    jobs.update(j, mode="own", acknowledged=True, dataset={"clips": pipeline.MIN_CLIPS}, approved=True)

    class NoClone:
        def clone(self, *a): raise AssertionError("own recordings must not be cloned")
        speak = transcribe = clone

    trained = []
    monkeypatch.setattr(pipeline, "_train_direct", lambda job_id, tier, dd: trained.append(tier) or
                        (dd / "train" / "trained.json").write_text("{}"))
    monkeypatch.setattr(pipeline, "_finish", lambda *a: None)
    pipeline._run(j, "quick", NoClone())
    assert trained == ["quick"]


# ---------------------------------------------------------------- model card, tiers, estimate
def test_the_cloning_models_card_is_shown(client):
    c, _ = client
    card = c.get("/api/script").json()["clone_model"]
    for k in ("name", "licence", "personal_only", "gpu", "closeness"):
        assert k in card


def test_omnivoice_is_marked_personal_use_and_not_tested():
    from c2p.cards import card_for
    card = card_for("omnivoice")
    assert card["personal_only"] is True and card["closeness"] is None


def test_best_is_not_offered_on_a_cpu():
    from c2p.app import offered_tiers
    assert offered_tiers("cpu", None) == ["quick", "standard"]
    assert offered_tiers("gpu", None) == ["quick", "standard", "best"]
    assert offered_tiers("cpu", "test,quick,best") == ["test", "quick"]  # the site's setting, but never Best on a CPU


def test_estimate_uses_this_computers_measured_speed(client):
    c, app_mod = client
    rough = {t["id"]: t for t in c.get("/api/estimate").json()["tiers"]}
    assert rough["quick"]["train_seconds"] > 0 and rough["quick"]["clone_seconds"] > 0
    pipeline.SPEED.write_text(json.dumps({"clone_s_per_sentence": 10.0, "train_clips_per_s": 100.0}))
    est = c.get("/api/estimate").json()
    t = {t["id"]: t for t in est["tiers"]}
    assert est["measured"] is True
    assert t["quick"]["clone_seconds"] == 300 * 10
    assert t["quick"]["train_seconds"] >= est["setup_seconds"] + 300 * 446 / 100  # never less than setup + training
    assert t["standard"]["train_seconds"] > t["quick"]["train_seconds"]


def test_the_preview_time_comes_from_this_computers_speed(client):
    """Found in the CPU sandbox (2026-12-19): the page said the preview "takes a minute or two"; with OmniVoice on an
    8-core CPU it took 5.5 minutes (3 sentences at about 95 s each, plus setting up the voice)."""
    c, app_mod = client
    est = pipeline.estimate(["quick"], "cpu", {"s_per_sentence": {"gpu": 10.0, "cpu": 90.0}})
    assert 300 <= est["preview_seconds"] <= 420, est  # 3 x 90 s plus setup, not "a minute or two"
    gpu = pipeline.estimate(["quick"], "gpu", {"s_per_sentence": {"gpu": 10.0, "cpu": 90.0}})
    assert gpu["preview_seconds"] < 120
    pipeline.SPEED.write_text(json.dumps({"clone_s_per_sentence": 20.0}))
    assert c.get("/api/estimate").json()["preview_seconds"] == 3 * 20 + est["preview_setup_seconds"]
