"""Step 5: one zip with everything needed to use the voice, and a button that deletes the recordings but keeps it."""
import io
import zipfile

import pytest

from c2p import jobs


@pytest.fixture
def done_job(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from c2p import app as app_mod
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    d = jobs.path(j)
    name = "en_US-myvoice_abc123-low"
    (d / "out").mkdir()
    for f in (f"{name}.onnx", f"{name}.onnx.json", "MODEL_CARD.md", "README.txt", "sample-1.wav", "sample-2.wav"):
        (d / "out" / f).write_bytes(b"x")
    for f in ("sample.wav", "reference.wav", "consent.wav", "preview-1.wav"):
        (d / f).write_bytes(b"voice")
    (d / "dataset" / "wav").mkdir(parents=True)
    (d / "dataset" / "wav" / "a.wav").write_bytes(b"voice")
    (d / "train").mkdir()
    (d / "train" / "last.ckpt").write_bytes(b"model")
    (d / "old" / "20261218").mkdir(parents=True)
    jobs.update(j, acknowledged=True, engine_voice="v1",
                train={"status": "done", "voice_name": name, "files": ["sample-1.wav", "sample-2.wav"]})
    forgotten = []
    monkeypatch.setattr(app_mod.engine, "forget", forgotten.append)
    return TestClient(app_mod.app), j, name, forgotten


def test_download_has_the_voice_its_card_and_a_test_sentence(done_job):
    c, j, name, _ = done_job
    r = c.get(f"/api/jobs/{j}/download")
    assert r.status_code == 200
    files = set(zipfile.ZipFile(io.BytesIO(r.content)).namelist())
    assert files == {f"{name}/{f}" for f in (f"{name}.onnx", f"{name}.onnx.json", "MODEL_CARD.md", "README.txt",
                                              "test-sentence.wav")}


def test_delete_recordings_keeps_the_finished_voice(done_job):
    c, j, name, forgotten = done_job
    r = c.delete(f"/api/jobs/{j}/recordings")
    assert r.status_code == 200, r.text
    d = jobs.path(j)
    for gone in ("sample.wav", "reference.wav", "consent.wav", "preview-1.wav", "dataset", "train", "old"):
        assert not (d / gone).exists(), gone
    assert (d / "out" / f"{name}.onnx").exists()
    assert forgotten == ["v1"], "the cloning engine's copy of the voice is removed too"
    job = r.json()
    assert job["recordings_deleted"] and job["engine_voice"] is None
    assert c.get(f"/api/jobs/{j}/download").status_code == 200


def test_recordings_cannot_be_deleted_while_training(done_job):
    c, j, _, _ = done_job
    jobs.update(j, train={"status": "training"})
    assert c.delete(f"/api/jobs/{j}/recordings").status_code == 409
    assert (jobs.path(j) / "sample.wav").exists()


def test_delete_recordings_clears_transcripts_and_partial_imports(done_job):
    c, j, _, _ = done_job
    d = jobs.path(j)
    (d / "dataset.new").mkdir()
    (d / "dataset.new" / "clip.wav").write_bytes(b"partial")
    jobs.update(j, sample_transcript="private sample", split={"status": "done", "file": "private name.mp3"})
    assert c.delete(f"/api/jobs/{j}/recordings").status_code == 200
    assert not (d / "dataset.new").exists()
    assert "private" not in (d / "job.json").read_text()
    assert c.get(f"/api/jobs/{j}/download").status_code == 200


def test_delete_voice_retries_outstanding_profile_removal(done_job, monkeypatch):
    from c2p import app as app_mod
    from c2p.engines.base import EngineError
    c, j, _, forgotten = done_job

    def offline(voice):
        raise EngineError("offline")

    monkeypatch.setattr(app_mod.engine, "forget", offline)
    assert c.delete(f"/api/jobs/{j}/recordings").json()["engine_copy_left"] == "v1"
    monkeypatch.setattr(app_mod.engine, "forget", forgotten.append)
    assert c.delete(f"/api/jobs/{j}").json()["engine_copy_left"] is None
    assert forgotten == ["v1"]
