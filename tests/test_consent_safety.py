"""Release hold on 35b05a6: work made for an older voice or tier must never be reused. Written before the fix (red),
then made to pass. (Its spoken-consent tests were removed on 2026-12-19 with the spoken check: see test_tick_box_consent.py.)"""
import importlib

from c2p import jobs, pipeline


# ---------------------------------------------------------------- 3. no reuse of another voice's clips or checkpoints
def test_clips_and_checkpoints_from_an_older_voice_are_set_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    d = jobs.path(j)
    (d / "dataset" / "wav").mkdir(parents=True)
    (d / "dataset" / "wav" / "s1.wav").write_bytes(b"old voice")
    (d / "train" / "lightning_logs" / "version_0" / "checkpoints").mkdir(parents=True)
    (d / "train" / "lightning_logs" / "version_0" / "checkpoints" / "last.ckpt").write_bytes(b"old")
    pipeline.stamp_work(j, voice_key="voice-A", tier="quick")
    pipeline.prepare_work(j, voice_key="voice-B", tier="quick")
    assert not (d / "dataset").exists() and not (d / "train").exists()
    kept = list((d / "old").glob("*/dataset/wav/s1.wav")) + list((d / "old").glob("*/train/**/last.ckpt"))
    assert len(kept) == 2, "older work is moved aside, never deleted"


def test_a_different_tier_does_not_resume_the_old_training(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    d = jobs.path(j)
    (d / "dataset" / "wav").mkdir(parents=True)
    (d / "dataset" / "wav" / "s1.wav").write_bytes(b"same voice")
    (d / "train").mkdir()
    (d / "train" / "last.ckpt").write_bytes(b"quick run")
    pipeline.stamp_work(j, voice_key="voice-A", tier="quick")
    pipeline.prepare_work(j, voice_key="voice-A", tier="standard")
    assert (d / "dataset" / "wav" / "s1.wav").exists(), "clips of the same voice are still valid"
    assert not (d / "train").exists()


def test_same_voice_and_tier_keeps_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    d = jobs.path(j)
    (d / "train").mkdir()
    (d / "train" / "last.ckpt").write_bytes(b"resume me")
    pipeline.stamp_work(j, voice_key="voice-A", tier="quick")
    pipeline.prepare_work(j, voice_key="voice-A", tier="quick")
    assert (d / "train" / "last.ckpt").exists()


# ---------------------------------------------------------------- 4. the documented relative data path works
def test_relative_data_path_is_made_absolute(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("C2P_DATA", "./data")
    try:
        importlib.reload(jobs)
        assert jobs.DATA.is_absolute() and jobs.DATA == tmp_path / "data" / "jobs"
    finally:
        monkeypatch.delenv("C2P_DATA")
        importlib.reload(jobs)
