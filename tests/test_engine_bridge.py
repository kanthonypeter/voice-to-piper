"""The app drives piper-voice-builder (pvb.py build) as a separate process: command, progress, pause, resume."""
import json
import sys
import threading
import time

import pytest

from c2p import jobs, pipeline, trainer


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()
    jobs.update(j["id"], engine_voice="v1", approved=True, stage="train", acknowledged=True,
                train={"status": "starting", "tier": "test", "step": "Starting"})
    (jobs.path(j["id"]) / "train").mkdir()
    return j["id"]


def test_command_runs_the_engine_with_device_pause_file_and_progress(job, monkeypatch):
    monkeypatch.setattr(trainer, "DEVICE", "cpu")
    monkeypatch.setattr(trainer, "BASE_CKPT", "/bases/lj.ckpt")
    d = jobs.path(job)
    cmd = trainer.build_command(d / "dataset", d / "train", "myvoice_abc123", epochs=2,
                                pause_file=d / "cancel.flag", progress=d / "train" / "progress.json",
                                source="cloned", data_license="Apache-2.0", consent=True)
    assert cmd[1].endswith("pvb.py") and cmd[2] == "build"
    flags = dict(zip(cmd[3:], cmd[4:]))
    assert flags["--device"] == "cpu" and flags["--epochs"] == "2" and flags["--base"] == "/bases/lj.ckpt"
    assert flags["--pause-file"].endswith("cancel.flag") and flags["--progress"].endswith("progress.json")
    assert "--consent" in cmd


def test_progress_file_drives_the_page(job):
    d = jobs.path(job)
    (d / "train" / "progress.json").write_text(json.dumps(
        {"stage": "training", "epoch": 3, "max_epochs": 10, "sec_per_epoch": 60.0}))
    pipeline._progress(job, d / "train")
    t = jobs.load(job)["train"]
    assert t["status"] == "training" and t["done"] == 3 and t["total"] == 10
    assert t["eta_seconds"] == 7 * 60


def _stand_in(script, monkeypatch):
    monkeypatch.setattr(trainer, "build_command", lambda *a, **k: [sys.executable, "-c", script, str(k["pause_file"])])
    monkeypatch.setattr(pipeline, "POLL_S", 0.1)


def test_pause_lets_the_engine_save_and_stop(job, monkeypatch):
    d = jobs.path(job)
    # Stand-in engine: trains until the pause file appears, then saves a checkpoint and exits 3 (paused).
    script = ("import sys, time, pathlib; f = pathlib.Path(sys.argv[1]); "
              "[time.sleep(0.1) for _ in range(600) if not f.exists()]; "
              f"pathlib.Path(r'{d / 'train' / 'last.ckpt'}').write_text('saved'); sys.exit(3)")
    _stand_in(script, monkeypatch)
    threading.Timer(1.0, pipeline.request_cancel, args=(job,)).start()
    with pytest.raises(pipeline.Cancelled):
        pipeline._train_direct(job, "test", d)
    assert (d / "train" / "last.ckpt").read_text() == "saved", "the engine saved before stopping"
    assert not (d / "train" / "trained.json").exists()


def test_pause_stops_an_engine_that_does_not_answer(job, monkeypatch):
    d = jobs.path(job)
    _stand_in("import time; time.sleep(120)", monkeypatch)
    monkeypatch.setattr(pipeline, "PAUSE_GRACE_S", 1.0)
    threading.Timer(0.5, pipeline.request_cancel, args=(job,)).start()
    started = time.time()
    with pytest.raises(pipeline.Cancelled):
        pipeline._train_direct(job, "test", d)
    assert time.time() - started < 40


def test_engine_finishing_marks_training_done(job, monkeypatch):
    d = jobs.path(job)
    _stand_in("import sys; sys.exit(0)", monkeypatch)
    pipeline._train_direct(job, "test", d)
    assert (d / "train" / "trained.json").exists()


def test_engine_failure_is_reported(job, monkeypatch):
    d = jobs.path(job)
    _stand_in("import sys; sys.exit(2)", monkeypatch)
    with pytest.raises(RuntimeError, match="exit 2"):
        pipeline._train_direct(job, "test", d)


def test_the_engines_explanation_reaches_the_page(job, monkeypatch):
    """A failure the engine explains (AUTO: error: ...) is shown as that explanation, not only an exit code."""
    d = jobs.path(job)
    _stand_in("import sys; print('AUTO: error: not enough shared memory; with Docker add --shm-size 2g'); "
              "print('the speed probe failed; see probe'); sys.exit(1)", monkeypatch)
    with pytest.raises(RuntimeError, match="not enough shared memory; with Docker add --shm-size 2g"):
        pipeline._train_direct(job, "test", d)


def test_tiers_leave_the_epoch_count_to_the_engine():
    from c2p.tiers import TIERS
    assert all(TIERS[t].get("epochs") is None for t in ("quick", "standard", "best"))
    assert TIERS["test"]["epochs"] == 2


def test_model_card_says_where_the_audio_came_from(job, monkeypatch):
    seen = {}
    monkeypatch.setattr(trainer, "build_command", lambda *a, **k: seen.update(k) or [sys.executable, "-c", "pass"])
    monkeypatch.setenv("C2P_CLONE_MODEL", "omnivoice")
    d = jobs.path(job)
    pipeline._train_direct(job, "test", d)
    assert "OmniVoice" in seen["source"] and "Noncommercial use only" in seen["data_license"] and seen["consent"]
    jobs.update(job, mode="own")
    (d / "train" / "trained.json").unlink()
    pipeline._train_direct(job, "test", d)
    assert seen["source"] == "the speaker's own recordings"


def test_voicestudio_that_is_not_running_is_named_voicestudio():
    """Found on Google Colab (2026-12-19): with VoiceStudio chosen and not started, the page said "Voicebox not
    reachable", because VoiceStudio without an API key reuses Voicebox's request code."""
    import socket
    from c2p.engines.voicestudio import VoiceStudioEngine
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    detail = VoiceStudioEngine(url=f"http://127.0.0.1:{port}", api_key=None, timeout=5).health()["detail"]
    assert detail.startswith("VoiceStudio not reachable"), detail
