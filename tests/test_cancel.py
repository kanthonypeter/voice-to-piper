"""Cancel during training: the pipeline stops at the next safe point, keeps its work, and stops the trainer."""
import sys
import threading
import time

import pytest

from c2p import jobs, pipeline, trainer


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()
    jobs.update(j["id"], engine_voice="v1", approved=True, stage="train",
                train={"status": "starting", "tier": "test", "step": "Starting"})
    return j["id"]


class SlowEngine:
    """Speaks one sentence per call; the test presses Cancel after the third."""

    def __init__(self, job_id, cancel_after=3):
        self.job_id, self.cancel_after, self.spoken = job_id, cancel_after, 0

    def speak(self, voice, text, out):
        out.write_bytes(b"RIFF")  # the clip itself is not read before filtering
        self.spoken += 1
        if self.spoken == self.cancel_after:
            pipeline.request_cancel(self.job_id)

    def transcribe(self, path):
        raise AssertionError("filtering must not start after Cancel")


def test_cancel_while_generating_keeps_clips(job):
    eng = SlowEngine(job)
    pipeline.run(job, "test", eng)
    t = jobs.load(job)["train"]
    assert t["status"] == "cancelled"
    assert eng.spoken == 3  # stopped before the 4th sentence
    d = jobs.path(job)
    assert len(list((d / "dataset" / "wav").glob("*.wav"))) == 3  # kept for "Start again"
    assert not (d / pipeline.CANCEL_FLAG).exists()
    assert jobs.load(job)["stage"] == "train"


def test_progress_update_after_cancel_raises(job):
    pipeline.request_cancel(job)
    assert jobs.load(job)["train"]["status"] == "cancelling"
    with pytest.raises(pipeline.Cancelled):
        pipeline._set(job, status="generating", done=4)
    assert jobs.load(job)["train"]["status"] == "cancelling"  # not overwritten


def test_start_again_after_cancel(job):
    pipeline.request_cancel(job)
    pipeline.finish_cancel(job)
    assert jobs.load(job)["train"]["status"] == "cancelled"
    assert "cancelled" not in pipeline.ACTIVE and "cancelling" in pipeline.ACTIVE
