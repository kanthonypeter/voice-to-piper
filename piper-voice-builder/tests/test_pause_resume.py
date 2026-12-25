"""End to end on real Piper training (slow: minutes on a CPU). Run with PVB_E2E=1 and the engine's .venv Python:

    PVB_E2E=1 PVB_DATA=~/datasets/slt100 .venv/bin/python -m pytest -q tests/test_pause_resume.py

Pause during training -> exit 3 with last.ckpt saved and progress "paused"; the same build again resumes and finishes
with the .onnx exported."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(os.environ.get("PVB_E2E") != "1", reason="set PVB_E2E=1 (trains for real)")


def build(out, pause, progress, epochs=3):
    return subprocess.Popen([sys.executable, str(HERE / "pvb.py"), "build", os.path.expanduser(os.environ["PVB_DATA"]),
                             "--name", "pausetest", "--device", "cpu", "--epochs", str(epochs), "--out", str(out),
                             "--pause-file", str(pause), "--progress", str(progress)],
                            stdout=open(out.parent / f"{out.name}.log", "a"), stderr=subprocess.STDOUT)


def test_pause_then_resume(tmp_path):
    out, pause, progress = tmp_path / "voice", tmp_path / "pause.flag", tmp_path / "progress.json"
    p = build(out, pause, progress)
    deadline = time.time() + 900
    while time.time() < deadline:  # wait until it is really training
        if progress.exists() and json.loads(progress.read_text()).get("stage") == "training":
            break
        assert p.poll() is None, "build ended before training started"
        time.sleep(1)
    time.sleep(8)  # a few batches in
    asked = time.time()
    pause.write_text("pause")
    assert p.wait(timeout=600) == 3, "a paused build exits 3"
    stopped_in = time.time() - asked
    assert json.loads(progress.read_text())["stage"] == "paused"
    ckpts = list(out.glob("train/lightning_logs/version_*/checkpoints/last.ckpt"))
    assert ckpts, "pausing saves last.ckpt"
    assert not list(out.glob("*.onnx")), "no export while paused"

    pause.unlink()
    p = build(out, pause, progress)
    assert p.wait(timeout=3600) == 0
    assert list(out.glob("*.onnx")) and json.loads(progress.read_text())["stage"] == "done"
    log = (out.parent / f"{out.name}.log").read_text(errors="replace")
    assert "resuming from" in log
    print(f"paused {stopped_in:.1f} s after the request")
