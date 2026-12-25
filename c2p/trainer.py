"""Training through piper-voice-builder (the engine in ../piper-voice-builder), run as a separate process.

The app hands the engine a dataset folder; `pvb.py build` checks it, plans and trains on the device chosen at install
(GPU or CPU), exports the .onnx on the CPU, smoke-tests it and writes MODEL_CARD.md. Pause: the app creates the
job's cancel.flag; the engine saves last.ckpt after the current batch and exits 3. Running the same build resumes.

Settings (environment):
  C2P_ENGINE_DIR   piper-voice-builder folder (default: the one in this repo)
  C2P_PIPER_PY     Python of the engine's environment (default: its .venv, else this Python)
  C2P_DEVICE       gpu | cpu | auto (default: what install.sh chose: pvb-device.txt beside the engine's Python)
  C2P_BASE_CKPT    checkpoint to fine-tune from (default: the engine's bases/ljspeech-medium)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ENGINE_DIR = Path(os.environ.get("C2P_ENGINE_DIR", Path(__file__).resolve().parent.parent / "piper-voice-builder"))
_venv_py = ENGINE_DIR / ".venv" / "bin" / "python"
PIPER_PY = os.environ.get("C2P_PIPER_PY") or (str(_venv_py) if _venv_py.exists() else sys.executable)
BASE_CKPT = os.environ.get("C2P_BASE_CKPT", "")


def _installed_device() -> str:
    f = Path(PIPER_PY).parent.parent / "pvb-device.txt"  # the venv install.sh made (PVB_VENV can move it)
    if f.exists():
        return "cpu" if f.read_text().strip() == "cpu" else "gpu"
    return "auto"


DEVICE = os.environ.get("C2P_DEVICE") or _installed_device()


def env() -> dict:
    return dict(os.environ)


def build_command(dataset: Path, out: Path, name: str, epochs: int | None = None, pause_file: Path | None = None,
                  progress: Path | None = None, source: str = "", data_license: str = "", consent: bool = False) -> list[str]:
    cmd = [PIPER_PY, str(ENGINE_DIR / "pvb.py"), "build", str(dataset), "--name", name, "--out", str(out),
           "--device", DEVICE]
    if BASE_CKPT:
        cmd += ["--base", BASE_CKPT]
    if epochs:
        cmd += ["--epochs", str(epochs)]
    if pause_file:
        cmd += ["--pause-file", str(pause_file)]
    if progress:
        cmd += ["--progress", str(progress)]
    if source:
        cmd += ["--source", source]
    if data_license:
        cmd += ["--data-license", data_license]
    if consent:
        cmd.append("--consent")
    return cmd


def synthesize(onnx: Path, text: str, out_wav: Path) -> Path:
    r = subprocess.run([PIPER_PY, "-m", "piper_tts", "-m", str(onnx), "-f", str(out_wav), "--", text],
                       env=env(), capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not out_wav.exists():
        raise RuntimeError("Piper synthesis failed: " + r.stderr[-500:])
    return out_wav
