"""The check starts the real training command, not only the imports.

On 2026-12-31 jsonargparse 5.0 removed a method Lightning 2.6.6 calls. Fresh installs passed the check, then every
training stopped at once with an AttributeError.
"""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("piper_tts.train")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import pvb  # noqa: E402


def test_the_installed_packages_can_start_training(capsys):
    pvb.check("cpu")
    line = next(x for x in capsys.readouterr().out.splitlines() if "training command" in x)
    assert " ok " in line, line


def test_a_training_command_that_cannot_start_fails_the_check(monkeypatch, capsys):
    real = subprocess.run

    def broken(cmd, **kw):
        if pvb.START_TRAINER in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "Traceback\nAttributeError: no add_instantiator")
        return real(cmd, **kw)
    monkeypatch.setattr(pvb.subprocess, "run", broken)
    ok, _ = pvb.check("cpu")
    assert not ok and "AttributeError: no add_instantiator" in capsys.readouterr().out
