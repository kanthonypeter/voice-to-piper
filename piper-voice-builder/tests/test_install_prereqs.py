"""The installer's first step names every missing system package at once, before it creates anything.

Found in a fresh Ubuntu 24.04 container (2026-12-19): the installer stopped four times in turn (venv, headers,
C compiler) and then failed two minutes in because CMake, which builds Piper's espeak bridge, was never checked.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
NEEDED = ["bash", "dirname", "uname", "env"]  # what the script itself uses before the tool check


def run_with_only(tmp_path, tools, python=None):
    """Run install.sh with a PATH that holds only these programs (plus the shell basics, and `python` as python3)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in NEEDED + list(tools):
        real = os.path.realpath(sys.executable) if name == "python3" else shutil.which(name)
        if real:
            (bin_dir / name).symlink_to(real)
    if python:
        (bin_dir / "python3").symlink_to(python)
    env = {"PATH": str(bin_dir), "HOME": str(tmp_path), "PVB_VENV": str(tmp_path / "venv")}
    return subprocess.run([str(bin_dir / "bash"), str(HERE / "install.sh"), "--device", "cpu"], env=env,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(os.name == "nt", reason="the installer is a Linux/macOS shell script")
def test_missing_cmake_stops_before_anything_is_created(tmp_path):
    r = run_with_only(tmp_path, ["python3", "git", "cc", "make"])
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "cmake" in out.lower(), out
    assert "Creating the Python environment" not in out
    assert not (tmp_path / "venv").exists()


@pytest.mark.skipif(os.name == "nt", reason="the installer is a Linux/macOS shell script")
def test_all_missing_tools_are_named_in_one_stop(tmp_path):
    r = run_with_only(tmp_path, ["python3"])
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert out.count("STOPPED") == 1, out
    for tool in ("git", "cc", "make", "cmake"):
        assert "'%s'" % tool in out, (tool, out)
    assert "sudo apt install" in out and "cmake" in out.split("sudo apt install", 1)[1], out



@pytest.mark.skipif(os.name == "nt", reason="the installer is a Linux/macOS shell script")
def test_the_install_line_names_the_packages_for_this_python(tmp_path):
    """Found on Google Colab (2026-12-19): python3 is 3.13 without its venv module. The advice 'apt install
    python3-venv' installed Python 3.12's venv, which does not help; the package that does is python3.13-venv."""
    r = run_with_only(tmp_path, ["git", "cc", "make", "cmake"], python=python_313_without_venv_or_headers(tmp_path))
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    apt = out.split("sudo apt install", 1)[1].splitlines()[0]
    assert "python3.13-venv" in apt and "python3.13-dev" in apt, apt
    assert "python3-venv" not in apt and "python3-dev" not in apt, apt


def python_313_without_venv_or_headers(tmp_path):
    """A python3 that reports 3.13 and lacks venv/ensurepip and Python.h, as Colab's did (venv) on 2026-12-19."""
    fake = tmp_path / "python3.13"
    real = os.path.realpath(sys.executable)
    fake.write_text(f"""#!/bin/bash
if [ "$1" = "-c" ]; then
  case "$2" in *ensurepip*|*Python.h*) exit 1 ;; esac
  exec {real} -c 'import sys; sys.version_info = (3, 13, 18, "final", 0); c = sys.argv[1]; sys.argv = ["-c"]; exec(c)' "$2"
fi
exec {real} "$@"
""")
    fake.chmod(0o755)
    return fake
