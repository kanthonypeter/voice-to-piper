"""install.sh writes voice-to-piper.env: the cloning model is named only where the installer knows it.

Found in the CPU sandbox (2026-12-19): `--clone voicestudio` wrote C2P_CLONE_MODEL=qwen-tts-1.7B, so the page's card
showed Qwen3-TTS's licence while VoiceStudio was cloning with OmniVoice (CC BY-NC weights). Voicebox's
default model is Qwen3-TTS 1.7B; VoiceStudio's is whatever the user selected in it, which the installer cannot see.
"""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

STAND_IN_ENGINE = """#!/bin/bash
# stands in for piper-voice-builder/install.sh: an "environment" whose python accepts every call
mkdir -p "$PVB_VENV/bin"
echo https://download.pytorch.org/whl/cpu > "$PVB_VENV/pvb-torch-index.txt"
echo cpu > "$PVB_VENV/pvb-device.txt"
: > "$PVB_VENV/pvb-constraints.txt"
printf '#!/bin/bash\\necho "[hf=$HF_HUB_VERBOSITY] $*" >> "$(dirname "$0")/../calls.log"\\ncase "$*" in *torch.__version__*) echo 2.10.0 ;; esac\\nexit 0\\n' > "$PVB_VENV/bin/python"
chmod +x "$PVB_VENV/bin/python"
echo "next_step=${PVB_NEXT_STEP:-unset}" > "$PVB_VENV/engine.log"
"""


def run_install(tmp_path, *args, home=None):
    (tmp_path / "piper-voice-builder").mkdir(exist_ok=True)
    shutil.copy(ROOT / "install.sh", tmp_path / "install.sh")
    engine = tmp_path / "piper-voice-builder" / "install.sh"
    engine.write_text(STAND_IN_ENGINE)
    engine.chmod(engine.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "HOME": str(home or tmp_path), "PVB_VENV": str(tmp_path / "venv")}
    return subprocess.run(["bash", str(tmp_path / "install.sh"), *args], env=env,
                          capture_output=True, text=True, timeout=60)


def install(tmp_path, clone, home=None):
    r = run_install(tmp_path, "--device", "cpu", "--clone", clone, home=home)
    assert r.returncode == 0, r.stdout + r.stderr
    return (tmp_path / "voice-to-piper.env").read_text()


@pytest.mark.skipif(os.name == "nt", reason="the installer is a shell script")
def test_voicestudio_settings_do_not_name_a_model(tmp_path):
    settings = install(tmp_path, "voicestudio")
    assert (tmp_path / "voice-to-piper.env").stat().st_mode & 0o077 == 0
    assert "C2P_ENGINE=voicestudio" in settings
    assert "\nC2P_CLONE_MODEL=" not in "\n" + settings, settings
    assert "C2P_CLONE_MODEL" in settings  # explained in a comment, so the user knows to set it


@pytest.mark.skipif(os.name == "nt", reason="the installer is a shell script")
def test_voicebox_settings_name_its_default_model(tmp_path):
    settings = install(tmp_path, "voicebox")
    assert "\nC2P_CLONE_MODEL=qwen-tts-1.7B\n" in "\n" + settings, settings


# ---------------------------------------------------------------- setup regression tests
needs_bash = pytest.mark.skipif(os.name == "nt", reason="the installer is a shell script")


@needs_bash
def test_the_speaker_check_model_is_downloaded_at_install(tmp_path):
    """Every finished voice is compared with its sample; the model used to come down on first use, so an offline
    computer failed after training."""
    install(tmp_path, "voicebox")
    assert "speaker._model()" in (tmp_path / "venv" / "calls.log").read_text()  # the app's own loader, same folder


@needs_bash
def test_a_home_folder_with_a_space_still_runs(tmp_path):
    home = tmp_path / "First Last"
    home.mkdir()
    install(tmp_path, "voicebox", home=home)
    r = subprocess.run(["bash", "-c", f'set -a; . "{tmp_path / "voice-to-piper.env"}"; echo "$C2P_DATA"'],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == f"{home}/.local/share/voice-to-piper", r.stdout + r.stderr


@needs_bash
def test_rerunning_with_another_cloning_app_says_the_settings_were_kept(tmp_path):
    install(tmp_path, "voicebox")
    r = run_install(tmp_path, "--device", "cpu", "--clone", "voicestudio")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "C2P_ENGINE=voicebox" in (tmp_path / "voice-to-piper.env").read_text()
    assert "voicebox" in r.stdout and "C2P_ENGINE" in r.stdout  # says what is kept and how to switch
    assert "voicestudio answers" not in r.stdout and "nothing answers at http://127.0.0.1:3900" not in r.stdout


@needs_bash
def test_help_shows_the_whole_header(tmp_path):
    r = run_install(tmp_path, "--help")
    assert r.returncode == 0 and "./run.sh" in r.stdout and r.stdout.rstrip().endswith("./run.sh."), r.stdout


@needs_bash
@pytest.mark.parametrize("args", [["--device"], ["--clone"], ["--clone", "other"]])
def test_bad_options_stop_before_anything_is_installed(tmp_path, args):
    r = run_install(tmp_path, *args)
    assert r.returncode != 0 and "unbound variable" not in r.stderr, r.stderr
    assert not (tmp_path / "venv").exists()  # the engine install never started


@needs_bash
def test_run_sh_passes_its_options_to_the_server(tmp_path):
    """The README's HTTPS tip (uvicorn's --ssl-keyfile/--ssl-certfile) needs them to reach uvicorn."""
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text('#!/bin/bash\necho "$*"\n')
    (venv / "bin" / "python").chmod(0o755)
    r = subprocess.run(["bash", str(ROOT / "run.sh"), "--ssl-keyfile", "k.pem"], capture_output=True, text=True,
                       env={**os.environ, "PVB_VENV": str(venv)}, timeout=30)
    assert "--ssl-keyfile k.pem" in r.stdout, r.stdout + r.stderr


# ---------------------------------------------------------------- clean install from scratch (2026-12-22)
@needs_bash
def test_the_engine_is_told_not_to_print_its_own_next_step(tmp_path):
    """The engine's "Installed. Next: pvb.py build" came before the app's own steps 2 to 4."""
    install(tmp_path, "voicebox")
    assert (tmp_path / "venv" / "engine.log").read_text().strip() == "next_step=0"


@needs_bash
def test_model_downloads_do_not_ask_for_a_hugging_face_token(tmp_path):
    """Hugging Face printed "Please set a HF_TOKEN" twice; no token is needed for these public models."""
    install(tmp_path, "voicebox")
    calls = (tmp_path / "venv" / "calls.log").read_text().splitlines()
    downloads = [c for c in calls if "WhisperModel" in c or "speaker._model()" in c]
    assert len(downloads) == 2 and all(c.startswith("[hf=error]") for c in downloads), downloads
