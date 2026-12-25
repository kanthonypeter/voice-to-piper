"""install.sh needs Python 3.11 or newer (pyproject's requires-python), and says so before installing anything.

Found after the 2026-12-19 sandbox runs: the engine's installer accepts 3.10, so the root installer would build the
whole environment on a Python the app was never tested on (3.10 also reached its end of life in October 2026).
"""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the installer is a shell script")

STAND_IN_ENGINE = """#!/bin/bash
touch "$PVB_VENV.engine-ran"
exit 1
"""


def fake_python(path, version):
    major, minor = version
    path.write_text(f"""#!/bin/bash
# stands in for a Python {major}.{minor}
case "$*" in
  -V|--version) echo "Python {major}.{minor}.12" ;;
  *) exec python3 - "$@" <<'EOF'
import sys
sys.version_info = ({major}, {minor}, 12, "final", 0)
code = sys.argv[sys.argv.index("-c") + 1] if "-c" in sys.argv else ""
exec(code)
EOF
  ;;
esac
""")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def run_install(tmp_path, env_extra):
    (tmp_path / "piper-voice-builder").mkdir()
    shutil.copy(ROOT / "install.sh", tmp_path / "install.sh")
    engine = tmp_path / "piper-voice-builder" / "install.sh"
    engine.write_text(STAND_IN_ENGINE)
    engine.chmod(engine.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "HOME": str(tmp_path), "PVB_VENV": str(tmp_path / "venv"), **env_extra}
    return subprocess.run(["bash", str(tmp_path / "install.sh"), "--device", "cpu", "--clone", "voicebox"], env=env,
                          capture_output=True, text=True, timeout=60)


def test_python_310_stops_before_the_engine_installs(tmp_path):
    r = run_install(tmp_path, {"PYTHON": str(fake_python(tmp_path / "python3.10", (3, 10)))})
    assert r.returncode != 0
    assert "3.11" in r.stderr and "PYTHON=" in r.stderr, r.stdout + r.stderr
    assert not (tmp_path / "venv.engine-ran").exists(), "the engine installer ran on Python 3.10"


def test_missing_python_is_named(tmp_path):
    r = run_install(tmp_path, {"PYTHON": str(tmp_path / "no-such-python")})
    assert r.returncode != 0
    assert "no-such-python" in r.stderr and "not found" in r.stderr, r.stdout + r.stderr
    assert not (tmp_path / "venv.engine-ran").exists()


def test_python_312_reaches_the_engine(tmp_path):
    r = run_install(tmp_path, {"PYTHON": str(fake_python(tmp_path / "python3.12", (3, 12)))})
    assert (tmp_path / "venv.engine-ran").exists(), r.stdout + r.stderr
