"""The installer's output says only what the user needs (clean install from scratch, 2026-12-22).

Found: the voice-to-piper installer runs this one as its step 1 of 4, and this one ended with "Installed. Next:
... pvb.py build ..." before the app's own three steps had run; and Cython printed three "performance hint" blocks
while building Piper's alignment extension, which read like errors.
"""
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent / "install.sh").read_text(encoding="utf-8")


def test_the_next_step_line_is_only_for_a_standalone_install():
    lines = SRC.splitlines()
    i = next(n for n, l in enumerate(lines) if "Installed. Next:" in l)
    assert any("PVB_NEXT_STEP" in l for l in lines[max(0, i - 3):i + 1]), "\n".join(lines[i - 3:i + 1])


def test_cython_output_is_shown_only_when_the_build_fails():
    build = next(l for l in SRC.splitlines() if "cythonize" in l)
    assert "2>&1" in build and "stop" in build, build


def test_cloning_piper_does_not_print_gits_detached_head_advice():
    clone = next(l for l in SRC.splitlines() if "clone" in l and "$PIPER_REPO" in l)
    assert "advice.detachedHead=false" in clone, clone


def test_pipers_packaging_warnings_are_shown_only_when_its_install_fails():
    """Piper's own setup prints four 40-line setuptools "absent from the packages configuration" warnings."""
    line = next(l for l in SRC.splitlines() if '-e ".[train]"' in l)
    assert "2>&1" in line and "stop" in line, line
