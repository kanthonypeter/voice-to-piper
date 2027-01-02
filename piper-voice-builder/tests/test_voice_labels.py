"""The exported settings say which voice this is, the way Piper's stock voices do.

Piper's training config has no language, name or quality. Home Assistant groups voices by the language Piper reports,
and without one Piper falls back to the espeak voice ("en-us"), so a finished voice was missing from the English
(en_US) list (found 2027-01-02 with Home Assistant 2026.12.4 and wyoming-piper 2.5.7).
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import pvb  # noqa: E402

TRAINED = {"audio": {"sample_rate": 22050}, "espeak": {"voice": "en-us"}, "phoneme_id_map": {"ə": [59]}}


def exported(tmp_path, monkeypatch, file_name):
    def fake_export(cmd, **kw):
        (tmp_path / file_name).write_bytes(b"onnx")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(pvb.subprocess, "run", fake_export)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(TRAINED), encoding="utf-8")
    pvb.export(tmp_path / "last.ckpt", config, tmp_path / file_name)
    return json.loads((tmp_path / (file_name + ".json")).read_text(encoding="utf-8"))


def test_exported_settings_name_the_language_voice_and_quality(tmp_path, monkeypatch):
    cfg = exported(tmp_path, monkeypatch, "en_US-my_voice-medium.onnx")
    assert cfg["language"] == {"code": "en_US", "family": "en", "region": "US"}
    assert cfg["dataset"] == "my_voice"
    assert cfg["audio"] == {"sample_rate": 22050, "quality": "medium"}


def test_what_piper_needs_to_speak_is_unchanged(tmp_path, monkeypatch):
    cfg = exported(tmp_path, monkeypatch, "en_US-my_voice-low.onnx")
    assert cfg["espeak"] == TRAINED["espeak"] and cfg["phoneme_id_map"] == TRAINED["phoneme_id_map"]


def test_a_file_name_of_your_own_adds_no_guess_and_says_so(tmp_path, monkeypatch, capsys):
    assert exported(tmp_path, monkeypatch, "grandma.onnx") == TRAINED
    assert "name no language" in capsys.readouterr().out
