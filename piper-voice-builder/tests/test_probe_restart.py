"""A speed probe stopped by Pause starts over on Resume.

Found on Google Colab (Tesla T4, 2026-12-19): Pause pressed while the auto-trainer was measuring the card; on Resume
each probe ran again into its old folder and Lightning refused to overwrite its config.yaml ("SaveConfigCallback
expected ... config.yaml to NOT exist"), so both probes failed and the build stopped with an error.
"""
import types

import train_auto as ta


def test_a_probe_runs_again_in_a_clean_folder(tmp_path, monkeypatch):
    cand = {"size": "medium", "precision": "32-true", "batch": 8, "pad": False, "workers": 0, "bucketing": True,
            "threads": None, "device": "gpu"}
    left = tmp_path / "probe" / "medium-32-true-b8-pad0"
    left.mkdir(parents=True)
    (left / "config.yaml").write_text("from the probe that Pause stopped\n")
    seen = {}

    def fake_run(cmd, env, stdout, stderr):
        seen["old config left"] = (left / "config.yaml").exists()
        return types.SimpleNamespace(returncode=1)

    monkeypatch.setattr(ta.subprocess, "run", fake_run)
    ta.run_child([], cand, tmp_path, 60)
    assert seen == {"old config left": False}
