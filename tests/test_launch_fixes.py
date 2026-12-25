"""Launch-check findings (2026-12-22): with no cloning app running, the page picked Clone and the
user only learned it after recording, from a raw connection error; and every voice downloaded as "myvoice".
Written before the fixes (red)."""
from pathlib import Path

import pytest

from c2p import jobs, pipeline

UI = Path(__file__).resolve().parent.parent / "ui"


@pytest.fixture
def app(tmp_path, monkeypatch):
    from c2p import app as app_mod
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    return app_mod


# ---------------------------------------------------------------- no cloning app answering
def test_preview_says_plainly_that_no_cloning_app_is_answering(app, monkeypatch):
    j = jobs.create()["id"]
    jobs.update(j, mode="clone", acknowledged=True)
    (jobs.path(j) / "sample.wav").write_bytes(b"x")
    monkeypatch.setattr(app.engine, "health", lambda: {"ok": False, "detail": "VoiceStudio not reachable at http://127.0.0.1:3900"})
    cloned = []
    monkeypatch.setattr(app.engine, "clone", lambda *a: cloned.append(a) or "v")
    app._run_preview(j)
    p = jobs.load(j)["preview"]
    assert p["status"] == "error"
    assert p["message"].startswith("The cloning app is not answering")
    assert "own recordings" in p["message"] and "Connection refused" not in p["message"].split("Details:")[0]
    assert not cloned


# ---------------------------------------------------------------- release review, 2026-12-25 (written red first)
def test_an_odd_reply_from_the_cloning_app_never_leaves_the_preview_stuck(app, monkeypatch):
    """Both reviewers: health() outside the try left the preview "queued", blocking every other voice."""
    j = jobs.create()["id"]
    jobs.update(j, mode="clone", acknowledged=True, preview={"status": "queued"})
    (jobs.path(j) / "sample.wav").write_bytes(b"x")

    def boom():
        raise ValueError("not JSON")
    monkeypatch.setattr(app.engine, "health", boom)
    app._run_preview(j)
    assert jobs.load(j)["preview"]["status"] == "error"


@pytest.mark.parametrize("cls", ["VoiceboxEngine", "VoiceStudioEngine"])
@pytest.mark.parametrize("reply", [b"<html>a web page</html>", b"[1, 2]"])
def test_health_reports_an_odd_reply_instead_of_raising(cls, reply, monkeypatch):
    from c2p.engines import voicebox, voicestudio
    eng = {"VoiceboxEngine": voicebox.VoiceboxEngine, "VoiceStudioEngine": voicestudio.VoiceStudioEngine}[cls]()
    seen = {}

    def fake_req(method, path, body=None, ctype=None, timeout=None):
        seen["timeout"] = timeout
        return reply
    monkeypatch.setattr(eng, "_req", fake_req)
    h = eng.health()
    assert h["ok"] is False and h["detail"]
    assert seen["timeout"] and seen["timeout"] <= 10  # not the 900 s generation timeout


def test_deleting_recordings_says_when_the_cloning_app_kept_its_copy(app, monkeypatch):
    """Spec review: forget() swallowed every error, so the 'its copy is still there' warning never showed."""
    from fastapi.testclient import TestClient
    from c2p.engines.voicebox import VoiceboxEngine
    monkeypatch.setattr(app, "engine", VoiceboxEngine(url="http://127.0.0.1:9", timeout=2))  # nothing listens
    j = jobs.create()["id"]
    jobs.update(j, mode="clone", acknowledged=True, engine_voice="profile-1", stage="train",
                train={"status": "done", "voice_name": "en_US-x-low"})
    r = TestClient(app.app).delete(f"/api/jobs/{j}/recordings")
    assert r.status_code == 200 and r.json()["engine_copy_left"] == "profile-1"


def test_forget_ignores_a_voice_the_cloning_app_no_longer_has(monkeypatch):
    import io
    import urllib.error
    from c2p.engines.voicebox import VoiceboxEngine
    eng = VoiceboxEngine()

    def gone(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))
    monkeypatch.setattr("urllib.request.urlopen", gone)
    eng.forget("profile-1")  # already gone: nothing left to delete


def test_the_name_is_fixed_when_start_is_pressed(app, monkeypatch):
    """Spec review: in clone mode the engine starts hours after Start, so a rename meanwhile changed the file name."""
    from fastapi.testclient import TestClient
    monkeypatch.setattr(app.train_worker, "submit", lambda *a: None)
    c = TestClient(app.app)
    j = jobs.create()["id"]
    jobs.update(j, mode="clone", acknowledged=True, approved=True, name="Mom", stage="train")
    assert c.post(f"/api/jobs/{j}/train", json={"tier": "quick"}).status_code == 200
    assert jobs.load(j)["piper_name"] == "mom"
    c.post(f"/api/jobs/{j}/name", json={"name": "Mum"})
    (jobs.path(j) / "train").mkdir()
    assert _captured_name(j, monkeypatch) == "mom"


def test_new_voice_goes_back_to_the_default_choice():
    """Both reviewers: after New voice, Clone stayed selected with no cloning app answering."""
    js = (UI / "app.js").read_text(encoding="utf-8")
    new = js[js.index('$("#new-btn").addEventListener'):]
    new = new[: new.index("});")]
    assert "defaultMode()" in new
    fn = js[js.index("function defaultMode("):]
    fn = fn[: fn.index("\n}\n")]
    assert "cloneDown" in fn


def test_page_picks_own_recordings_when_no_cloning_app_answers():
    js = (UI / "app.js").read_text(encoding="utf-8")
    health = js[js.index('api("/api/health")'):]
    health = health[: health.index(".catch(")]
    assert "cloneOffline(" in health
    fn = js[js.index("function cloneOffline("):]
    fn = fn[: fn.index("\n}\n")]
    assert "cloneDown = true" in fn and "#clone-offline" in fn
    assert "if (!job) defaultMode()" in fn  # a voice already open keeps how it was made
    dm = js[js.index("function defaultMode("):]
    dm = dm[: dm.index("\n}\n")]
    assert '"own"' in dm and "checked = true" in dm


def test_page_has_a_warning_for_the_clone_choice():
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert 'id="clone-offline"' in html
    block = html[html.index('id="clone-offline"'):]
    block = block[: block.index("</")]
    assert "hidden" in block


# ---------------------------------------------------------------- the download is named after the voice
@pytest.mark.parametrize("name, expected", [
    ("Launch check", "launch_check"),
    ("Grandpa's Voice!", "grandpa_s_voice"),
    ("Zoë", "zoe"),
    ("  My   voice  ", "my_voice"),
    ("x" * 80, "x" * 32),
])
def test_piper_name_comes_from_the_voice_name(name, expected):
    assert pipeline.piper_name(name, "abc123def") == expected


def test_piper_name_falls_back_when_nothing_is_left():
    assert pipeline.piper_name("日本語", "abc123def") == "myvoice_abc123"
    assert pipeline.piper_name("", "abc123def") == "myvoice_abc123"


class _Stop(Exception):
    pass


def _captured_name(j, monkeypatch):
    seen = {}

    def fake_build(dataset, train, name, **kw):
        seen["name"] = name
        raise _Stop

    from c2p import trainer
    monkeypatch.setattr(trainer, "build_command", fake_build)
    with pytest.raises(_Stop):
        pipeline._train_direct(j, "quick", jobs.path(j))
    return seen["name"]


def test_training_uses_the_voice_name_and_keeps_it(app, monkeypatch):
    j = jobs.create()["id"]
    jobs.update(j, mode="own", acknowledged=True, name="Launch check")
    (jobs.path(j) / "train").mkdir()
    assert _captured_name(j, monkeypatch) == "launch_check"
    jobs.update(j, name="Renamed later")  # a rename must not change the file name of a training that started
    assert _captured_name(j, monkeypatch) == "launch_check"


def test_a_training_started_before_the_fix_keeps_its_old_name(app, monkeypatch):
    j = jobs.create()["id"]
    jobs.update(j, mode="own", acknowledged=True, name="Launch check")
    (jobs.path(j) / "train").mkdir()
    (jobs.path(j) / "train" / "train.log").write_text("epoch 3\n")  # the engine already ran under the old name
    assert _captured_name(j, monkeypatch) == "myvoice_" + j[:6]
