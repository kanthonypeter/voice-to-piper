"""Every voice is a project: named, listed, and trained one at a time, the others waiting their turn."""
import time

import pytest

from c2p import jobs, pipeline


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from c2p import app as app_mod
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    submitted = []
    monkeypatch.setattr(app_mod.worker, "submit", lambda *a: submitted.append(("preview", a)))
    monkeypatch.setattr(app_mod.train_worker, "submit", lambda *a: submitted.append(("train", a)))
    return TestClient(app_mod.app), app_mod, submitted


def _ready(c, name):
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True, "name": name}).json()["id"]
    jobs.update(j, approved=True, dataset={"clips": 60})
    return j


def test_a_new_voice_has_a_name_and_is_listed(client):
    c, _, _ = client
    a = c.post("/api/jobs", json={"mode": "own", "acknowledged": True, "name": "  Grandma's voice  "}).json()
    b = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()
    assert a["name"] == "Grandma's voice" and b["name"].startswith("Voice ")
    listed = c.get("/api/jobs").json()["jobs"]
    assert [v["id"] for v in listed] == [b["id"], a["id"]]  # newest first
    assert {"name", "mode", "stage", "train", "created"} <= set(listed[0])


def test_names_are_kept_short(client):
    c, _, _ = client
    assert len(c.post("/api/jobs", json={"mode": "own", "acknowledged": True, "name": "x" * 500}).json()["name"]) == 60


def test_a_voice_can_be_renamed(client):
    c, _, _ = client
    j = _ready(c, "First")
    assert c.post(f"/api/jobs/{j}/name", json={"name": "Second"}).json()["name"] == "Second"
    assert c.post(f"/api/jobs/{j}/name", json={"name": "   "}).status_code == 422


def test_a_second_training_waits_its_turn(client):
    c, app_mod, submitted = client
    first, second = _ready(c, "First"), _ready(c, "Second")
    tier = app_mod.OFFERED_TIERS[0]
    assert c.post(f"/api/jobs/{first}/train", json={"tier": tier}).json()["train"]["status"] == "starting"
    jobs.update(first, train={"status": "training", "tier": tier})
    job = c.post(f"/api/jobs/{second}/train", json={"tier": tier}).json()
    assert job["train"]["status"] == "queued" and "wait" in job["train"]["step"].lower()
    assert [s[1][1] for s in submitted if s[0] == "train"] == [first, second]  # the one worker runs them in order
    listed = {v["id"]: v for v in c.get("/api/jobs").json()["jobs"]}
    assert listed[second]["place_in_line"] == 1


def test_a_waiting_voice_can_be_taken_out_of_line(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    jobs.update(j, mode="own", acknowledged=True, dataset={"clips": 60},
                train={"status": "queued", "tier": "quick", "queued_at": time.time()})
    pipeline.request_cancel(j)
    monkeypatch.setattr(pipeline, "_train_direct", lambda *a: pytest.fail("must not train"))
    pipeline.run(j, "quick", None)  # its turn comes: it stops at once
    assert jobs.load(j)["train"]["status"] == "cancelled"


def test_a_restart_resumes_the_running_voice_before_the_waiting_ones(client, monkeypatch):
    c, app_mod, submitted = client
    tier = app_mod.OFFERED_TIERS[0]
    waiting_long, running, waiting_short = _ready(c, "A"), _ready(c, "B"), _ready(c, "C")
    jobs.update(waiting_long, train={"status": "queued", "tier": tier, "queued_at": 100.0})
    jobs.update(waiting_short, train={"status": "queued", "tier": tier, "queued_at": 200.0})
    jobs.update(running, train={"status": "training", "tier": tier})
    app_mod.resume_training()
    assert [s[1][1] for s in submitted if s[0] == "train"] == [running, waiting_long, waiting_short]


def test_no_preview_while_a_voice_waits_to_train(client):
    c, _, _ = client
    waiting = _ready(c, "Waiting")
    jobs.update(waiting, train={"status": "queued", "tier": "quick", "queued_at": 1.0})
    j = c.post("/api/jobs", json={"mode": "clone", "acknowledged": True}).json()["id"]
    jobs.update(j, sample={"ok": True})
    assert c.post(f"/api/jobs/{j}/preview").status_code == 409


def test_cancel_on_a_waiting_voice_stops_it_at_once_and_its_turn_is_skipped(client, monkeypatch):
    c, _, _ = client
    j = _ready(c, "Waiting")
    jobs.update(j, train={"status": "queued", "tier": "quick", "queued_at": 1.0})
    assert c.post(f"/api/jobs/{j}/cancel").json()["train"]["status"] == "cancelled"
    monkeypatch.setattr(pipeline, "_train_direct", lambda *a: pytest.fail("must not train"))
    pipeline.run(j, "quick", None)  # the worker reaches its old place in line
    assert jobs.load(j)["train"]["status"] == "cancelled"


def test_voices_made_before_names_are_labelled_by_date(client):
    c, _, _ = client
    j = jobs.create()["id"]
    jobs.update(j, created=1797694768.0)
    assert c.get("/api/jobs").json()["jobs"][0]["name"].startswith("Voice from ")
