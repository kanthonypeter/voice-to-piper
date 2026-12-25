"""Findings from the B70 own-recordings run (2026-12-20). Written red first.

1. The page promised "at most 16 min" for 51 clips (4.6 min of speech); training took about 35. The engine sizes the
   schedule from the length of the clips (75 vocoder passes), so the time follows minutes of speech, not clip count.
2. The person had one long mp3, not a .zip of clips: the app should cut it into sentences itself (bundled Whisper).
3. About 12 of 51 transcripts had words Whisper was unsure of; they went into training unchecked. The page should
   list those clips to listen to and correct (or leave out) before training.
"""
import io
import json
import wave
import zipfile

import numpy as np
import pytest

from c2p import jobs, pipeline, split

CARD = {"s_per_sentence": {"gpu": 10.0, "cpu": 90.0}}
SR = 22050


# ---------------------------------------------------------------- 1. the time estimate
def test_own_recordings_estimate_follows_minutes_of_speech(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SPEED", tmp_path / "speed.json")
    pipeline.record_speed(train_clips_per_s=25.5)  # what the B70 run measured
    est = pipeline.estimate(["quick"], "gpu", CARD)
    secs = est["setup_seconds"] + est["train_seconds_per_speech_second"] * 276  # 4.6 minutes of speech
    assert 35 * 60 <= secs <= 1.5 * 35 * 60, secs  # "at most", and not wildly over


def test_cpu_estimate_uses_the_16khz_size(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SPEED", tmp_path / "speed.json")
    est = pipeline.estimate(["quick"], "cpu", CARD)
    # CPU trains at 16 kHz: 75 passes of 8192 samples per clip-second is 146.5 epochs per second of average clip
    assert est["train_seconds_per_speech_second"] == pytest.approx(75 * 16000 / 8192 / 2.0, rel=0.01)


# ---------------------------------------------------------------- 2. cutting a long recording
def _words(n=60, unsure_in=(6,), sentence_s=2.0, gap_s=0.5):
    """Whisper-style word timings for n sentences of four words, each sentence followed by a pause."""
    out, t = [], 0.3
    for i in range(n):
        for k in range(4):
            w = {"start": t, "end": t + sentence_s / 4, "word": f" w{i}x{k}" + ("." if k == 3 else ""),
                 "prob": 0.3 if (i in unsure_in and k == 1) else 0.95}
            out.append(w)
            t += sentence_s / 4
        t += gap_s
    return out


def test_sentences_become_clips_and_unsure_words_are_kept():
    clips = split.cut(split.group(_words()), total_s=200.0)
    assert len(clips) == 60
    assert clips[0]["text"] == "w0x0 w0x1 w0x2 w0x3."
    assert all(1.5 <= c["end"] - c["start"] <= 3.2 for c in clips)
    assert [c["unsure"] for c in clips][6] == ["w6x1"] and sum(bool(c["unsure"]) for c in clips) == 1


def test_no_clip_runs_past_eight_seconds():
    words = [{"start": i * 0.4, "end": i * 0.4 + 0.4, "word": f" w{i}", "prob": 0.9} for i in range(60)]  # 24 s, no pauses
    clips = split.cut(split.group(words), total_s=24.0)
    assert len(clips) >= 3 and all(c["end"] - c["start"] <= 8.5 for c in clips)


def _long_wav(path, n=60, sentence_s=2.0, gap_s=0.5):
    t = np.arange(int(sentence_s * SR)) / SR
    tone = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    parts = [np.zeros(int(0.3 * SR), np.float32)]
    for _ in range(n):
        parts += [tone, np.zeros(int(gap_s * SR), np.float32)]
    pcm = (np.concatenate(parts) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR), w.writeframes(pcm.tobytes())
    return path


def _whisper(clip_words=None):
    """A stand-in for Whisper: the whole recording gets _words(); each cut clip, checked on its own afterwards, gets its
    sentence's words (clip_words(i) overrides them)."""
    state = {"n": 0}

    def words(wav, sr, progress=None):
        if len(wav) / sr > 20:  # the whole recording
            state["n"] = 0
            if progress:
                progress(len(wav) / sr)
            return _words()
        i, state["n"] = state["n"], state["n"] + 1
        return (clip_words or (lambda i: None))(i) or _words()[4 * i:4 * i + 4]
    return words


_fake_words = _whisper()


def test_a_long_recording_becomes_a_dataset(tmp_path):
    src = _long_wav(tmp_path / "long.wav")
    seen = []
    info = pipeline.import_long_recording(tmp_path / "job", src, 50, _fake_words, lambda *a: seen.append(a))
    ds = tmp_path / "job" / "dataset"
    assert info["clips"] == 60 and info["source"] == "recording" and info["unsure"] == 1
    assert info["seconds"] == pytest.approx(60 * 2.0, abs=60 * 0.75)  # clips include a little of each pause
    assert len(list((ds / "wav").glob("*.wav"))) == 60
    rows = (ds / "metadata.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "rec_0001|w0x0 w0x1 w0x2 w0x3."
    assert [r["id"] for r in info["review"]] == ["rec_0007"] and info["review"][0]["unsure"] == ["w6x1"]
    assert (tmp_path / "job" / "sample.wav").exists() and seen


def test_too_short_a_recording_says_how_much_is_needed(tmp_path):
    src = _long_wav(tmp_path / "long.wav", n=10)
    with pytest.raises(pipeline.DatasetError, match="at least 50"):
        pipeline.import_long_recording(tmp_path / "job", src, 50, lambda w, s, p=None: _words(n=10))
    assert not (tmp_path / "job" / "dataset").exists()


# ---------------------------------------------------------------- 2+3. through the website
@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from c2p import app as app_mod, asr, speaker
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    monkeypatch.setattr(pipeline, "SPEED", tmp_path / "speed.json")
    monkeypatch.setattr(speaker, "embed", lambda wav, sr: np.ones(4))
    monkeypatch.setattr(speaker, "similarity", lambda a, b: 0.9)
    monkeypatch.setattr(asr, "words", _fake_words)
    submitted = []
    monkeypatch.setattr(app_mod.worker, "submit", lambda *a: submitted.append(a))
    monkeypatch.setattr(app_mod.train_worker, "submit", lambda *a: None)
    return TestClient(app_mod.app), submitted


def _split_job(c, submitted, tmp_path):
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    data = _long_wav(tmp_path / "upload.wav").read_bytes()
    r = c.post(f"/api/jobs/{j}/dataset", files={"file": ("reading.wav", data)})
    assert r.status_code == 200, r.text
    assert r.json()["split"]["status"] == "running" and r.json().get("approved") is not True
    assert c.post(f"/api/jobs/{j}/train", json={"tier": "quick"}).status_code == 409  # not while it is being cut
    fn, *args = submitted.pop()
    fn(*args)  # the background step
    return j


def test_uploading_one_long_recording_cuts_it_into_clips(client, tmp_path):
    c, submitted = client
    j = _split_job(c, submitted, tmp_path)
    job = c.get(f"/api/jobs/{j}").json()
    assert job["split"]["status"] == "done", job["split"]
    assert job["dataset"]["clips"] == 60 and job["approved"] is True and job["stage"] == "train"
    assert [r["id"] for r in job["review"]] == ["rec_0007"]
    assert not list(jobs.path(j).glob("recording*")), "the full upload is not kept once it is cut"
    assert c.get(f"/api/jobs/{j}/clips/rec_0007").status_code == 200  # the page plays clips under review
    assert c.get(f"/api/jobs/{j}/clips/rec_0001").status_code == 404  # only those


def test_corrections_rewrite_the_transcript_and_can_leave_a_clip_out(client, tmp_path):
    c, submitted = client
    j = _split_job(c, submitted, tmp_path)
    r = c.post(f"/api/jobs/{j}/transcripts", json={"texts": {"rec_0007": "Corrected words here."}})
    assert r.status_code == 200, r.text
    meta = (jobs.path(j) / "dataset" / "metadata.csv").read_text(encoding="utf-8")
    assert "rec_0007|Corrected words here.\n" in meta
    assert r.json()["review"][0]["checked"] is True
    r = c.post(f"/api/jobs/{j}/transcripts", json={"texts": {"rec_0007": ""}})  # empty: leave the clip out
    assert r.status_code == 200 and r.json()["dataset"]["clips"] == 59
    assert "rec_0007|" not in (jobs.path(j) / "dataset" / "metadata.csv").read_text(encoding="utf-8")
    assert not (jobs.path(j) / "dataset" / "wav" / "rec_0007.wav").exists()
    assert c.post(f"/api/jobs/{j}/transcripts", json={"texts": {"rec_0001": "x"}}).status_code == 422  # not listed


def test_corrections_are_refused_once_training_started(client, tmp_path):
    c, submitted = client
    j = _split_job(c, submitted, tmp_path)
    jobs.update(j, train={"status": "cancelled", "tier": "quick"})
    assert c.post(f"/api/jobs/{j}/transcripts", json={"texts": {"rec_0007": "x"}}).status_code == 409


def test_a_zip_still_imports_and_clears_an_old_review(client, tmp_path):
    from tests.test_review_fixes import _zip
    c, submitted = client
    j = _split_job(c, submitted, tmp_path)
    r = c.post(f"/api/jobs/{j}/dataset", files={"file": ("v.zip", _zip())})
    assert r.status_code == 200 and r.json()["dataset"]["clips"] == 60 and not r.json().get("review")
    assert not submitted  # a .zip needs no background step


def test_an_unreadable_recording_is_reported_on_the_page(client, tmp_path):
    c, submitted = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    c.post(f"/api/jobs/{j}/dataset", files={"file": ("x.mp3", b"this is not audio at all" * 100)})
    fn, *args = submitted.pop()
    fn(*args)
    job = c.get(f"/api/jobs/{j}").json()
    assert job["split"]["status"] == "error" and job["split"]["message"]
    assert not job.get("dataset") and job.get("approved") is not True


def test_a_restart_while_cutting_does_not_leave_the_page_spinning(client, tmp_path):
    """Self-review of ecb9b38: the cutting runs in a thread; after an app restart nothing finishes it, so the job said
    "running" forever and every new upload was refused ("still reading the last recording")."""
    from c2p import app as app_mod
    c, submitted = client
    j = c.post("/api/jobs", json={"mode": "own", "acknowledged": True}).json()["id"]
    c.post(f"/api/jobs/{j}/dataset", files={"file": ("reading.wav", _long_wav(tmp_path / "u.wav").read_bytes())})
    submitted.clear()  # the app stops before the background step runs
    app_mod.resume_training()  # what the next start runs
    job = c.get(f"/api/jobs/{j}").json()
    assert job["split"]["status"] == "error" and "upload" in job["split"]["message"]
    assert not list(jobs.path(j).glob("recording*"))
    r = c.post(f"/api/jobs/{j}/dataset", files={"file": ("reading.wav", _long_wav(tmp_path / "u.wav").read_bytes())})
    assert r.status_code == 200 and r.json()["split"]["status"] == "running"


# ---------------------------------------------------------------- owner's asks, 2026-12-21
def test_a_left_out_clip_can_be_put_back(client, tmp_path):
    """The page ticks "Leave out" per clip (and all at once); unticking and saving must bring the clip back."""
    c, submitted = client
    j = _split_job(c, submitted, tmp_path)
    assert c.post(f"/api/jobs/{j}/transcripts", json={"texts": {"rec_0007": ""}}).json()["dataset"]["clips"] == 59
    r = c.post(f"/api/jobs/{j}/transcripts", json={"texts": {"rec_0007": "Back in again."}})
    assert r.status_code == 200 and r.json()["dataset"]["clips"] == 60, r.text
    assert r.json()["review"][0]["left_out"] is False
    ds = jobs.path(j) / "dataset"
    assert "rec_0007|Back in again.\n" in (ds / "metadata.csv").read_text(encoding="utf-8")
    assert (ds / "wav" / "rec_0007.wav").exists() and not (ds / "left-out" / "rec_0007.wav").exists()


def test_leaving_out_too_many_says_how_many_would_be_left(client, tmp_path):
    c, submitted = client
    j = _split_job(c, submitted, tmp_path)
    with pytest.raises(pipeline.DatasetError, match="would leave 59 clips; at least 60 are needed"):
        pipeline.correct_transcripts(jobs.path(j), {"rec_0007": ""}, 60)


def test_the_sample_metadata_csv_imports_once_its_lines_are_recorded(client, tmp_path):
    """A template to download, fill in (record each line) and zip with the wav/ folder."""
    from tests.test_review_fixes import _wav_bytes
    c, _ = client
    r = c.get("/api/metadata-sample.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert 'filename="metadata.csv"' in r.headers["content-disposition"]
    lines = r.text.splitlines()
    assert len(lines) >= 50 and lines[0].startswith("clip_0001|")
    assert all(len(ln.split("|")) == 2 and ln.split("|")[1].strip() for ln in lines)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("metadata.csv", r.text)
        for ln in lines:
            z.writestr(f"wav/{ln.split('|')[0]}.wav", _wav_bytes())
    info = pipeline.import_recordings(tmp_path / "job", buf.getvalue(), 50)
    assert info["clips"] == len(lines)


def test_each_cut_clip_is_checked_again_on_its_own(tmp_path):
    """B70 run, 2026-12-21: Whisper on the whole recording missed ~3 s of words in rec_0029, so it trained with text
    that left them out. Each clip is now heard again on its own; one that says something else is listed for review
    with what was heard, and the progress says so."""
    src = _long_wav(tmp_path / "long.wav")
    extra = lambda i: [{"start": 0, "end": 1, "word": f" w{i}x{k}", "prob": 0.95} for k in range(4)] + \
        [{"start": 1, "end": 2, "word": " and some extra words here.", "prob": 0.95}] if i == 10 else None
    seen = []
    info = pipeline.import_long_recording(tmp_path / "job", src, 50, _whisper(extra), lambda *a: seen.append(a))
    review = {r["id"]: r for r in info["review"]}
    assert set(review) == {"rec_0007", "rec_0011"}
    assert review["rec_0011"]["heard"] == "w10x0 w10x1 w10x2 w10x3 and some extra words here."
    assert review["rec_0011"]["text"] == "w10x0 w10x1 w10x2 w10x3." and not review["rec_0011"]["unsure"]
    assert "heard" not in review["rec_0007"]  # said what was written; listed only for its unsure word
    assert any(a[2:] == ("Checking each clip",) for a in seen)
    meta = (tmp_path / "job" / "dataset" / "metadata.csv").read_text(encoding="utf-8")
    assert "rec_0011|w10x0 w10x1 w10x2 w10x3.\n" in meta  # unchanged until the person chooses


def test_the_page_shows_the_check_as_its_own_step(client, tmp_path, monkeypatch):
    from c2p import asr
    c, submitted = client
    steps = []
    real = jobs.update
    monkeypatch.setattr(jobs, "update", lambda j, **kw: (steps.append((kw.get("split") or {}).get("step")), real(j, **kw))[1])
    _split_job(c, submitted, tmp_path)
    assert "Writing down what you say" in steps and "Checking each clip" in steps


def test_a_bar_typed_in_a_correction_does_not_split_the_line(client, tmp_path):
    """Standards review 2026-12-25: "rock | roll" became rec_0007|rock | roll, which the engine reads as " roll"."""
    c, submitted = client
    j = _split_job(c, submitted, tmp_path)
    assert c.post(f"/api/jobs/{j}/transcripts", json={"texts": {"rec_0007": "rock | roll"}}).status_code == 200
    assert "rec_0007|rock roll\n" in (jobs.path(j) / "dataset" / "metadata.csv").read_text(encoding="utf-8")
