"""Step 6 (optional): when the voice is done, the person types a line and hears their own .onnx say it."""
import io
import zipfile

import pytest

from c2p import jobs, trainer


@pytest.fixture
def done(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from c2p import app as app_mod
    monkeypatch.setattr(jobs, "DATA", tmp_path / "jobs")
    j = jobs.create()["id"]
    name = "en_US-myvoice_abc123-medium"
    out = jobs.path(j) / "out"
    out.mkdir()
    for f in (f"{name}.onnx", f"{name}.onnx.json", "MODEL_CARD.md", "README.txt", "sample-1.wav"):
        (out / f).write_bytes(b"x")
    jobs.update(j, acknowledged=True, train={"status": "done", "voice_name": name, "files": ["sample-1.wav"]})
    spoken = []

    def fake_synthesize(onnx, text, out_wav):
        spoken.append((onnx.name, text))
        out_wav.write_bytes(b"RIFF" + text.encode())
        return out_wav

    monkeypatch.setattr(trainer, "synthesize", fake_synthesize)
    return TestClient(app_mod.app), j, name, spoken


def test_a_typed_line_comes_back_spoken_by_the_finished_voice(done):
    c, j, name, spoken = done
    r = c.post(f"/api/jobs/{j}/speak", json={"text": "  Hello,\n my name is   Sam.  "})
    assert r.status_code == 200, r.text
    assert spoken == [(f"{name}.onnx", "Hello, my name is Sam.")], "the line is tidied to one line and read by this voice"
    got = c.get(f"/api/jobs/{j}/out/{r.json()['file']}")
    assert got.status_code == 200 and got.content == b"RIFFHello, my name is Sam."
    wav = jobs.path(j) / "out" / "my-sentence.wav"
    assert wav.stat().st_mode & 0o777 == 0o644, "readable like the voice's other files, also once unzipped"
    assert [p.name for p in wav.parent.glob("*.part.wav")] == [], "no half-made files left behind"


def test_the_last_line_tried_goes_in_the_download(done):
    c, j, name, _ = done
    c.post(f"/api/jobs/{j}/speak", json={"text": "First try."})
    c.post(f"/api/jobs/{j}/speak", json={"text": "Second try."})
    z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/jobs/{j}/download").content))
    assert z.read(f"{name}/my-sentence.wav") == b"RIFFSecond try."


@pytest.mark.parametrize("text", ["", "   \n ", "x" * 301])
def test_an_empty_or_too_long_line_is_refused(done, text):
    c, j, _, spoken = done
    assert c.post(f"/api/jobs/{j}/speak", json={"text": text}).status_code == 422
    assert spoken == []


def test_nothing_is_spoken_before_the_voice_is_done(done):
    c, j, _, spoken = done
    jobs.update(j, train={"status": "training"})
    assert c.post(f"/api/jobs/{j}/speak", json={"text": "Hello."}).status_code == 409
    assert spoken == []


def test_a_piper_failure_is_reported_not_hidden(done, monkeypatch):
    c, j, _, _ = done

    def broken(onnx, text, out_wav):
        raise RuntimeError("Piper synthesis failed: boom")

    monkeypatch.setattr(trainer, "synthesize", broken)
    r = c.post(f"/api/jobs/{j}/speak", json={"text": "Hello."})
    assert r.status_code == 500 and "boom" in r.json()["detail"]
    assert not (jobs.path(j) / "out" / "my-sentence.wav").exists()
