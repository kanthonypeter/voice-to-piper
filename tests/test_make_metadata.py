"""The metadata generator (owner's ask, 2026-12-21): point it at a folder of recorded clips; Whisper writes down each
one, every clip is checked, and it writes metadata.csv plus a review of what to look at. Written red first."""
import io
import zipfile

import numpy as np
import pytest
import soundfile as sf

from c2p import make_metadata, pipeline

SR = 22050


def _clip(path, seconds=2.0, level=0.2):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    sf.write(str(path), (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SR, subtype="PCM_16")
    return path


def _said(*texts, unsure=()):
    """A stand-in for Whisper: the clips are heard in the order they are processed (sorted by name)."""
    heard = iter(texts)

    def words(wav, sr, progress=None):
        text = next(heard)
        return [{"start": 0.0, "end": 0.1, "word": " " + w, "prob": 0.3 if w in unsure else 0.95}
                for w in text.split()]
    return words


def test_a_folder_of_clips_becomes_metadata_csv_in_name_order(tmp_path):
    for n in (1, 2, 10):
        _clip(tmp_path / "wav" / f"clip_{n}.wav")
    rows = make_metadata.review(tmp_path, _said("One fine day.", "Two fine days.", "Ten fine days."))
    make_metadata.write(tmp_path, rows)
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == \
        "clip_1|One fine day.\nclip_2|Two fine days.\nclip_10|Ten fine days.\n"  # 2 before 10
    assert "3 clips" in (tmp_path / "metadata-review.txt").read_text(encoding="utf-8")


def test_unusable_clips_are_left_out_and_unsure_ones_listed(tmp_path):
    _clip(tmp_path / "a.wav")
    _clip(tmp_path / "b.wav", seconds=0.4)  # too short
    _clip(tmp_path / "c.wav")               # nothing heard
    _clip(tmp_path / "d.wav")
    (tmp_path / "e.wav").write_bytes(b"not audio")
    rows = make_metadata.review(tmp_path, _said("Hello there.", "", "Walk the dog.", unsure=("dog.",)))
    make_metadata.write(tmp_path, rows)
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == "a|Hello there.\nd|Walk the dog.\n"
    report = (tmp_path / "metadata-review.txt").read_text(encoding="utf-8")
    for expected in ("b.wav", "under", "c.wav", "no speech", "e.wav", "could not be read", "d.wav", "dog"):
        assert expected in report
    assert "fewer than 50" in report


def test_a_script_is_checked_against_what_each_clip_says(tmp_path):
    """Recorded from the sample metadata.csv: a clip that says its line gets the script's text (its punctuation);
    one that says something else is left out; one not in the script keeps what Whisper heard."""
    script = tmp_path / "script.csv"
    script.write_text("clip_0001|Their eyelids droop, for want of sleep!\nclip_0002|The chair looked strong.\n",
                      encoding="utf-8")
    for cid in ("clip_0001", "clip_0002", "extra"):
        _clip(tmp_path / "wav" / f"{cid}.wav")
    rows = make_metadata.review(tmp_path, _said("their eyelids droop for want of sleep",
                                                "a completely different sentence here", "An extra line."),
                                script=make_metadata.read_script(script))
    make_metadata.write(tmp_path, rows)
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == \
        "clip_0001|Their eyelids droop, for want of sleep!\nextra|An extra line.\n"
    report = (tmp_path / "metadata-review.txt").read_text(encoding="utf-8")
    assert "clip_0002" in report and "a completely different sentence here" in report


def test_an_existing_metadata_csv_is_not_overwritten(tmp_path, monkeypatch):
    _clip(tmp_path / "a.wav")
    (tmp_path / "metadata.csv").write_text("mine|keep me\n", encoding="utf-8")
    monkeypatch.setattr(make_metadata.asr, "words", _said("Hello."))
    assert make_metadata.main([str(tmp_path)]) == 2
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == "mine|keep me\n"


def test_zip_holds_renamed_and_converted_clips_the_app_imports(tmp_path, monkeypatch):
    """Clips that are not .wav, or whose names the app cannot use, go into the .zip as wav/<id>.wav."""
    src = tmp_path / "clips"
    for n in range(50):
        _clip(src / f"take {n:02d} (final).wav")
    sf.write(str(src / "z.flac"), np.zeros(SR * 2, np.float32) + 0.1, SR, format="FLAC")
    monkeypatch.setattr(make_metadata.asr, "words", _said(*[f"Line number {n}." for n in range(51)]))
    out = tmp_path / "voice.zip"
    assert make_metadata.main([str(src), "--zip", str(out)]) == 0
    names = zipfile.ZipFile(out).namelist()
    assert "metadata.csv" in names and "wav/take_00_final.wav" in names and "wav/z.wav" in names
    meta = zipfile.ZipFile(out).read("metadata.csv").decode()
    assert "take_00_final|Line number 0.\n" in meta and all(ln.count("|") == 1 for ln in meta.splitlines())
    info = pipeline.import_recordings(tmp_path / "job", out.read_bytes(), 50)
    assert info["clips"] == 51


def test_a_pipe_in_what_was_heard_cannot_break_the_csv(tmp_path):
    _clip(tmp_path / "a.wav")
    rows = make_metadata.review(tmp_path, _said("left | right"))
    make_metadata.write(tmp_path, rows)
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == "a|left right\n"


# Regression tests for the metadata helper.

def test_relative_paths_are_taken_from_where_the_script_is_run(tmp_path):
    """make-metadata.sh used to cd into the app folder first, so ./clips meant the app's clips folder."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parent.parent / "make-metadata.sh"
    if not (Path(sys.prefix) / "bin" / "python").exists():
        pytest.skip("needs a venv with bin/python")
    _clip(tmp_path / "clips" / "a.wav")
    (tmp_path / "clips" / "metadata.csv").write_text("a|mine\n", encoding="utf-8")  # stops it before Whisper
    r = subprocess.run(["bash", str(script), "clips"], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, "PVB_VENV": sys.prefix}, timeout=120)
    assert r.returncode == 2 and "already exists" in r.stderr, r.stderr


def _never_heard(wav, sr, progress=None):
    raise AssertionError("Whisper should not run")


def test_a_script_whose_ids_match_no_clip_stops_before_whisper(tmp_path, monkeypatch, capsys):
    for n in (1, 2):
        _clip(tmp_path / f"Recording {n}.wav")
    script = tmp_path / "script.csv"
    script.write_text("clip_0001|One line.\nclip_0002|Another line.\n", encoding="utf-8")
    monkeypatch.setattr(make_metadata.asr, "words", _never_heard)
    assert make_metadata.main([str(tmp_path), "--script", str(script)]) == 2
    err = capsys.readouterr().err
    assert "clip_0001" in err and "Recording_1" in err
    assert not (tmp_path / "metadata.csv").exists()


def test_a_script_with_no_id_lines_stops(tmp_path, monkeypatch, capsys):
    _clip(tmp_path / "clip_0001.wav")
    script = tmp_path / "sentences.txt"
    script.write_text("One line.\nAnother line.\n", encoding="utf-8")
    monkeypatch.setattr(make_metadata.asr, "words", _never_heard)
    assert make_metadata.main([str(tmp_path), "--script", str(script)]) == 2
    assert "clip_id|text" in capsys.readouterr().err


def test_the_script_in_the_folder_is_never_overwritten(tmp_path, monkeypatch, capsys):
    """Recording next to the downloaded sample metadata.csv, then using it as the script with --force."""
    _clip(tmp_path / "clip_0001.wav")
    sample = tmp_path / "metadata.csv"
    sample.write_text("clip_0001|One line.\nclip_0002|Another line.\n", encoding="utf-8")
    monkeypatch.setattr(make_metadata.asr, "words", _never_heard)
    assert make_metadata.main([str(tmp_path), "--script", str(sample), "--force"]) == 2
    assert sample.read_text(encoding="utf-8") == "clip_0001|One line.\nclip_0002|Another line.\n"
    assert "rename" in capsys.readouterr().err


def test_names_ending_in_wav_get_ids_the_app_can_find():
    taken = set()
    assert make_metadata._clip_id(make_metadata.Path("take.wav.mp3"), taken) == "take"
    assert make_metadata._clip_id(make_metadata.Path("x.WAV.flac"), taken) == "x"


def test_a_pipe_in_a_script_line_cannot_break_the_csv(tmp_path):
    script = tmp_path / "s.csv"
    script.write_text("a|Left | right.\n", encoding="utf-8")
    _clip(tmp_path / "wav" / "a.wav")
    rows = make_metadata.review(tmp_path, _said("left right"), script=make_metadata.read_script(script))
    make_metadata.write(tmp_path, rows)
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == "a|Left right.\n"


def test_zip_never_overwrites_a_clip_or_an_existing_file(tmp_path, monkeypatch):
    clip = _clip(tmp_path / "a.wav")
    before = clip.read_bytes()
    monkeypatch.setattr(make_metadata.asr, "words", _never_heard)
    assert make_metadata.main([str(tmp_path), "--zip", str(clip), "--force"]) == 2
    assert clip.read_bytes() == before
    old = tmp_path.parent / f"{tmp_path.name}-old.zip"
    old.write_bytes(b"keep")
    assert make_metadata.main([str(tmp_path), "--zip", str(old)]) == 2
    assert old.read_bytes() == b"keep"


def test_a_whisper_error_leaves_out_that_clip_only(tmp_path):
    for name in ("a", "b", "c"):
        _clip(tmp_path / f"{name}.wav")
    heard = _said("First.", "Third.")
    calls = iter(range(3))

    def words(wav, sr, progress=None):
        if next(calls) == 1:
            raise RuntimeError("out of memory")
        return heard(wav, sr)
    rows = make_metadata.review(tmp_path, words)
    make_metadata.write(tmp_path, rows)
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == "a|First.\nc|Third.\n"
    assert "could not be written down" in (tmp_path / "metadata-review.txt").read_text(encoding="utf-8")


def test_a_long_clip_that_needs_decoding_is_not_cut_short(tmp_path, monkeypatch):
    """m4a and the like go through audio.to_wav, which stops at 90 s unless told otherwise."""
    (tmp_path / "long.m4a").write_bytes(b"not something soundfile reads")

    def to_wav(src, dst, sr=24000, max_seconds=90.0):
        _clip(dst, seconds=min(100.0, max_seconds))
        return dst
    monkeypatch.setattr(make_metadata.audio, "to_wav", to_wav)
    rows = make_metadata.review(tmp_path, _said("A very long take."))
    assert rows[0]["seconds"] == 100.0 and any("over 15" in n for n in rows[0]["notes"])


def test_a_script_named_like_the_review_file_is_not_overwritten(tmp_path, monkeypatch):
    _clip(tmp_path / "rec_0001.wav")
    script = tmp_path / "metadata-review.txt"
    script.write_text("rec_0001|One line.\n", encoding="utf-8")
    monkeypatch.setattr(make_metadata.asr, "words", _never_heard)
    assert make_metadata.main([str(tmp_path), "--script", str(script)]) == 2
    assert script.read_text(encoding="utf-8") == "rec_0001|One line.\n"


def test_zip_packs_the_corrected_metadata_csv_without_whisper(tmp_path, monkeypatch, capsys):
    """Correct metadata.csv after the first run, then run again with --zip: it packs your corrections."""
    src = tmp_path / "clips"
    for n in range(50):
        _clip(src / f"Take {n:02d}.wav")
    corrected = "".join(f"Take_{n:02d}|Corrected line {n}.\n" for n in range(50))
    (src / "metadata.csv").write_text(corrected, encoding="utf-8")
    monkeypatch.setattr(make_metadata.asr, "words", _never_heard)
    out = tmp_path / "voice.zip"
    assert make_metadata.main([str(src), "--zip", str(out)]) == 0
    assert zipfile.ZipFile(out).read("metadata.csv").decode() == corrected
    assert "wav/Take_07.wav" in zipfile.ZipFile(out).namelist()
    assert pipeline.import_recordings(tmp_path / "job", out.read_bytes(), 50)["clips"] == 50


def test_zip_of_a_metadata_csv_naming_a_missing_clip_stops(tmp_path, monkeypatch, capsys):
    _clip(tmp_path / "a.wav")
    (tmp_path / "metadata.csv").write_text("a|One.\nb|Two.\n", encoding="utf-8")
    monkeypatch.setattr(make_metadata.asr, "words", _never_heard)
    assert make_metadata.main([str(tmp_path), "--zip", str(tmp_path.parent / "v.zip")]) == 2
    assert "b" in capsys.readouterr().err and not (tmp_path.parent / "v.zip").exists()
