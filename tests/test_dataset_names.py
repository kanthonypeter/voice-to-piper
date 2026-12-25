"""Own recordings: metadata.csv may name clips with or without ".wav", as Piper and the engine (pvb.py) accept.

Found in the CPU sandbox (2026-12-19): a dataset whose lines read "hv0000.wav|text" trained in the engine but the
page refused it ("60 clips in metadata.csv have no .wav file, e.g. hv0000.wav").
"""
import io
import zipfile

from c2p import pipeline
from tests.test_start_screen import _wav_bytes


def _zip(with_extension):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        ids = [f"c{i:03d}" for i in range(60)]
        z.writestr("metadata.csv", "".join(f"{c}{'.wav' if with_extension else ''}|Sentence {c}.\n" for c in ids))
        for c in ids:
            z.writestr(f"wav/{c}.wav", _wav_bytes())
    return buf.getvalue()


def test_clip_names_with_the_wav_extension_are_accepted(tmp_path):
    info = pipeline.import_recordings(tmp_path, _zip(with_extension=True), 50)
    assert info["clips"] == 60
    assert len(list((tmp_path / "dataset" / "wav").glob("*.wav"))) == 60


def test_clip_names_without_the_extension_still_work(tmp_path):
    assert pipeline.import_recordings(tmp_path, _zip(with_extension=False), 50)["clips"] == 60
