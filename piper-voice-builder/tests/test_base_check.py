"""A base checkpoint of your own is checked before training, not after it.

Piper's warm start copies every layer whose shape matches and quietly starts the rest from nothing, so a checkpoint
that does not fit (another model size, a multi-speaker voice) does not fail: it trains for hours on a fine-tuning
schedule and gives a weak voice. The check compares the checkpoint with the layout of
the verified LJSpeech medium base, which fits Piper's medium and medium16k sizes layer for layer (784 of 784).
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import pvb  # noqa: E402

LAYOUT = {"model_g.a.weight": [4, 3], "model_g.b.bias": [4], "model_d.c.weight": [2, 2, 3]}


@pytest.fixture
def layout(tmp_path, monkeypatch):
    f = tmp_path / "layout.json"
    f.write_text(json.dumps(LAYOUT))
    monkeypatch.setattr(pvb, "BASE_LAYOUT", f)
    return LAYOUT


def ckpt(tmp_path, shapes, speakers=1, name="mine.ckpt"):
    path = tmp_path / name
    torch.save({"state_dict": {k: torch.zeros(s) for k, s in shapes.items()},
                "hyper_parameters": {"num_speakers": speakers, "sample_rate": 22050}}, path)
    return path


def test_a_checkpoint_that_fits_passes(tmp_path, layout):
    assert pvb.check_base(ckpt(tmp_path, layout)) == (3, 3)


def test_a_checkpoint_of_another_size_stops_before_training(tmp_path, layout):
    other = {**layout, "model_g.a.weight": [8, 3]}
    with pytest.raises(SystemExit) as e:
        pvb.check_base(ckpt(tmp_path, other))
    msg = str(e.value)
    assert "2 of 3 layers" in msg and "--force-base" in msg, msg


def test_force_trains_anyway(tmp_path, layout):
    other = {**layout, "model_g.a.weight": [8, 3]}
    assert pvb.check_base(ckpt(tmp_path, other), force=True) == (2, 3)


def test_a_multi_speaker_checkpoint_stops(tmp_path, layout):
    with pytest.raises(SystemExit) as e:
        pvb.check_base(ckpt(tmp_path, layout, speakers=4))
    assert "4-speaker" in str(e.value)


def test_a_file_that_is_not_a_checkpoint_stops(tmp_path, layout):
    junk = tmp_path / "voice.onnx"
    junk.write_bytes(b"not a checkpoint")
    with pytest.raises(SystemExit) as e:
        pvb.check_base(junk)
    assert "not a Piper training checkpoint" in str(e.value)


def test_the_layout_is_the_verified_base_with_all_784_layers():
    layout = json.loads(pvb.BASE_LAYOUT.read_text())
    assert len(layout) == 784
    assert layout["model_g.enc_p.emb.weight"] == [256, 192]


def test_build_checks_the_base_before_it_trains():
    src = Path(pvb.__file__).read_text(encoding="utf-8")
    build = src[src.index("def build(a):"):]
    assert "check_base(" in build
    assert build.index("check_base(") < build.index("== 3. Training")


def card(tmp_path, base=None, base_sha=""):
    a = argparse.Namespace(source="own", data_license="own", consent=True, from_scratch=False, base=base,
                           base_sha=base_sha)
    pvb.write_card(tmp_path, tmp_path / "en_US-x-medium.onnx", a, {"clips": 60, "hours": 0.1}, {"detail": "cpu"},
                   "medium", {"max_epochs": 2}, True)
    return (tmp_path / "MODEL_CARD.md").read_text()


def test_the_card_names_the_verified_base_and_its_checksum(tmp_path):
    text = card(tmp_path)
    assert "LJSpeech medium (public domain)" in text
    assert pvb.BASES["ljspeech-medium"]["sha256"][:16] in text


def test_the_card_names_your_own_base_and_leaves_its_licence_to_you(tmp_path):
    text = card(tmp_path, base=str(tmp_path / "grandpa.ckpt"), base_sha="0123456789abcdef" * 4)
    assert "grandpa.ckpt" in text and "0123456789abcdef" in text
    assert "public domain" not in text
    assert "licence" in text.lower() and "not checked" in text
