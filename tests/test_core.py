"""Offline tests for the quality check and transcript comparison (no engine, no model)."""
import numpy as np

from c2p import audio, transcript

SR = 24000
rng = np.random.default_rng(0)


def speechlike(seconds, level=0.2, noise=0.002, sr=SR):
    """Bursty band-limited signal with pauses, a rough stand-in for speech."""
    t = np.arange(int(seconds * sr)) / sr
    env = (np.sin(2 * np.pi * 0.8 * t) > -0.2).astype(float)
    sig = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (180, 420, 1100, 2500, 5200)) / 5
    return (level * env * sig + noise * rng.standard_normal(len(t))).astype(np.float32)


def codes(rep):
    return {i.code for i in rep.issues}


def test_good_sample_passes():
    rep = audio.check_quality(speechlike(25), SR)
    assert rep.ok and not ({"too_short", "clipped", "noisy", "too_quiet"} & codes(rep)), rep


def test_short_sample_fails():
    rep = audio.check_quality(speechlike(5), SR)
    assert not rep.ok and "too_short" in codes(rep)


def test_clipped_sample_fails():
    rep = audio.check_quality(np.clip(speechlike(25, level=3.0), -1, 1), SR)
    assert not rep.ok and "clipped" in codes(rep)


def test_noisy_sample_fails():
    rep = audio.check_quality(speechlike(25, level=0.05, noise=0.05), SR)
    assert not rep.ok and "noisy" in codes(rep)


def test_quiet_sample_fails():
    rep = audio.check_quality(speechlike(25, level=0.004, noise=0.00002), SR)
    assert not rep.ok and "too_quiet" in codes(rep)


def test_phone_audio_warns():
    rep = audio.check_quality(speechlike(25, sr=8000), 8000)
    assert "narrowband" in codes(rep)


def test_word_error_rate():
    said = "The chair looked strong but had no bottom."
    assert transcript.wer(said, said.upper()) == 0
    assert transcript.wer(said, "the chair looked strong but had no button") == 1 / 8


def test_reference_cut_at_pause(tmp_path):
    import soundfile as sf
    w = speechlike(24)
    sf.write(tmp_path / "s.wav", w, SR)
    out = audio.make_reference(tmp_path / "s.wav", tmp_path / "r.wav", 18.0, 10.0)
    r, sr = sf.read(out)
    assert 10.0 <= len(r) / sr <= 18.0
    seg = r[-int(0.05 * sr):]
    assert np.sqrt((seg ** 2).mean()) < 0.05  # ends in a quiet stretch, not mid-word
    short = speechlike(12)
    sf.write(tmp_path / "s2.wav", short, SR)
    r2, _ = sf.read(audio.make_reference(tmp_path / "s2.wav", tmp_path / "r2.wav"))
    assert abs(len(r2) - len(short)) <= 1
