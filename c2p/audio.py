"""Audio decoding and the voice-sample quality check."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SR = 24000
MAX_SECONDS = 90.0


class AudioError(Exception):
    pass


def to_wav(src: Path, dst: Path, sr: int = TARGET_SR, max_seconds: float = MAX_SECONDS) -> Path:
    """Decode anything ffmpeg understands (browser webm/opus, mp3, m4a, wav) to mono 16-bit WAV.

    Uses the ffmpeg program when installed, otherwise PyAV (pip package `av`, bundles ffmpeg's decoders)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
               "-t", str(max_seconds), "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # an hour-long recording
        err = r.stderr.strip()[:200] if r.returncode != 0 else ""
    else:
        err = _to_wav_pyav(src, dst, sr, max_seconds)
    if err or not dst.exists() or dst.stat().st_size < 1000:
        raise AudioError("could not read this audio file" + (f": {err}" if err else ""))
    return dst


def _to_wav_pyav(src: Path, dst: Path, sr: int, max_seconds: float) -> str:
    try:
        import av
    except ImportError:
        return "neither ffmpeg nor PyAV (pip install av) is installed"
    try:
        chunks = []
        with av.open(str(src)) as box:
            stream = next(s for s in box.streams if s.type == "audio")
            res = av.AudioResampler(format="s16", layout="mono", rate=sr)
            total = 0
            for frame in box.decode(stream):
                for out in res.resample(frame):
                    a = out.to_ndarray().reshape(-1)
                    chunks.append(a)
                    total += len(a)
                if total >= max_seconds * sr:
                    break
            for out in res.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        data = np.concatenate(chunks)[: int(max_seconds * sr)] if chunks else np.zeros(0, np.int16)
        sf.write(str(dst), data, sr, subtype="PCM_16")
        return ""
    except Exception as e:  # unreadable/corrupt upload
        return str(e)[:200]


def make_reference(sample: Path, out: Path, max_seconds: float = 18.0, min_seconds: float = 10.0) -> Path:
    """Write the clone reference: the sample, cut at the quietest moment between min and max seconds.

    Cloning models use a limited reference (OmniVoice: 20 s). If the reference text describes more audio than
    the model keeps, it speaks the leftover words as a stray sound at the start of every clip ("ouh"). So the
    reference is cut at a pause and its transcript is made from exactly this cut."""
    wav, sr = read_mono(sample)
    if len(wav) <= max_seconds * sr:
        sf.write(str(out), wav, sr, subtype="PCM_16")
        return out
    f = int(0.02 * sr)
    lo, hi = int(min_seconds * sr) // f, int(max_seconds * sr) // f
    frames = wav[: hi * f].reshape(hi, f)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    win = 5  # quietest 100 ms inside [min, max]
    smooth = np.convolve(rms, np.ones(win) / win, mode="same")
    cut = (lo + int(np.argmin(smooth[lo:hi]))) * f
    sf.write(str(out), wav[:cut], sr, subtype="PCM_16")
    return out


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


@dataclass
class Issue:
    level: str  # "fail" or "warn"
    code: str
    message: str


@dataclass
class QualityReport:
    ok: bool
    issues: list[Issue] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20 * np.log10(np.maximum(x, 1e-10))


def check_quality(wav: np.ndarray, sr: int) -> QualityReport:
    issues: list[Issue] = []
    total = len(wav) / sr
    frame = int(0.03 * sr)
    n = len(wav) // frame
    if n < 10:
        return QualityReport(False, [Issue("fail", "too_short", "The recording is under a second long.")],
                             {"seconds": round(total, 2)})
    frames = wav[: n * frame].reshape(n, frame)
    rms_db = _db(np.sqrt((frames ** 2).mean(axis=1)))
    floor = float(np.percentile(rms_db, 10))
    loud = float(np.percentile(rms_db, 90))
    speech = rms_db > max(floor + 10, -55)
    speech_s = float(speech.sum() * frame / sr)
    snr = loud - floor
    clip_frac = float((np.abs(wav) >= 0.999).mean())

    # Bandwidth: share of speech-frame energy above 4 kHz (phone audio has almost none).
    hi_share = None
    if sr >= 16000 and speech.any():
        spec = np.abs(np.fft.rfft(frames[speech] * np.hanning(frame), axis=1)) ** 2
        freqs = np.fft.rfftfreq(frame, 1 / sr)
        hi_share = float(spec[:, freqs > 4000].sum() / max(spec.sum(), 1e-12))

    if speech_s < 8:
        issues.append(Issue("fail", "too_short", f"Only {speech_s:.0f} s of speech. Record at least 15 seconds."))
    elif speech_s < 15:
        issues.append(Issue("warn", "short", f"{speech_s:.0f} s of speech. 15–30 seconds gives a closer match."))
    if clip_frac > 0.001:
        issues.append(Issue("fail", "clipped", "The recording is distorted (too loud). Move back from the mic and try again."))
    elif clip_frac > 0.0001:
        issues.append(Issue("warn", "clipping", "A few parts are slightly distorted. Speaking a little softer would help."))
    if loud < -40:
        issues.append(Issue("fail", "too_quiet", "The recording is very quiet. Move closer to the mic."))
    elif loud < -30:
        issues.append(Issue("warn", "quiet", "The recording is a bit quiet."))
    if snr < 12:
        issues.append(Issue("fail", "noisy", "There is a lot of background noise. Try a quieter room."))
    elif snr < 20:
        issues.append(Issue("warn", "some_noise", "Some background noise. A quieter room would give a cleaner voice."))
    if sr < 16000 or (hi_share is not None and hi_share < 0.002):
        issues.append(Issue("warn", "narrowband", "This sounds like phone-call audio. The voice may come out a little muffled."))

    metrics = {"seconds": round(total, 2), "speech_seconds": round(speech_s, 2), "level_dbfs": round(loud, 1),
               "noise_floor_dbfs": round(floor, 1), "snr_db": round(snr, 1), "clipped_fraction": round(clip_frac, 6),
               "high_band_share": None if hi_share is None else round(hi_share, 5), "sample_rate": sr}
    return QualityReport(not any(i.level == "fail" for i in issues), issues, metrics)
