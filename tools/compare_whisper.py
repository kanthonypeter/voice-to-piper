"""Which bundled Whisper model to ship: word error rate and seconds per clip on this computer's CPU.

    python tools/compare_whisper.py DATASET_DIR [MODEL ...]     (DATASET_DIR has metadata.csv "file|text" and wav/)

Prints one JSON line per model: mean and spread of the word error rate against the known text, seconds per clip
(after one warm-up clip) and the load time. Uses faster-whisper (int8 on CPU).
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from c2p.asr import to_16k  # noqa: E402
from c2p.audio import read_mono  # noqa: E402
from c2p.transcript import wer  # noqa: E402


def main():
    data = Path(sys.argv[1])
    models = sys.argv[2:] or ["base", "base.en", "small.en"]
    rows = [line.split("|", 1) for line in (data / "metadata.csv").read_text(encoding="utf-8").splitlines() if "|" in line]
    from faster_whisper import WhisperModel
    for name in models:
        t0 = time.time()
        m = WhisperModel(name, device="cpu", compute_type="int8")
        load = time.time() - t0
        errs, secs = [], []
        for i, (f, text) in enumerate(rows):
            wav = data / "wav" / (f if f.endswith(".wav") else f + ".wav")
            t = time.time()
            segs, _ = m.transcribe(to_16k(*read_mono(wav)), language="en", beam_size=1, vad_filter=False)
            heard = " ".join(s.text for s in segs)
            if i:  # the first clip warms up
                secs.append(time.time() - t)
            errs.append(wer(text, heard))
        print(json.dumps({"model": name, "clips": len(rows), "wer_mean": round(statistics.mean(errs), 4),
                          "wer_median": round(statistics.median(errs), 4), "wer_max": round(max(errs), 3),
                          "clips_over_0.34": sum(e > 0.34 for e in errs),
                          "s_per_clip_mean": round(statistics.mean(secs), 3),
                          "s_per_clip_stdev": round(statistics.stdev(secs), 3), "load_s": round(load, 1)}), flush=True)


if __name__ == "__main__":
    main()
