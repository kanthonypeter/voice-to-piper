"""Calibrate the consent similarity threshold on real speakers, and run the quality check on real audio.

  python tools/calibrate_consent.py NAME=WAV_DIR [NAME=WAV_DIR ...] [--out FILE.json]

For each speaker: a ~25 s "sample" made of consecutive clips, and 8 "consent" clips of 4-7 s taken from other
clips. Same-speaker pairs = that speaker's consent clips vs their sample; impostor pairs = everyone else's.
Also scores a phone-quality copy (8 kHz telephone band) of each consent clip.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from c2p import audio, speaker  # noqa: E402

SR = 24000


def load(p):
    w, sr = audio.read_mono(p)
    return resample_poly(w, SR, sr).astype(np.float32) if sr != SR else w


def phone(w):
    """Narrowband telephone copy: 8 kHz, light noise, back to 24 kHz."""
    n = resample_poly(w, 1, 3)
    n = n + 0.003 * np.random.default_rng(1).standard_normal(len(n))
    return resample_poly(n, 3, 1).astype(np.float32)


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    spk = {}
    for a in args:
        name, d = a.split("=", 1)
        files = sorted(Path(d).glob("*.wav"))
        rnd = random.Random(0)
        rnd.shuffle(files)
        sample, used = [], 0
        while sum(len(x) for x in sample) < 25 * SR:
            sample.append(load(files[used]))
            used += 1
        cons = []
        for f in files[used:]:
            w = load(f)
            if 4 * SR <= len(w) <= 7 * SR:
                cons.append(w)
            if len(cons) == 8:
                break
        s = np.concatenate(sample)
        q = audio.check_quality(s, SR)
        qp = audio.check_quality(resample_poly(phone(s), 1, 3).astype(np.float32), 8000)
        spk[name] = {"sample_emb": speaker.embed(s, SR), "cons": [speaker.embed(c, SR) for c in cons],
                     "cons_phone": [speaker.embed(phone(c), SR) for c in cons],
                     "quality": q.to_dict(), "quality_phone": qp.to_dict()}
        print(f"{name}: sample {len(s)/SR:.1f} s, quality ok={q.ok} {[i.code for i in q.issues]} "
              f"snr={q.metrics['snr_db']} | phone ok={qp.ok} {[i.code for i in qp.issues]}", flush=True)
    res = {"same": [], "impostor": [], "same_phone": [], "impostor_phone": []}
    for a, A in spk.items():
        for b, B in spk.items():
            key = "same" if a == b else "impostor"
            res[key] += [speaker.similarity(A["sample_emb"], c) for c in B["cons"]]
            res[key + "_phone"] += [speaker.similarity(A["sample_emb"], c) for c in B["cons_phone"]]
    summary = {k: {"n": len(v), "min": round(min(v), 3), "mean": round(float(np.mean(v)), 3), "max": round(max(v), 3)}
               for k, v in res.items()}
    for k, v in summary.items():
        print(f"{k:>15}: {v}")
    if out:
        Path(out).write_text(json.dumps({"summary": summary, "pairs": res,
                                         "quality": {k: [v["quality"], v["quality_phone"]] for k, v in spk.items()}},
                                        indent=1))


if __name__ == "__main__":
    main()
