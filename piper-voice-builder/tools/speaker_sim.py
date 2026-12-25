"""Speaker similarity with SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb, Apache-2.0), CPU.

  python speaker_sim.py --ref DIR_OR_GLOB [--ref-n 30] NAME=DIR_OR_GLOB ...

The reference voiceprint is the mean embedding of --ref-n real clips of the target speaker (random, seed 0).
Each test group reports the mean and min cosine similarity of its clips to that voiceprint.
Same-speaker held-out clips give the ceiling; other speakers give the impostor level.
"""
import argparse
import glob
import json
import os
import random
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

torch.set_num_threads(int(os.environ.get("SIM_THREADS", "8")))
p = argparse.ArgumentParser()
p.add_argument("--ref", required=True)
p.add_argument("--ref-n", type=int, default=30)
p.add_argument("--json")
p.add_argument("--model-dir", default=os.path.expanduser("~/.cache/voice-to-piper/spkrec-ecapa-voxceleb"),
               help="where the speaker model is kept (downloaded once)")
p.add_argument("groups", nargs="+")
a = p.parse_args()

model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                       savedir=a.model_dir,
                                       run_opts={"device": "cpu"})


def files(spec):
    pth = Path(spec)
    out = sorted(pth.glob("*.wav")) if pth.is_dir() else sorted(Path(x) for x in glob.glob(spec))
    assert out, f"no wav files for {spec}"
    return out


@torch.no_grad()
def embed(path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # torchaudio 2.10 load needs torchcodec
    wav = torch.from_numpy(data.mean(1)).unsqueeze(0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    e = model.encode_batch(wav).squeeze()
    return torch.nn.functional.normalize(e, dim=0)


refs = files(a.ref)
random.Random(0).shuffle(refs)
refs = refs[: a.ref_n]
voiceprint = torch.nn.functional.normalize(torch.stack([embed(f) for f in refs]).mean(0), dim=0)
results = {"reference": a.ref, "reference_clips": len(refs), "groups": {}}
print(f"reference: {len(refs)} clips from {a.ref}")
for g in a.groups:
    name, spec = g.split("=", 1)
    sims = [float(embed(f) @ voiceprint) for f in files(spec)]
    results["groups"][name] = {"n": len(sims), "mean": round(sum(sims) / len(sims), 4), "min": round(min(sims), 4)}
    print(f"{name:>22}: mean {results['groups'][name]['mean']:.3f}  min {min(sims):.3f}  (n={len(sims)})")
if a.json:
    Path(a.json).write_text(json.dumps(results, indent=2))
