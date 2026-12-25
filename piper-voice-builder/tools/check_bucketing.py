"""CPU check: bucketed padding must not change Piper's model outputs on real (unpadded) positions.

Compares, for real cached batches, the text encoder, posterior encoder means, flow, monotonic
alignment and durations with Piper's own padding vs train_xpu.bucket_batch padding.
  python check_bucketing.py CKPT CACHE_DIR
"""
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repo root, where train_xpu.py lives
import train_xpu  # noqa: E402  (installs bucketing; we call the original collate explicitly)
from piper_tts.train.vits import monotonic_align  # noqa: E402
from piper_tts.train.vits.dataset import UtteranceTensors  # noqa: E402
from piper_tts.train.vits.lightning import VitsModel  # noqa: E402

torch.set_num_threads(8)
ckpt, cache = sys.argv[1], Path(sys.argv[2])
model = VitsModel.load_from_checkpoint(ckpt, map_location="cpu", weights_only=False).model_g.eval()

stems = sorted({p.name[: -len(".audio.pt")] for p in cache.glob("*.audio.pt")})
random.Random(0).shuffle(stems)
from piper_tts.train.vits import dataset as ds  # noqa: E402

collate = ds.UtteranceCollate(is_multispeaker=False, segment_size=8192)
orig_call = ds.UtteranceCollate.__call__.__closure__[0].cell_contents  # Piper's own __call__


def load(stem):
    return UtteranceTensors(
        phoneme_ids=torch.load(cache / f"{stem}.phonemes.pt"),
        audio_norm=torch.load(cache / f"{stem}.audio.pt"),
        spectrogram=torch.load(cache / f"{stem}.spec.pt"),
        speaker_id=None, text=None)


@torch.no_grad()
def parts(b):
    x, m_p, logs_p, x_mask = model.enc_p(b.phoneme_ids, b.phoneme_lengths)
    _, m_q, logs_q, y_mask = model.enc_q(b.spectrograms, b.spectrogram_lengths)
    z_p = model.flow(m_q, y_mask)  # deterministic input instead of the sampled z
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
           + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
           + torch.matmul(z_p.transpose(1, 2), m_p * s)
           + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
    attn = monotonic_align.maximum_path(neg, attn_mask.squeeze(1))
    return {"x": x, "m_p": m_p, "logs_p": logs_p, "m_q": m_q, "logs_q": logs_q, "z_p": z_p,
            "attn": attn, "w": attn.sum(1)}


worst = {}
shapes = []
for i in range(6):
    utts = [load(s) for s in stems[i * 8:(i + 1) * 8]]
    a = orig_call(collate, utts)
    b = train_xpu.bucket_batch(a)
    shapes.append((tuple(a.phoneme_ids.shape[1:]), tuple(a.spectrograms.shape[2:]),
                   tuple(b.phoneme_ids.shape[1:]), tuple(b.spectrograms.shape[2:])))
    assert torch.equal(a.phoneme_lengths, b.phoneme_lengths) and torch.equal(a.spectrogram_lengths, b.spectrogram_lengths)
    pa, pb = parts(a), parts(b)
    T, F = a.phoneme_ids.size(1), a.spectrograms.size(2)
    for k in pa:
        va, vb = pa[k], pb[k]
        if k in ("x", "m_p", "logs_p"):
            va, vb, n = va[..., :T], vb[..., :T], a.phoneme_lengths
            mask = torch.arange(T)[None] < n[:, None]
            d = ((va - vb).abs() * mask[:, None]).max().item()
        elif k in ("m_q", "logs_q", "z_p"):
            va, vb, n = va[..., :F], vb[..., :F], a.spectrogram_lengths
            mask = torch.arange(F)[None] < n[:, None]
            d = ((va - vb).abs() * mask[:, None]).max().item()
        elif k == "attn":
            d = (va - vb[:, :F, :T]).abs().max().item()
            assert vb[:, F:, :].abs().sum() == 0 and vb[:, :, T:].abs().sum() == 0
        else:  # durations per phoneme
            d = (va - vb[:, :T]).abs().max().item()
        worst[k] = max(worst.get(k, 0.0), d)

print("shapes (orig phon, orig frames -> bucketed):", shapes)
print("max abs difference on real positions:", {k: f"{v:.2e}" for k, v in worst.items()})
ok = all(worst[k] < 1e-4 for k in ("x", "m_p", "logs_p", "m_q", "logs_q", "z_p")) and worst["attn"] == 0 and worst["w"] == 0
print("BUCKETING_EQUIVALENT" if ok else "BUCKETING_DIFFERS")
