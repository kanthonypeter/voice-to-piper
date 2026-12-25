"""Speaker voiceprints with SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb, Apache-2.0), CPU only."""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _model():
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    torch.set_num_threads(int(os.environ.get("C2P_CPU_THREADS", "4")))
    cache = Path(os.environ.get("C2P_MODEL_DIR", Path.home() / ".cache/voice-to-piper")) / "spkrec-ecapa-voxceleb"
    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(cache),
                                          run_opts={"device": "cpu"})


def embed(wav: np.ndarray, sr: int) -> np.ndarray:
    import torch
    import torchaudio

    t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
    if sr != 16000:
        t = torchaudio.functional.resample(t, sr, 16000)
    with _lock, torch.no_grad():
        e = _model().encode_batch(t).squeeze()
    e = e / e.norm()
    return e.numpy()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
