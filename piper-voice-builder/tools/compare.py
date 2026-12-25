"""compare.py SAMPLES_DIR VERSION... -> SAMPLES_DIR/compare_sN.wav: target, then each version, 0.7 s gaps (22.05 kHz)."""
import sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf
S = Path(sys.argv[1]); vers = ["target", *sys.argv[2:]]
sr = 22050
for sid in ["s1", "s2", "s3", "s4"]:
    parts = []
    for v in vers:
        y, _ = librosa.load(S / v / f"{sid}.wav", sr=sr, mono=True)
        y = y / max(1e-6, np.abs(y).max()) * 0.8
        parts += [y, np.zeros(int(0.7 * sr), dtype=np.float32)]
    sf.write(S / f"compare_{sid}.wav", np.concatenate(parts), sr)
print("order:", " -> ".join(vers))
