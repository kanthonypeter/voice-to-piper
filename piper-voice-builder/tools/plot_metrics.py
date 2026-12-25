"""plot_metrics.py METRICS.csv OUT_DIR : loss curves (SVG, no dependencies) + per-window table from tb_export.py output.

Writes OUT_DIR/curves.svg (train_mel, val_mel, val_vocoder_mel per epoch), OUT_DIR/speed.svg (seconds per epoch)
and OUT_DIR/windows.csv (100-epoch means of each, plus the train/val gap).
"""
import csv, sys
from collections import defaultdict
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(src.open()))
step_epoch = {}
for r in rows:
    if r["tag"] == "epoch":
        step_epoch[(r["part"], int(r["step"]))] = int(float(r["value"]))

def series(tag):
    by = defaultdict(list)
    for r in rows:
        if r["tag"] == tag:
            e = step_epoch.get((r["part"], int(r["step"])))
            if e is None and r["epoch"]:
                e = int(r["epoch"])
            if e is not None:
                by[e].append(float(r["value"]))
    return {e: sum(v) / len(v) for e, v in sorted(by.items())}

S = {t: series(t) for t in ("train_mel", "val_mel", "val_vocoder_mel")}
# Seconds per epoch: wall time of the last "epoch" record of each epoch, consecutive epochs within one part.
last = {}
for r in rows:
    if r["tag"] == "epoch":
        k = (r["part"], int(float(r["value"])))
        last[k] = max(last.get(k, 0), float(r["wall_time_unix"]))
speed = {}
for (part, e), t in last.items():
    if (part, e - 1) in last and (part, e + 1) in last:  # skip each part's last, partial epoch
        speed[e] = t - last[(part, e - 1)]

def svg(path, title, lines, ylab, ymin=None, ymax=None):
    W, H, L, R, T, B = 900, 420, 70, 170, 40, 50
    xs = [e for d, _, _ in lines for e in d]; ys = [v for d, _, _ in lines for v in d.values()]
    x0, x1 = 0, max(xs); y0 = ymin if ymin is not None else min(ys); y1 = ymax if ymax is not None else max(ys)
    X = lambda e: L + (W - L - R) * (e - x0) / (x1 - x0)
    Y = lambda v: T + (H - T - B) * (1 - (min(max(v, y0), y1) - y0) / (y1 - y0))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/><text x="{L}" y="24" font-size="15" font-weight="bold">{title}</text>']
    for i in range(6):
        v = y0 + (y1 - y0) * i / 5; y = Y(v)
        lab = f"{v:.3f}" if y1 - y0 < 5 else f"{v:.0f}"
        o.append(f'<line x1="{L}" x2="{W-R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e5e5"/><text x="{L-8}" y="{y+4:.1f}" text-anchor="end">{lab}</text>')
    for e in range(0, x1 + 1, 250):
        x = X(e); o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H-B}" stroke="#f0f0f0"/><text x="{x:.1f}" y="{H-B+18}" text-anchor="middle">{e}</text>')
    o.append(f'<text x="{(L+W-R)/2}" y="{H-12}" text-anchor="middle">epoch</text><text x="16" y="{(T+H-B)/2}" transform="rotate(-90 16 {(T+H-B)/2})" text-anchor="middle">{ylab}</text>')
    for i, (d, name, col) in enumerate(lines):
        pts = " ".join(f"{X(e):.1f},{Y(v):.1f}" for e, v in d.items())
        o.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.4" points="{pts}"/>')
        o.append(f'<line x1="{W-R+12}" x2="{W-R+32}" y1="{T+12+i*20}" y2="{T+12+i*20}" stroke="{col}" stroke-width="3"/><text x="{W-R+38}" y="{T+16+i*20}">{name}</text>')
    o.append("</svg>"); path.write_text("\n".join(o))

svg(out / "curves.svg", "Piper fine-tune on Intel Arc B70: mel loss per epoch (lower is better)",
    [(S["train_mel"], "train_mel", "#2b6cb0"), (S["val_mel"], "val_mel", "#c05621"), (S["val_vocoder_mel"], "val_vocoder_mel", "#2f855a")],
    "L1 mel loss", ymin=0.28, ymax=0.48)
svg(out / "speed.svg", "Seconds per epoch on the B70 (small spikes: validation every 5 epochs; tall: kernel compile after each restart)",
    [(speed, "s / epoch", "#6b46c1")], "seconds", ymin=0, ymax=60)
with (out / "windows.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["epochs", "train_mel", "val_mel", "val_vocoder_mel", "gap_val_mel_minus_train_mel", "median_s_per_epoch"])
    for b in range(0, max(S["train_mel"]) // 100 + 1):
        win = lambda d: [v for e, v in d.items() if b * 100 <= e < b * 100 + 100]
        m = {t: (sum(win(S[t])) / len(win(S[t])) if win(S[t]) else None) for t in S}
        sp = sorted(win(speed)); med = sp[len(sp) // 2] if sp else None
        f4 = lambda v: "" if v is None else f"{v:.4f}"
        w.writerow([f"{b*100}-{b*100+99}", f4(m["train_mel"]), f4(m["val_mel"]), f4(m["val_vocoder_mel"]),
                    f4(m["val_mel"] - m["train_mel"]) if m["val_mel"] and m["train_mel"] else "", "" if med is None else f"{med:.1f}"])
print((out / "windows.csv").read_text())
