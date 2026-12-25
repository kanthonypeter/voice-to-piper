"""tb_export.py OUT.csv EVENTS... : every scalar Lightning logged (tag, step, epoch, wall time) to one CSV.
The "part" column is the events file's path relative to the folder all of them share."""
import csv, os, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS
rows = []
root = os.path.commonpath([os.path.dirname(os.path.abspath(p)) for p in sys.argv[2:]])
for path in sys.argv[2:]:
    part = os.path.relpath(os.path.abspath(path), root)
    ea = EventAccumulator(path, size_guidance={SCALARS: 0, "images": 1, "audio": 1, "histograms": 1, "tensors": 1})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    ep = {e.step: int(e.value) for e in ea.Scalars("epoch")} if "epoch" in tags else {}
    for t in tags:
        for e in ea.Scalars(t):
            rows.append((t, e.step, ep.get(e.step, ""), round(e.wall_time, 3), e.value, part))
    print(part, len(tags), "tags:", ", ".join(tags), file=sys.stderr)
rows.sort(key=lambda r: (r[3], r[0]))
with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["tag", "step", "epoch", "wall_time_unix", "value", "part"]); w.writerows(rows)
print(len(rows), "rows", file=sys.stderr)
