"""Replay train_auto.py's plateau-stop rule on a finished or running Piper run's TensorBoard logs (CPU only).

    python plateau_replay.py RUN_PARTS_GLOB MAX_EPOCHS
    e.g. python plateau_replay.py 'runs/myvoice-p*' 1000

Prints, for every validation point after 60% of the schedule, the three 100-epoch window means and whether
the rule would stop there. The rule is train_auto.PlateauStop.decide, imported unchanged.
"""
import bisect
import glob
import sys
import types

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load(pattern):
    hist = {}
    for f in sorted(glob.glob(pattern.rstrip("/") + "/lightning_logs/*/events.*")):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        if not {"epoch", "val_mel", "val_vocoder_mel"} <= set(tags):
            continue
        ep = sorted((e.step, int(e.value)) for e in ea.Scalars("epoch"))
        steps = [s for s, _ in ep]
        voc = {e.step: e.value for e in ea.Scalars("val_vocoder_mel")}
        for e in ea.Scalars("val_mel"):
            i = bisect.bisect_right(steps, e.step) - 1
            if i >= 0 and e.step in voc:
                hist[ep[i][1]] = (ep[i][1], e.value, voc[e.step])
    return [hist[k] for k in sorted(hist)]


def plateau_class():
    # Build PlateauStop exactly as train_auto.py does, without importing torch or Lightning.
    import ast
    from pathlib import Path

    src = Path(__file__).with_name("train_auto.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "PlateauStop")
    fn.bases = []
    mod = ast.Module(body=[fn], type_ignores=[])
    ns = {"json": __import__("json"), "Path": Path, "log": print}
    exec(compile(mod, "PlateauStop", "exec"), ns)
    return ns["PlateauStop"]


def main():
    pattern, max_epochs = sys.argv[1], int(sys.argv[2])
    hist = load(pattern)
    if not hist:
        raise SystemExit("no val_mel/val_vocoder_mel points found")
    rule = plateau_class()()
    print(f"{len(hist)} validation points, epochs {hist[0][0]}-{hist[-1][0]}, schedule {max_epochs}")
    stop = None
    for epoch, mel, voc in hist:
        rule.hist.append((epoch, mel, voc))
        verdict = rule.decide(epoch, max_epochs)
        if (epoch >= rule.start * max_epochs and (epoch + 1) % 50 == 0) or verdict:
            if True:
                w = []
                for lo, hi in ((epoch - 300, epoch - 200), (epoch - 200, epoch - 100), (epoch - 100, epoch + 1)):
                    pts = [h for h in rule.hist if lo <= h[0] < hi]
                    if pts:
                        w.append(f"{sum(p[1] for p in pts) / len(pts):.4f}/{sum(p[2] for p in pts) / len(pts):.4f}")
                print(f"epoch {epoch}: windows val_mel/val_vocoder_mel {' -> '.join(w)}  {'STOP' if verdict else ''}")
        if verdict and stop is None:
            stop = verdict
            break
    print("rule would stop at epoch", stop["epoch"] if stop else "never (ran to the end of the logs)")


if __name__ == "__main__":
    main()
