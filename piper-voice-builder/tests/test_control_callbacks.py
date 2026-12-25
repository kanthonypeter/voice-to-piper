"""The app's Pause and its time-left reading, through the engine's own callbacks (found in the 2026-12-19 sandboxes).

1. Resume skipped the rest of the paused epoch: the pause stopped Lightning, which closed the epoch early and saved
   the checkpoint as if it had finished. Saving at the pause itself makes Lightning carry on in the same epoch with
   the steps that were left. (Lightning cannot fast-forward an ordinary data loader, so those steps are a fresh draw
   from Piper's shuffled loader.)
2. The time-left reading jumped (1164 s, then 2825 s): it averaged only the last 3 epochs, timed from each epoch's
   start to its end, so a validation epoch swung it and the checkpoint saves between epochs were never counted.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
L = pytest.importorskip("lightning")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import train_auto as ta  # noqa: E402


def callbacks(tmp_path, **over):
    auto = dict(ta.DEFAULTS, stop_file=str(tmp_path / "pause.flag"), progress=str(tmp_path / "progress.json"),
                stop="off", ckpt_minutes="0", role="train", **over)
    return ta.make_callbacks(torch, auto, tmp_path)()


# ------------------------------------------------------------------------------------------- 1. pause and resume
class Tiny(L.LightningModule):
    def __init__(self, seen):
        super().__init__()
        self.layer, self.seen = torch.nn.Linear(2, 1), seen

    def training_step(self, batch, i):
        self.seen.append((self.current_epoch, i))
        return self.layer(batch[0]).sum()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), 0.01)


def fit(tmp_path, seen, ckpt=None):
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(10, 2)), batch_size=1)
    trainer = L.Trainer(max_epochs=2, default_root_dir=str(tmp_path), logger=False, enable_progress_bar=False,
                        enable_model_summary=False, callbacks=callbacks(tmp_path))
    trainer.fit(Tiny(seen), data, ckpt_path=ckpt)
    return trainer


def test_resume_carries_on_inside_the_paused_epoch(tmp_path):
    (tmp_path / "pause.flag").write_text("pause")  # Pause pressed: the first batch is the last one before it
    before = []
    fit(tmp_path, before)
    assert before == [(0, 0)]
    (tmp_path / "pause.flag").unlink()
    after = []
    trainer = fit(tmp_path, after, ckpt=str(tmp_path / "checkpoints" / "last.ckpt"))
    assert after[0] == (0, 1), f"resumed at {after[0]}, not the next batch of the paused epoch"
    assert len(before) + len(after) == 20, "every step of both epochs ran once"
    assert trainer.current_epoch == 2


# ------------------------------------------------------------------------------------------- 2. time left
def test_the_seconds_per_epoch_reading_is_steady(tmp_path, monkeypatch):
    """9 epochs of 3 s, then one with validation (20 s) followed by a 10 s checkpoint save, twice over."""
    control = next(c for c in callbacks(tmp_path) if type(c).__name__ == "Control")
    clock = [0.0]
    monkeypatch.setattr(ta.time, "monotonic", lambda: clock[0])
    trainer = SimpleNamespace(current_epoch=0, max_epochs=500, callbacks=[control])
    control.on_train_start(trainer, None)
    readings = []
    for epoch in range(20):
        trainer.current_epoch = epoch
        slow = epoch % 10 == 9
        control.on_train_epoch_start(trainer, None)
        clock[0] += 20 if slow else 3
        control.on_train_epoch_end(trainer, None)
        clock[0] += 10 if slow else 0  # the save runs after the progress callback
        readings.append(json.loads((tmp_path / "progress.json").read_text())["sec_per_epoch"])
    true_mean = (9 * 3 + 30) / 10
    assert all(0.5 * true_mean <= r <= 1.5 * true_mean for r in readings[4:]), readings
    assert abs(readings[-1] - true_mean) <= 0.2 * true_mean, readings
