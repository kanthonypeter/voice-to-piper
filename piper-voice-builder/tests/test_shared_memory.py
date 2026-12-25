"""Low shared memory (/dev/shm) must not hang training.

Found on the B70 GPU sandbox (2026-12-20): Docker gives a container 64 MB of /dev/shm. With 51 clips of ~5.4 s, the
data-loader workers could not hand a batch to the trainer ("unable to allocate shared memory"); the batch was lost
and the speed probe waited for it for 25 minutes with the machine idle and no error on the page.
"""
import time

import pytest

import train_auto as ta

CPU = {"physical_by_node": {}, "logical_allowed": 8}


def _dev(shm_gb):
    return {"kind": "xpu", "mem_gb": 32, "cpu": CPU, "shm_gb": shm_gb}


def test_free_shared_memory_is_measured(tmp_path):
    assert ta.shm_free_gb(tmp_path) > 0
    assert ta.shm_free_gb(tmp_path / "missing") is None  # no /dev/shm (Windows, macOS): nothing to limit


def test_a_docker_sized_dev_shm_turns_the_workers_off():
    plan = ta.resolve(dict(ta.DEFAULTS), ["fit"], _dev(0.06), {"clips": 51})
    assert plan["workers"] == 0


def test_workers_are_cut_to_what_shared_memory_holds():
    plan = ta.resolve(dict(ta.DEFAULTS), ["fit"], _dev(2.5), {"clips": 1400})
    assert plan["workers"] == 2


def test_plenty_of_shared_memory_or_none_to_measure_changes_nothing():
    for shm in (64.0, None):
        assert ta.resolve(dict(ta.DEFAULTS), ["fit"], _dev(shm), {"clips": 1400})["workers"] == 4


def test_workers_you_ask_for_are_kept():
    auto = dict(ta.DEFAULTS, workers="4")
    assert ta.resolve(auto, ["fit"], _dev(0.06), {"clips": 51})["workers"] == 4


def test_a_saved_tuning_does_not_bring_back_workers_that_no_longer_fit(tmp_path):
    tuning = tmp_path / "tuning.json"
    tuning.write_text('{"device": {"kind": "xpu"}, "dataset": {"size": "medium"}, "choice": {"workers": 4}}')
    auto = dict(ta.DEFAULTS, tuning=str(tuning))
    assert ta.resolve(auto, ["fit"], _dev(0.06), {"clips": 51, "size": "medium"})["workers"] == 0


def test_shared_memory_errors_get_a_plain_explanation():
    for msg in ("DataLoader timed out after 600 seconds",
                "unable to allocate shared memory(shm) for file </torch_318_1_4>",
                "DataLoader worker (pid 42) is killed by signal: Bus error. It is possible that dataloader's workers "
                "are out of shared memory."):
        hint = ta.loader_failure_hint(RuntimeError(msg))
        assert hint and "shared memory" in hint and "--shm-size" in hint
    assert ta.loader_failure_hint(RuntimeError("CUDA out of memory")) is None


class _LostBatch:
    """Batch 1 never arrives, like a batch whose worker could not put it in shared memory."""

    def __len__(self):
        return 4

    def __getitem__(self, i):
        if i == 1:
            time.sleep(60)
        return i


def test_a_lost_batch_ends_with_an_error_instead_of_waiting_forever():
    torch = pytest.importorskip("torch")
    ta.install_loader_timeout(torch, 2)
    loader = torch.utils.data.DataLoader(_LostBatch(), batch_size=1, num_workers=1)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        list(loader)
    assert time.monotonic() - started < 30
    assert torch.utils.data.DataLoader(_LostBatch(), num_workers=0).timeout == 0  # no workers: nothing to wait for


def test_a_failed_probe_passes_on_the_childs_explanation(tmp_path, monkeypatch):
    tail = "Traceback ...\nRuntimeError: DataLoader timed out\nAUTO: error: not enough shared memory (--shm-size)\n"
    monkeypatch.setattr(ta, "run_child", lambda *a: dict(a[1], clips_per_s=None, finite=False, error_tail=tail))
    dev = dict(_dev(0.06), bf16=True)
    plan = ta.rule_plan(dev, {"clips": 51})
    with pytest.raises(SystemExit, match="not enough shared memory"):
        ta.probe(dict(ta.DEFAULTS), ["fit"], dev, {"clips": 51}, plan, tmp_path)
