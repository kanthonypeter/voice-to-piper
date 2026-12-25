"""Planning rules that need no Piper or GPU (fast)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import train_auto as ta  # noqa: E402

CPU = {"physical_by_node": {}, "logical_allowed": 8}


def test_small_xpu_uses_bf16_rather_than_a_batch_too_small_for_fp32():
    """oneDNN cannot build Piper's fp32 backward convolution at batch <= 8 on XPU; bf16 works at any batch."""
    plan = ta.rule_plan({"kind": "xpu", "mem_gb": 8, "cpu": CPU}, {"clips": 300})
    assert plan["batch"] < ta.MIN_BATCH["xpu"]
    assert plan["precision"] == "bf16-mixed"


def test_large_xpu_keeps_fp32():
    plan = ta.rule_plan({"kind": "xpu", "mem_gb": 32, "cpu": CPU}, {"clips": 1400})
    assert plan["batch"] >= ta.MIN_BATCH["xpu"] and plan["precision"] == "32-true"


FACTS = {"clips": 300, "mean_samples": 22050 * 3.0}


def test_resuming_a_from_scratch_run_keeps_the_from_scratch_schedule():
    auto = dict(ta.DEFAULTS)
    scratch = ta.epochs_for(auto, {}, FACTS, ["fit"])[0]
    resumed = ta.epochs_for(auto, {}, FACTS, ["fit", "--ckpt_path", "/run/last.ckpt"])[0]
    assert resumed == scratch


def test_fine_tuning_gets_the_shorter_schedule():
    auto = dict(ta.DEFAULTS)
    scratch = ta.epochs_for(auto, {}, FACTS, ["fit"])[0]
    tuned = ta.epochs_for(auto, {}, FACTS, ["fit", "--model.warmstart_ckpt", "/bases/lj.ckpt"])[0]
    assert abs(tuned * 2 - scratch) <= 1  # 75 vs 150 passes, rounded to whole epochs


def test_a_resume_reuses_the_epoch_count_it_started_with(tmp_path):
    (tmp_path / "auto_plan.json").write_text(json.dumps({"added_flags": ["--data.batch_size 16",
                                                                         "--trainer.max_epochs 446"]}))
    assert ta.earlier_epochs(tmp_path) == 446
    assert ta.earlier_epochs(tmp_path / "missing") is None
