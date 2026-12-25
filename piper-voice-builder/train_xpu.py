"""Run piper1-gpl training (python -m piper_tts.train) on an Intel XPU (Arc / B70).

Lightning 2.6 has no XPU accelerator. This wrapper, without changing Piper's code:
  1. registers an "xpu" accelerator (use --trainer.accelerator xpu --trainer.devices 1);
  2. makes Lightning's single-device strategy use xpu:0 (it falls back to "cpu" for any
     accelerator it does not know);
  3. lets --trainer.precision bf16-mixed autocast on "xpu" (Lightning hard-codes "cuda");
  4. stops oneDNN recompiling GPU convolution kernels for every batch.

Why 4: oneDNN JIT-compiles a GPU kernel per convolution *shape*. Piper pads each batch to its
longest clip, so nearly every batch has new lengths, and profiling showed ~94% of the main
thread's convolution time inside dnnl primitive creation while the B70 sat ~50% idle.
The fix rounds the padded phoneme / spectrogram / audio lengths up to fixed steps, so a small
set of shapes repeats, and enlarges oneDNN's primitive cache so they all stay compiled.
Piper builds its masks from x.size(2) and stores the true lengths, so extra padding is masked
exactly like the padding it already adds. Steps (env, 0 disables):
  PIPER_XPU_PAD_PHONEMES (default 16), PIPER_XPU_PAD_FRAMES (default 32; hop 256 samples).
All other arguments go straight to Piper's LightningCLI.
"""
import dataclasses
import os
import sys

# Must be set before oneDNN initialises (default capacity is 1024 primitives).
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "16384")
PAD_PHONEMES = int(os.environ.get("PIPER_XPU_PAD_PHONEMES", "16"))
PAD_FRAMES = int(os.environ.get("PIPER_XPU_PAD_FRAMES", "32"))
HOP = int(os.environ.get("PIPER_XPU_HOP", "256"))

import torch
from lightning.pytorch.accelerators import Accelerator, AcceleratorRegistry
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import SingleDeviceStrategy
from lightning.pytorch.trainer.connectors import accelerator_connector as ac


class XPUAccelerator(Accelerator):
    def setup_device(self, device: torch.device) -> None:
        if device.type != "xpu":
            raise ValueError(f"Device should be xpu, got {device}")
        torch.xpu.set_device(device)

    def teardown(self) -> None:
        torch.xpu.empty_cache()

    @staticmethod
    def parse_devices(devices):
        if devices in (None, "auto", -1, "-1"):
            return list(range(torch.xpu.device_count()))
        if isinstance(devices, (int, str)):
            return list(range(int(devices)))
        return [int(d) for d in devices]

    @staticmethod
    def get_parallel_devices(devices):
        return [torch.device("xpu", i) for i in devices]

    @staticmethod
    def auto_device_count() -> int:
        return torch.xpu.device_count()

    @staticmethod
    def is_available() -> bool:
        return torch.xpu.is_available()

    def get_device_stats(self, device):
        return {"xpu_memory_allocated_MiB": torch.xpu.memory_allocated(device) / 2**20,
                "xpu_max_memory_allocated_MiB": torch.xpu.max_memory_allocated(device) / 2**20}

    @classmethod
    def name(cls) -> str:
        return "xpu"

    @classmethod
    def register_accelerators(cls, registry) -> None:
        registry.register("xpu", cls, description="Intel XPU via torch.xpu")


XPUAccelerator.register_accelerators(AcceleratorRegistry)

_orig_choose = ac._AcceleratorConnector._choose_strategy
_orig_precision = ac._AcceleratorConnector._check_and_init_precision


def _choose_strategy(self):
    if self._accelerator_flag == "xpu" or isinstance(self._accelerator_flag, XPUAccelerator):
        if len(self._parallel_devices) != 1:
            raise ValueError("train_xpu.py supports exactly one XPU device")
        return SingleDeviceStrategy(device=self._parallel_devices[0])
    return _orig_choose(self)


def _check_and_init_precision(self):
    if (self._accelerator_flag == "xpu" and self._precision_plugin_flag is None
            and self._precision_flag in ("bf16-mixed",)):
        return MixedPrecision("bf16-mixed", "xpu")
    if self._accelerator_flag == "xpu" and self._precision_flag == "16-mixed":
        raise ValueError("Use bf16-mixed or 32-true on XPU")
    return _orig_precision(self)


ac._AcceleratorConnector._choose_strategy = _choose_strategy
ac._AcceleratorConnector._check_and_init_precision = _check_and_init_precision


def _round_up(n: int, step: int) -> int:
    return n if step <= 0 else -(-n // step) * step


def _pad_last(t, length: int):
    extra = length - t.size(-1)
    return t if extra <= 0 else torch.nn.functional.pad(t, (0, extra))


def bucket_batch(batch):
    """Pad a collated Piper Batch to bucketed lengths (true lengths are untouched)."""
    frames = _round_up(batch.spectrograms.size(-1), PAD_FRAMES)
    return dataclasses.replace(
        batch,
        phoneme_ids=_pad_last(batch.phoneme_ids, _round_up(batch.phoneme_ids.size(-1), PAD_PHONEMES)),
        spectrograms=_pad_last(batch.spectrograms, frames),
        audios=_pad_last(batch.audios, max(batch.audios.size(-1), frames * HOP)),
    )


def install_bucketing():
    from piper_tts.train.vits import dataset as ds

    orig = ds.UtteranceCollate.__call__
    if getattr(orig, "_xpu_bucketed", False):
        return

    def __call__(self, utterances):
        return bucket_batch(orig(self, utterances))

    __call__._xpu_bucketed = True
    ds.UtteranceCollate.__call__ = __call__


if PAD_PHONEMES or PAD_FRAMES:
    install_bucketing()

if __name__ == "__main__":
    from piper_tts.train.__main__ import main

    sys.argv[0] = "piper_tts.train (xpu wrapper)"
    main()
