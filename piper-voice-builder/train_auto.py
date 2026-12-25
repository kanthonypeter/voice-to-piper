"""Hardware-adaptive launcher for Piper training (piper1-gpl v1.9.x): fastest settings for the machine it runs on.

    python train_auto.py fit <piper LightningCLI args...> [--auto.KEY VALUE ...]

It detects the device (NVIDIA CUDA, AMD ROCm, Intel XPU, Apple MPS or CPU), its memory and the CPU cores,
picks known-good settings by rule, and (with --auto.probe on) times candidate settings on the user's own
data and records the fastest sane one in tuning.json. Any Piper/Lightning flag you pass yourself wins over
the automatic choice. 16-bit float (16-mixed) is never picked automatically: GAN training such as VITS tends to
overflow in fp16 later than a short probe can see. Ask for it with --auto.precision 16-mixed. Only the Intel XPU and CPU paths have been measured; CUDA, ROCm and MPS follow the
same rules but are untested (see PIPER_TRAINING_REVIEW.md, Part 2).

--auto options (all optional):
  probe       on|off      time candidates, write tuning.json, exit                         (off)
  tuning      PATH        tuning.json to write (probe) or to read (training)              (<root>/tuning.json)
  precision   auto|32-true|bf16-mixed|16-mixed                                              (auto: tuning, else 32-true)
  batch       auto|N      (auto: tuning, else 32 if memory allows, then 16, then 8; never below 16 on Intel XPU)
  workers     auto|N      data-loader workers
  pad         auto|on|off shape padding (on for XPU/ROCm/MPS, off for CUDA/CPU unless tuning says so)
  bucketing   auto|on|off Piper's length bucketing (auto: on)
  epochs      auto|N|passes:P|hours:H   schedule length when --trainer.max_epochs is not given
                          (auto: passes:75 when fine-tuning from --model.warmstart_ckpt or resuming, else passes:150)
  device      auto|gpu|cpu   train on the GPU (fails if none works) or the CPU; auto prefers a GPU   (auto)
  ckpt_every  N           write last.ckpt every N epochs and at the end of every part     (5)
  ckpt_minutes M        also write last.ckpt when M minutes passed since the last save   (10; 0 = off)
  stop_file   PATH        when this file appears: finish the current batch, save last.ckpt, exit 3 (pause)
  progress    PATH        JSON with stage, epoch, max_epochs, sec_per_epoch, updated every epoch
  val_every   N           validate every N epochs                                         (10)
  keep_best   N           also keep the N best checkpoints by val_mel (noisy; off)         (0)
  stop        on|off      plateau safety net after 60% of the schedule                    (on)
  fixed_val   on|off      score the same validation windows every time                    (on)
  threads     auto|N      CPU only: compute threads (auto: physical cores of one NUMA node)
  probe_batches N         batches per probe epoch                                          (60)
  dry         on|off      print the plan and exit                                          (off)
  size        auto|medium|small|medium16k|small16k   model size (auto: medium16k on CPU-only machines, else medium)

Model sizes (Piper's own presets; warm start copies every layer whose shape still matches). Measured on an 8-core
Xeon Bronze 3408U, fp32, batch 32, `slt` (1,417 clips): clips/s, epochs for 75 passes, est. hours, warm-start layers kept
  medium 2.06, 596, ~103 h, 784/784   medium16k 2.12, ~446, ~74 h, 784/784
  small  2.81, 596,  ~75 h, 188/784   small16k  2.85, ~446, ~55 h, 188/784
The small sizes re-learn the text encoder, flow and duration predictor from scratch, so they are likely to need more
epochs and are opt-in until a listening test says otherwise.
  medium     Piper medium, 22.05 kHz (the default everywhere except CPU-only)
  small      Piper x_low text encoder and flow (hidden 96, inter 96, filter 384), 22.05 kHz
  medium16k  Piper "low": medium layers at 16 kHz (fewer epochs for the same vocoder passes); the CPU-only default
  small16k   both. A 16 kHz preset replaces --model.sample_rate and uses its own cache
             folder (<cache_dir>-16k); --auto.size medium keeps 22.05 kHz on a CPU.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "16384")  # before oneDNN initialises
HERE = Path(__file__).resolve().parent

DEFAULTS = {"probe": "off", "tuning": "", "precision": "auto", "batch": "auto", "workers": "auto",
            "pad": "auto", "bucketing": "auto", "epochs": "auto", "ckpt_every": "5", "val_every": "10",
            "keep_best": "0", "stop": "on", "fixed_val": "on", "threads": "auto", "probe_batches": "60",
            "dry": "off", "role": "train", "size": "auto", "device": "auto", "stop_file": "", "progress": "",
            "ckpt_minutes": "10"}
# oneDNN 3.10.2 (torch 2.10 XPU) cannot build one fp32 backward convolution of Piper's period discriminator at batch
# <= 8 ("could not create a primitive", gpu/intel/conv/jit.cpp:155); batch 10+ and bf16 at any batch work (B70, 2026-12-18).
MIN_BATCH = {"xpu": 16}
# Measured on the B70: batch 32, fp32, clips up to 8.8 s held 14.4 GB. Scaled linearly for the batch rule.
GB_PER_CLIP = 14.4 / 32
# Data-loader workers hand batches over through /dev/shm. Docker's default 64 MB lost a batch on the B70 (2026-12-20,
# 51 clips of ~5.4 s, batch 16, 4 workers): the probe waited 25 min, idle. A worker holds ~2 batches; 1 GB covers
# 2 x batch 64 x ~8 MB for clips up to ~15 s. Fewer workers fit; 0 workers use no shared memory.
SHM_GB_PER_WORKER = 1.0
LOADER_TIMEOUT_S = 600  # a batch normally arrives in well under a second; past this it is lost, so stop with an error
SHM_HINT = ("not enough shared memory (/dev/shm) for the data loader. With Docker, add --shm-size 2g "
            "(or --ipc=host); otherwise free space in /dev/shm, then try again")
PRECISION_GAIN = 1.10   # switch precision only if this much faster (quality must still be checked by listening)
BATCH_GAIN = 1.15       # switch batch size only if this much faster (fewer steps per epoch)


def log(msg):
    print("AUTO:", msg, flush=True)


# ---------------------------------------------------------------- arguments
def split_argv(argv):
    auto, rest, i = dict(DEFAULTS), [], 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--auto."):
            key, _, val = a[7:].partition("=")
            if not _:
                i += 1
                if i >= len(argv):
                    raise SystemExit(f"--auto.{key} needs a value")
                val = argv[i]
            if key not in DEFAULTS:
                raise SystemExit(f"unknown option --auto.{key}")
            auto[key] = val
        else:
            rest.append(a)
        i += 1
    return auto, rest


def get_flag(args, name, default=None):
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def strip_flags(args, names):
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a in names:
            i += 2
            continue
        if any(a.startswith(n + "=") for n in names):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


# ---------------------------------------------------------------- detection
def _read(path, default=""):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def _cpulist(text):
    cpus = set()
    for part in filter(None, text.split(",")):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def detect_cpu():
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    flags = set()
    for line in _read("/proc/cpuinfo").splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            break
    # One logical CPU per physical core, grouped by NUMA node, inside our affinity.
    nodes = {}
    for n in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        nodes[int(n.name[4:])] = _cpulist(_read(n / "cpulist"))
    if not nodes:
        nodes = {0: set(allowed)}
    per_node = {}
    for node, cpus in nodes.items():
        seen, cores = set(), []
        for c in sorted(cpus & set(allowed)):
            key = (_read(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id", "0"),
                   _read(f"/sys/devices/system/cpu/cpu{c}/topology/core_id", str(c)))
            if key not in seen:
                seen.add(key)
                cores.append(c)
        if cores:
            per_node[node] = cores
    mem = {}
    for line in _read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable"):
            mem[k] = int(v.split()[0]) * 1024
    if not mem:  # macOS and others
        try:
            mem["MemTotal"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):
            pass
    return {"logical_allowed": len(allowed), "physical_by_node": per_node,
            "bf16": bool(flags & {"avx512_bf16", "amx_bf16"}), "amx": "amx_tile" in flags,
            "ram_total_gb": round(mem.get("MemTotal", 0) / 1e9, 1),
            "ram_available_gb": round(mem.get("MemAvailable", mem.get("MemTotal", 0)) / 1e9, 1)}


def shm_free_gb(path="/dev/shm"):
    """Free shared memory in GB, or None where there is no /dev/shm to measure (Windows, macOS)."""
    try:
        return round(shutil.disk_usage(path).free / 1e9, 2)
    except OSError:
        return None


def detect(torch, want="auto"):
    d = {"torch": torch.__version__, "cpu": detect_cpu(), "shm_gb": shm_free_gb()}
    if want not in ("auto", "gpu", "cpu"):
        raise SystemExit("--auto.device must be auto, gpu or cpu")
    if want == "cpu":
        d.update(kind="cpu", name="CPU", mem_gb=d["cpu"]["ram_available_gb"], bf16=d["cpu"]["bf16"], fp16_fast=False)
        return d
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        d.update(kind="rocm" if getattr(torch.version, "hip", None) else "cuda",
                 name=torch.cuda.get_device_name(0), mem_gb=round(total / 1e9, 1),
                 bf16=bool(torch.cuda.is_bf16_supported()),
                 fp16_fast=torch.cuda.get_device_capability(0) >= (7, 0) or bool(getattr(torch.version, "hip", None)))
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        p = torch.xpu.get_device_properties(0)
        d.update(kind="xpu", name=p.name, mem_gb=round(p.total_memory / 1e9, 1), bf16=True, fp16_fast=True)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        mem = torch.mps.recommended_max_memory() if hasattr(torch.mps, "recommended_max_memory") else 0
        d.update(kind="mps", name="Apple MPS", mem_gb=round(mem / 1e9, 1) or d["cpu"]["ram_total_gb"] / 2,
                 bf16=False, fp16_fast=False)
    elif want == "gpu":
        raise SystemExit("--auto.device gpu: PyTorch sees no usable GPU (run the installer's check, or use --auto.device cpu)")
    else:
        d.update(kind="cpu", name="CPU", mem_gb=d["cpu"]["ram_available_gb"], bf16=d["cpu"]["bf16"], fp16_fast=False)
    return d


# ---------------------------------------------------------------- dataset facts
def dataset_facts(args):
    """Clip count and mean clip length (in model samples), from Piper's cache if present, else the WAV headers."""
    sr = int(get_flag(args, "--model.sample_rate", 22050))
    csv_path = get_flag(args, "--data.csv_path")
    cache = get_flag(args, "--data.cache_dir")
    audio_dir = get_flag(args, "--data.audio_dir")
    if cache and list(Path(cache).glob("*.audio.pt"))[:1]:
        sizes = [p.stat().st_size for p in Path(cache).glob("*.audio.pt")]
        mean = (sum(sizes) / len(sizes) - 768) / 4  # float32 tensor in a torch.save zip (Piper's own estimate)
        return {"clips": len(sizes), "mean_samples": mean, "mean_seconds": round(mean / sr, 3), "source": "cache"}
    if csv_path and audio_dir:
        secs = []
        for line in Path(csv_path).read_text(encoding="utf-8").splitlines():
            utt = line.split("|", 1)[0]
            for cand in (Path(audio_dir) / utt, Path(audio_dir) / f"{utt}.wav"):
                if cand.is_file():
                    try:
                        with wave.open(str(cand)) as w:
                            secs.append(w.getnframes() / w.getframerate())
                    except (wave.Error, EOFError):
                        pass
                    break
        if secs:
            m = sum(secs) / len(secs)
            return {"clips": len(secs), "mean_samples": m * sr, "mean_seconds": round(m, 3), "source": "wav"}
    return None


# ---------------------------------------------------------------- model size presets
SIZES = {
    "medium": {},
    "small": {"--model.hidden_channels": 96, "--model.inter_channels": 96, "--model.filter_channels": 384},
    "medium16k": {"--model.sample_rate": 16000},
    "small16k": {"--model.hidden_channels": 96, "--model.inter_channels": 96, "--model.filter_channels": 384,
                 "--model.sample_rate": 16000},
}


def apply_size(auto, rest, kind):
    """Add the size preset's model flags (flags you passed win) and give a 16 kHz run its own cache folder."""
    size = auto["size"]
    if size == "asis":  # probe children: the parent already applied it
        return rest, get_flag(rest, "--auto-size-note", "asis")
    if size == "auto":
        size = "medium16k" if kind == "cpu" else "medium"  # measured: keeps the whole warm start, ~28% less CPU time
    if size not in SIZES:
        raise SystemExit(f"--auto.size must be one of {', '.join(SIZES)} or auto")
    out = list(rest)
    for flag, value in SIZES[size].items():
        if flag == "--model.sample_rate":  # part of the preset: replaces the launcher's 22050
            out = strip_flags(out, [flag]) + [flag, str(value)]
        elif get_flag(out, flag) is None:
            out += [flag, str(value)]
    if SIZES[size]:
        log(f"size {size}: " + "; ".join(f"{f} {get_flag(out, f)}" for f in SIZES[size]))
    sr = int(get_flag(out, "--model.sample_rate", 22050))
    cache = get_flag(out, "--data.cache_dir")
    if cache and sr != 22050 and not cache.rstrip("/").endswith(f"-{sr // 1000}k"):
        out = strip_flags(out, ["--data.cache_dir"]) + ["--data.cache_dir", cache.rstrip("/") + f"-{sr // 1000}k"]
    return out, size


# ---------------------------------------------------------------- rules
def physical_threads(cpu):
    nodes = cpu["physical_by_node"]
    return max(nodes.values(), key=len) if nodes else []


def rule_plan(dev, facts, val_split=0.1):
    kind = dev["kind"]
    n_train = int(facts["clips"] * (1 - val_split)) if facts else None
    cap = dev["mem_gb"] * 0.8
    batch = next((b for b in (32, 16, 8) if b * GB_PER_CLIP <= cap), 8)
    floor = MIN_BATCH.get(kind, 8)
    if n_train:  # keep at least ~20 optimiser steps per epoch
        while batch > floor and n_train // batch < 20:
            batch //= 2
    cores = len(physical_threads(dev["cpu"])) or dev["cpu"]["logical_allowed"]
    plan = {"device": kind, "precision": "32-true", "batch": batch,
            "workers": min(4, max(0, cores - 2)) if kind != "cpu" else min(2, max(0, cores // 4)),
            "pad": kind in ("xpu", "rocm", "mps"), "cudnn_benchmark": False, "bucketing": True,
            "threads": cores if kind == "cpu" else None, "source": "rules"}
    if batch < floor:  # memory allows less than this device's fp32 minimum; bf16 works at any batch (see MIN_BATCH)
        plan["precision"] = "bf16-mixed"
    return plan


def precision_candidates(dev):
    k = dev["kind"]
    if k in ("cuda", "rocm"):  # no 16-mixed: fp16 GAN training can overflow long after the probe ends
        return ["32-true"] + (["bf16-mixed"] if dev["bf16"] else [])
    if k == "xpu":
        return ["32-true", "bf16-mixed"]
    if k == "cpu":
        return ["32-true", "bf16-mixed"] if dev["bf16"] else ["32-true"]
    return ["32-true"]  # MPS: fp32 only


# ---------------------------------------------------------------- patches applied inside the training process
def install_fixed_validation(torch, seed=1234):
    """Score the same random segment windows at every validation, so val_mel moves only when the model does."""
    from piper_tts.train.vits.lightning import VitsModel
    orig = VitsModel.validation_step

    def validation_step(self, batch, batch_idx):
        dev = self.device
        kw = {"devices": [dev.index or 0], "device_type": dev.type} if dev.type in ("cuda", "xpu", "mps") else {"devices": []}
        try:
            ctx = torch.random.fork_rng(**kw)
            ctx.__enter__()
        except Exception:  # a backend without RNG forking: leave validation as Piper wrote it
            return orig(self, batch, batch_idx)
        try:
            torch.manual_seed(seed + batch_idx)
            return orig(self, batch, batch_idx)
        finally:
            ctx.__exit__(None, None, None)

    VitsModel.validation_step = validation_step


def install_longest_first():
    """Probe only: make the first batch of each epoch the longest clips, so a probe that fits will not run out of memory later."""
    from piper_tts.train.vits import dataset as ds
    orig = ds.VitsDataModule.train_dataloader

    class Prepend:
        def __init__(self, first, inner):
            self.first, self.inner = first, inner

        def __len__(self):
            return len(self.inner) + 1

        def __iter__(self):
            yield self.first
            yield from self.inner

    def train_dataloader(self):
        dl = orig(self)
        utts = [self.train_dataset.dataset.utts[i] for i in self.train_dataset.indices]
        size = [os.path.getsize(u.audio_norm_path) for u in utts]
        longest = sorted(range(len(size)), key=size.__getitem__, reverse=True)[: self.batch_size]
        return self._make_dataloader(self.train_dataset, batch_sampler=Prepend(longest, dl.batch_sampler))

    ds.VitsDataModule.train_dataloader = train_dataloader


def make_callbacks(torch, auto, root_hint):
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint

    def sync():
        for mod in ("cuda", "xpu", "mps"):
            m = getattr(torch, mod, None)
            try:
                if m is not None and (mod == "mps" or m.is_available()):
                    m.synchronize()
            except Exception:
                pass

    class ProbeMeter(Callback):
        def __init__(self, out):
            self.out, self.epochs, self.finite = out, [], True

        def on_train_epoch_start(self, trainer, pl_module):
            sync()
            self.t0, self.clips, self.batches = time.perf_counter(), 0, 0

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            self.clips += batch.phoneme_ids.size(0)
            self.batches += 1
            for k in ("loss_g", "loss_d"):
                v = trainer.callback_metrics.get(k)
                if v is not None and not math.isfinite(float(v)):
                    self.finite = False
                    trainer.should_stop = True

        def on_train_epoch_end(self, trainer, pl_module):
            sync()
            dt = time.perf_counter() - self.t0
            self.epochs.append({"epoch": trainer.current_epoch, "seconds": round(dt, 2), "clips": self.clips,
                                "batches": self.batches, "clips_per_s": round(self.clips / dt, 3)})
            log(f"probe epoch {trainer.current_epoch}: {dt:.1f} s, {self.clips / dt:.1f} clips/s")

        def on_train_end(self, trainer, pl_module):
            peak = None
            for mod in ("cuda", "xpu"):
                m = getattr(torch, mod, None)
                if m is not None and m.is_available():
                    peak = round(m.max_memory_reserved() / 1e9, 2)
            if peak is None and pl_module.device.type == "cpu":
                import resource
                peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 2)
            Path(self.out).write_text(json.dumps({"epochs": self.epochs, "finite": self.finite, "peak_gb": peak}))

    class Last(ModelCheckpoint):
        """last.ckpt every N epochs, every M minutes (slow machines), and always when a part ends (time limit,
        last epoch or pause)."""

        def __init__(self, *a, minutes=0.0, **k):
            super().__init__(*a, **k)
            self.minutes, self.saved_at = minutes, time.monotonic()
            self.frozen = False  # set by a pause: its mid-epoch save must not be overwritten on the way out

        def save_now(self, trainer):
            trainer.save_checkpoint(os.path.join(self.dirpath, "last.ckpt"))
            self.saved_at = time.monotonic()

        def _save_checkpoint(self, trainer, filepath):
            if self.frozen:
                return
            super()._save_checkpoint(trainer, filepath)
            self.saved_at = time.monotonic()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            if self.frozen:
                return
            if self.minutes and self.dirpath and time.monotonic() - self.saved_at >= self.minutes * 60:
                trainer.save_checkpoint(os.path.join(self.dirpath, "last.ckpt"))
                self.saved_at = time.monotonic()
                log(f"time-based save after {self.minutes:g} min (epoch {trainer.current_epoch}, batch {batch_idx})")

        def on_train_end(self, trainer, pl_module):
            super().on_train_end(trainer, pl_module)
            if self.dirpath and not self.frozen:
                trainer.save_checkpoint(os.path.join(self.dirpath, "last.ckpt"))

    class PlateauStop(Callback):
        """Safety net: after 60% of the schedule, stop when two 100-epoch windows in a row barely improved
        val_mel (< 0.002) and val_vocoder_mel (< 0.001). History survives resumes through the checkpoint."""

        def __init__(self, window=100, start=0.6, d_mel=0.002, d_voc=0.001, min_points=5):
            self.window, self.start, self.d_mel, self.d_voc, self.min_points = window, start, d_mel, d_voc, min_points
            self.hist, self.stopped = [], None

        def state_dict(self):
            return {"hist": self.hist, "stopped": self.stopped}

        def load_state_dict(self, state):
            self.hist, self.stopped = state.get("hist", []), state.get("stopped")

        def decide(self, epoch, max_epochs):
            if max_epochs <= 0 or epoch < self.start * max_epochs:
                return None
            w = self.window
            spans = [(epoch - 3 * w, epoch - 2 * w), (epoch - 2 * w, epoch - w), (epoch - w, epoch + 1)]
            means = []
            for lo, hi in spans:
                pts = [h for h in self.hist if lo <= h[0] < hi]
                if len(pts) < self.min_points:
                    return None
                means.append((sum(p[1] for p in pts) / len(pts), sum(p[2] for p in pts) / len(pts)))
            gains = [(means[i][0] - means[i + 1][0], means[i][1] - means[i + 1][1]) for i in (0, 1)]
            if all(g[0] < self.d_mel and g[1] < self.d_voc for g in gains):
                return {"epoch": epoch, "window_means": means, "gains": gains}
            return None

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            m, v = trainer.callback_metrics.get("val_mel"), trainer.callback_metrics.get("val_vocoder_mel")
            if m is None or v is None:
                return
            self.hist.append((trainer.current_epoch, float(m), float(v)))
            verdict = self.stopped or self.decide(trainer.current_epoch, trainer.max_epochs or -1)
            if verdict:
                self.stopped = verdict
                trainer.should_stop = True
                log(f"plateau stop at epoch {trainer.current_epoch}: {json.dumps(verdict)}")
                Path(trainer.default_root_dir, "PLATEAU_STOP.json").write_text(json.dumps(verdict, indent=2))

    class Control(Callback):
        """Pause on request (stop_file) and report progress (progress file) for an app."""

        def __init__(self, stop_file, progress):
            self.stop_file, self.progress = (Path(stop_file) if stop_file else None), (Path(progress) if progress else None)
            self.durations, self.checked, self.paused, self.last_end = [], 0.0, False, None

        def write(self, trainer, stage="training"):
            if not self.progress:
                return
            # Wall time from one epoch's end to the next, so validation and the checkpoint saves between epochs
            # count, averaged over this run (the first interval also holds start-up, so it is left out once there
            # are others). The last 3 epochs alone swung the app's time-left reading 2-3x around each validation.
            steady = self.durations[1:] or self.durations
            data = {"stage": stage, "epoch": trainer.current_epoch, "max_epochs": trainer.max_epochs,
                    "sec_per_epoch": round(sum(steady) / len(steady), 1) if steady else None, "updated": time.time()}
            tmp = self.progress.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(self.progress)

        def on_train_start(self, trainer, pl_module):
            self.last_end = time.monotonic()
            self.write(trainer)

        def on_train_epoch_end(self, trainer, pl_module):
            now = time.monotonic()
            self.durations.append(now - self.last_end)
            self.last_end = now
            self.write(trainer)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if self.stop_file and time.monotonic() - self.checked >= 1:
                self.checked = time.monotonic()
                if self.stop_file.exists() and not self.paused:
                    self.paused = True
                    # Save here, mid-epoch: Lightning then resumes at the next batch of this epoch. Stopping first
                    # closed the epoch early and saved it as finished, so the rest of it was skipped.
                    last = next((c for c in trainer.callbacks if isinstance(c, Last) and c.dirpath), None)
                    if last:
                        last.save_now(trainer)
                        last.frozen = True
                    trainer.should_stop = True
                    log(f"pause requested ({self.stop_file}): saved after batch {batch_idx} of epoch {trainer.current_epoch}")

    def factory():
        if auto["role"] == "probe-child":
            return [ProbeMeter(os.environ["AUTO_PROBE_OUT"])]
        cbs = [Last(monitor=None, save_top_k=1, every_n_epochs=int(auto["ckpt_every"]), filename="last",
                    enable_version_counter=False, minutes=float(auto["ckpt_minutes"])),
               Control(auto["stop_file"], auto["progress"])]
        if int(auto["keep_best"]) > 0:
            cbs.append(ModelCheckpoint(monitor="val_mel", mode="min", save_top_k=int(auto["keep_best"]),
                                       filename="epoch={epoch}-val_mel={val_mel:.4f}", auto_insert_metric_name=False))
        if auto["stop"] == "on":
            cbs.append(PlateauStop())
        return cbs

    return factory


def install_loader_timeout(torch, seconds):
    """Give every data loader with workers a timeout, so a lost batch stops training with an error, not a hang."""
    DL = torch.utils.data.DataLoader
    if getattr(DL, "_auto_timeout", None):
        return
    orig = DL.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        if self.num_workers > 0 and not self.timeout:
            self.timeout = seconds

    DL.__init__ = init
    DL._auto_timeout = seconds


def loader_failure_hint(exc):
    """A plain explanation for the data-loader failures that low shared memory causes, else None."""
    msg = str(exc)
    if "DataLoader timed out" in msg or "shared memory" in msg or "Bus error" in msg:
        return SHM_HINT
    return None


# ---------------------------------------------------------------- probe orchestration
CHILD_DROP = ["--ckpt_path", "--trainer.max_time", "--trainer.max_epochs", "--trainer.check_val_every_n_epoch",
              "--trainer.default_root_dir", "--data.config_path", "--data.batch_size", "--trainer.precision",
              "--data.num_workers", "--data.length_bucketing", "--trainer.limit_train_batches",
              "--trainer.limit_val_batches", "--trainer.num_sanity_val_steps", "--trainer.logger",
              "--trainer.enable_checkpointing"]


def run_child(rest, cand, root, probe_batches):
    tag = f"{cand.get('size', 'medium')}-{cand['precision']}-b{cand['batch']}-pad{int(cand['pad'])}"
    d = root / "probe" / tag
    shutil.rmtree(d, ignore_errors=True)  # a probe stopped by Pause starts over; Lightning will not reuse its folder
    d.mkdir(parents=True)
    out = d / "meter.json"
    args = strip_flags(rest, CHILD_DROP) + [
        "--trainer.max_epochs", "2", "--trainer.limit_train_batches", str(probe_batches),
        "--trainer.limit_val_batches", "0", "--trainer.num_sanity_val_steps", "0", "--trainer.logger", "false",
        "--trainer.enable_checkpointing", "false",
        "--trainer.default_root_dir", str(d), "--data.config_path", str(d / "config.json"),
        "--auto.role", "probe-child", "--auto.precision", cand["precision"], "--auto.batch", str(cand["batch"]),
        "--auto.pad", "on" if cand["pad"] else "off", "--auto.workers", str(cand["workers"]),
        "--auto.bucketing", "on" if cand["bucketing"] else "off", "--auto.threads", str(cand["threads"] or "auto"),
        "--auto.epochs", "2", "--auto.size", "asis",
        "--auto.device", "cpu" if cand["device"] == "cpu" else "gpu"]
    env = dict(os.environ, AUTO_PROBE_OUT=str(out))
    t = time.monotonic()
    with open(d / "child.log", "w") as fh:
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *args], env=env,
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    res = dict(cand, tag=tag, returncode=rc, wall_s=round(time.monotonic() - t, 1))
    if rc == 0 and out.is_file():
        m = json.loads(out.read_text())
        res.update(finite=m["finite"], peak_gb=m["peak_gb"], epochs=m["epochs"])
        res["clips_per_s"] = m["epochs"][-1]["clips_per_s"] if m["epochs"] else None
    else:
        tail = (d / "child.log").read_text(errors="replace")[-1500:]
        res.update(finite=False, clips_per_s=None, error_tail=tail)
    log(f"probe {tag}: rc={rc} clips/s={res.get('clips_per_s')} peak={res.get('peak_gb')} GB finite={res.get('finite')}")
    return res


def ok(r, dev):
    return r.get("clips_per_s") and r.get("finite") and (r.get("peak_gb") is None or r["peak_gb"] <= dev["mem_gb"] * 0.9)


def probe(auto, rest, dev, facts, plan, root):
    pb = int(auto["probe_batches"])
    results = []
    base = dict(plan)
    # 1. precision at the rule batch size
    precs = precision_candidates(dev) if auto["precision"] == "auto" else [plan["precision"]]  # fixed by you: time only that
    for prec in precs:
        results.append(run_child(rest, dict(base, precision=prec), root, pb))
    fp32 = next((r for r in results if r["precision"] == precs[0] and ok(r, dev)), None)
    if not fp32:
        why = [ln for r in results for ln in r.get("error_tail", "").splitlines() if ln.startswith("AUTO: error: ")]
        if why:
            log(why[0][len("AUTO: "):])  # the child's explanation, for the app to show
        raise SystemExit("probe: the baseline candidate failed" + (f" ({why[0][len('AUTO: error: '):]})" if why else "")
                         + "; see the probe/*/child.log files")
    best = fp32
    for r in results:
        if ok(r, dev) and r is not fp32 and r["clips_per_s"] >= PRECISION_GAIN * fp32["clips_per_s"] \
                and r["clips_per_s"] > best["clips_per_s"]:
            best = r
    # 2. shape padding where it is uncertain (CUDA: needs cudnn.benchmark; MPS/ROCm: check it is not a loss)
    if dev["kind"] in ("cuda", "rocm", "mps"):
        alt = dict({k: best[k] for k in plan}, pad=not best["pad"])
        alt["cudnn_benchmark"] = dev["kind"] == "cuda" and alt["pad"]
        r = run_child(rest, alt, root, pb)
        results.append(r)
        if ok(r, dev) and r["clips_per_s"] >= 1.05 * best["clips_per_s"]:
            best = r
    # 3. batch size, half and double, with the winning precision and padding
    n_train = int(facts["clips"] * 0.9) if facts else 10**9
    for b in ((best["batch"] // 2, best["batch"] * 2) if auto["batch"] == "auto" else ()):
        if b < MIN_BATCH.get(dev["kind"], 8) or b > 64 or n_train // b < 20 or b * GB_PER_CLIP > dev["mem_gb"] * 0.95:  # a probe that runs out of memory is simply rejected
            continue
        r = run_child(rest, dict({k: best[k] for k in plan}, batch=b), root, pb)
        results.append(r)
        if ok(r, dev) and r["clips_per_s"] >= BATCH_GAIN * best["clips_per_s"]:
            best = r
    choice = {k: best[k] for k in plan}
    choice["source"] = "probe"
    n = n_train if facts else None
    sec_epoch = round(n / best["clips_per_s"], 1) if n else None
    return {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "device": dev, "dataset": facts, "rules": plan,
            "results": results, "choice": choice, "train_seconds_per_epoch": sec_epoch,
            "note": "Speed only. A precision or batch change still needs the quality check (val_mel, M6 scores, listening)."}


# ---------------------------------------------------------------- main
def resolve(auto, rest, dev, facts):
    plan = rule_plan(dev, facts)
    tuning_path = Path(auto["tuning"]) if auto["tuning"] else None
    if auto["role"] == "train" and auto["probe"] != "on" and tuning_path and tuning_path.is_file():
        t = json.loads(tuning_path.read_text())
        made_size = (t.get("dataset") or {}).get("size", "medium")
        this_size = (facts or {}).get("size", "medium")
        if t["device"]["kind"] != dev["kind"] or made_size != this_size:
            log(f"ignoring {tuning_path}: made on {t['device']['kind']}/{made_size}, this is {dev['kind']}/{this_size}")
        else:
            plan.update(t["choice"])
            plan["tuning_seconds_per_epoch"] = t.get("train_seconds_per_epoch")
    for key, conv in (("precision", str), ("batch", int), ("workers", int), ("threads", int)):
        if auto[key] != "auto":
            plan[key] = conv(auto[key])
    for key in ("pad", "bucketing"):
        if auto[key] != "auto":
            plan[key] = auto[key] == "on"
    shm = dev.get("shm_gb")
    if auto["workers"] == "auto" and shm is not None and plan["workers"] * SHM_GB_PER_WORKER > shm:
        fit = int(shm // SHM_GB_PER_WORKER)
        log(f"only {shm} GB free in /dev/shm: {fit} data-loader workers instead of {plan['workers']} (slower loading)")
        plan["workers"] = fit
    if dev["kind"] == "cuda" and plan["pad"] and auto["role"] == "probe-child":
        plan["cudnn_benchmark"] = True
    return plan


def earlier_epochs(root):
    """The epoch count a run started with (auto_plan.json in its folder), so a resume keeps the same schedule."""
    try:
        flags = json.loads((Path(root) / "auto_plan.json").read_text())["added_flags"]
    except (OSError, ValueError, KeyError):
        return None
    return next((int(f.split()[1]) for f in flags if f.startswith("--trainer.max_epochs ")), None)


def epochs_for(auto, plan, facts, rest):
    spec = auto["epochs"]
    if spec == "auto":
        # Piper warns below ~150 vocoder passes. 75 was enough when fine-tuning from a trained voice (B70 slt test,
        # 2026-12-18: same scores and one listener heard no difference); training from scratch has no such evidence.
        # A resume (--ckpt_path) says nothing about how the run started; main() reuses its earlier epoch count.
        tuned = get_flag(rest, "--model.warmstart_ckpt")
        spec = "passes:75" if tuned else "passes:150"
        log(f"schedule {spec} ({'fine-tuning' if tuned else 'no warm start: training from scratch'})")
    seg = int(get_flag(rest, "--model.segment_size", 8192))
    if spec.isdigit():
        return int(spec), None
    kind, _, val = spec.partition(":")
    if not facts:
        raise SystemExit("cannot size the schedule: no dataset facts; pass --trainer.max_epochs")
    per_epoch_passes = seg / facts["mean_samples"]
    if kind == "passes":
        return max(1, round(float(val) / per_epoch_passes)), None
    if kind == "hours":
        spe = plan.get("tuning_seconds_per_epoch")
        if not spe:
            raise SystemExit("--auto.epochs hours:H needs a tuning.json from --auto.probe on")
        spe *= 1 + 0.3 / int(auto["val_every"])  # measured: a validation pass costs ~30% of a training epoch
        e = int(float(val) * 3600 / spe)
        if e * per_epoch_passes < 50:
            log(f"warning: {e} epochs is only ~{e * per_epoch_passes:.0f} vocoder passes; quality will suffer below ~50-75")
        return e, round(spe, 1)
    raise SystemExit(f"bad --auto.epochs {spec}")


def main():
    auto, rest = split_argv(sys.argv[1:])
    if not rest or rest[0] != "fit":
        raise SystemExit("usage: train_auto.py fit <piper args> [--auto.KEY VALUE ...]")
    import torch

    dev = detect(torch, auto["device"])
    rest, size = apply_size(auto, rest, dev["kind"])
    facts = dataset_facts(rest)
    if facts:
        facts["size"] = size
    root = Path(get_flag(rest, "--trainer.default_root_dir", "."))
    if not auto["tuning"]:
        auto["tuning"] = str(root / "tuning.json")
    plan = resolve(auto, rest, dev, facts)
    plan["size"] = size

    if auto["probe"] == "on":
        root.mkdir(parents=True, exist_ok=True)
        log(f"device {dev['kind']} ({dev['name']}, {dev['mem_gb']} GB); dataset {facts}")
        report = probe(auto, rest, dev, facts, plan, root)
        Path(auto["tuning"]).write_text(json.dumps(report, indent=2))
        log(f"choice {report['choice']}; ~{report['train_seconds_per_epoch']} s per training epoch; wrote {auto['tuning']}")
        return

    args = list(rest)
    added = []

    def add(flag, value):
        if get_flag(args, flag) is None:
            args.extend([flag, str(value)])
            added.append(f"{flag} {value}")

    accel = {"xpu": "xpu", "cuda": "gpu", "rocm": "gpu", "mps": "mps", "cpu": "cpu"}[dev["kind"]]
    add("--trainer.accelerator", accel)
    add("--trainer.devices", 1)
    add("--trainer.precision", plan["precision"])
    add("--data.batch_size", plan["batch"])
    add("--data.num_workers", plan["workers"])
    add("--data.length_bucketing", str(plan["bucketing"]).lower())
    if auto["role"] == "train":
        add("--trainer.check_val_every_n_epoch", auto["val_every"])
        if get_flag(args, "--trainer.max_epochs") is None:
            e = earlier_epochs(root) if get_flag(rest, "--ckpt_path") else None
            if e:
                log(f"resuming: keeping the {e}-epoch schedule this run started with")
            else:
                e, spe = epochs_for(auto, plan, facts, rest)
                plan["planned_seconds_per_epoch"] = spe
            add("--trainer.max_epochs", e)
    if facts and get_flag(args, "--trainer.max_epochs"):
        seg = int(get_flag(args, "--model.segment_size", 8192))
        plan["vocoder_passes"] = round(int(get_flag(args, "--trainer.max_epochs")) * seg / facts["mean_samples"])

    summary = {"device": dev, "dataset": facts, "plan": plan, "added_flags": added, "auto": auto}
    if auto["role"] == "train":
        log("plan " + json.dumps(plan))
        log("added " + "; ".join(added))
    if auto["dry"] == "on":
        print(json.dumps(summary, indent=2))
        return
    if auto["role"] == "train":
        root.mkdir(parents=True, exist_ok=True)
        (root / "auto_plan.json").write_text(json.dumps(summary, indent=2))

    # Device-specific set-up before Piper loads.
    os.environ["PIPER_XPU_PAD_PHONEMES"] = os.environ.get("PIPER_XPU_PAD_PHONEMES", "16") if plan["pad"] else "0"
    os.environ["PIPER_XPU_PAD_FRAMES"] = os.environ.get("PIPER_XPU_PAD_FRAMES", "32") if plan["pad"] else "0"
    sys.path.insert(0, str(HERE))
    import train_xpu  # noqa: F401  registers the xpu accelerator; installs shape padding when enabled
    if plan.get("cudnn_benchmark"):
        torch.backends.cudnn.benchmark = True
    if dev["kind"] == "cpu":
        cores = physical_threads(dev["cpu"])
        n = plan["threads"] or len(cores) or 1
        if cores and hasattr(os, "sched_setaffinity") and n <= len(cores):
            os.sched_setaffinity(0, cores[:n])  # one thread per physical core, one NUMA node
        torch.set_num_threads(n)

    from piper_tts.train import __main__ as piper_main
    if auto["fixed_val"] == "on":
        install_fixed_validation(torch)
    if auto["role"] == "probe-child":
        install_longest_first()
    piper_main._default_callbacks = make_callbacks(torch, auto, root)
    install_loader_timeout(torch, LOADER_TIMEOUT_S)
    sys.argv = ["piper_tts.train (train_auto)", *args]
    try:
        piper_main.main()
    except RuntimeError as e:
        hint = loader_failure_hint(e)
        if not hint:
            raise
        log("error: " + hint)
        raise SystemExit(1) from e
    if auto["role"] == "train" and auto["stop_file"] and Path(auto["stop_file"]).exists():
        if auto["progress"]:
            prog = Path(auto["progress"])
            data = json.loads(prog.read_text()) if prog.exists() else {}
            tmp = prog.with_suffix(".tmp")  # the app reads this file while it is written
            tmp.write_text(json.dumps(dict(data, stage="paused", updated=time.time())))
            tmp.replace(prog)
        log("paused; run the same command again to resume")
        sys.exit(PAUSED_EXIT)


PAUSED_EXIT = 3


if __name__ == "__main__":
    main()
