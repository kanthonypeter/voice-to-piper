# piper-voice-builder

**Dataset in, Piper `.onnx` voice out, on whatever GPU or CPU you have.**

[Piper](https://github.com/OHF-Voice/piper1-gpl) makes small, fast text-to-speech voices (a `.onnx` file plus its
`.onnx.json`) that run on a Raspberry Pi and in Home Assistant. Training one normally means hand-tuning PyTorch
Lightning for an NVIDIA card. This repo wraps Piper v1.9.2's own trainer, unmodified, so that you:

1. **install** once (`install.sh` finds your GPU, checks its driver and your access to it, and installs the matching
   PyTorch build; it never installs drivers);
2. **choose** to train on the GPU or the CPU;
3. **check** that every Python package is present and the device really computes (`pvb.py check`);
4. **start** (`pvb.py build`): it times a few settings on your own data, trains, exports the voice on the CPU in fp32
   with Piper's own exporter, names it the stock way and speaks a few test lines with it.

## Do you need this tool?

A Piper voice is a ~63 MB file that speaks on a Raspberry Pi, in Home Assistant or on any CPU, about a second per
sentence. Making one takes hours of training. If the voice is only for you, on a PC with a good GPU, and never has to
run on small devices, a zero-shot cloning engine (OmniVoice, Qwen3-TTS, Chatterbox and others) speaks in a voice from
a short reference clip with no training at all, but it needs that GPU and gigabytes of model every time it talks.

This tool only trains Piper voices. Any engine, or real recordings, can make the dataset it trains on. Check the
engine's licence: some (OmniVoice's weights, for example) are non-commercial, and a voice trained on their output may
carry those terms. Pass `--source`, `--data-license` and `--consent` to `build`, and they are written into a
`MODEL_CARD.md` next to the voice.

## Quick start (Linux)

Needs Python 3.10-3.14 with its `venv` module and C headers, `git`, a C compiler, `make` and CMake (Debian/Ubuntu:
`sudo apt install python3-venv python3-dev git build-essential cmake`), about 8 GB of disk for the environment on a
GPU (2 GB for CPU only), and your GPU's own driver if you train on it: for an Intel Arc GPU, Intel's compute runtime
and graphics compiler (Ubuntu 26.04: `sudo apt install libze-intel-gpu1 libze1 intel-opencl-icd`). The installer
checks these first and lists everything missing with one command to fix it; it never installs drivers or system
packages itself. Tested in fresh Ubuntu 24.04 (CPU) and Ubuntu 26.04 + B70 (GPU, Python 3.14) containers,
and on a Google Colab Tesla T4 (Python 3.13). If your Python is not the distribution's default, the packages carry its version
(`python3.13-venv`); the installer names the right ones.

```bash
git clone https://github.com/kanthonypeter/voice-to-piper.git
cd voice-to-piper/piper-voice-builder
./install.sh                       # asks: GPU or CPU (or pass --device gpu / --device cpu)
.venv/bin/python pvb.py fetch-base  # 846 MB LJSpeech medium checkpoint to fine-tune from (public domain)
.venv/bin/python pvb.py build ~/datasets/myvoice --name myvoice
```

The result is `voices/myvoice/en_US-myvoice-medium.onnx` and `.onnx.json` (or `-low` for a 16 kHz CPU build).
Stop it at any time; the same `build` command resumes from the newest checkpoint with the same schedule.

To fine-tune from another voice, pass `--base FILE.ckpt`: a single-speaker Piper *medium* training checkpoint. `build` first compares its layers with the LJSpeech base and stops if they do not all fit (Piper's warm start would quietly start the rest from nothing); `--force-base` trains anyway. Load only a checkpoint you trust (a `.ckpt` can run code), and check its licence: `MODEL_CARD.md` records the file and its sha256 but cannot know its terms. Other languages and Piper's *high* or *low* checkpoints are untested.

A dataset is a folder with `metadata.csv` (one `clip_id|text` per line) and `wav/clip_id.wav`, the LJSpeech layout
Piper expects. More audio is better; under 30 minutes gives a weaker voice. Making the dataset (recording someone,
or generating clips with a cloning TTS) is outside this tool; whatever you use, have the speaker's consent.

| | Tested | Notes |
|---|---|---|
| Intel Arc GPU (XPU) | yes: Arc Pro B70 32 GB, Ubuntu 26.04 | needs Intel's compute runtime (Level Zero); `train_xpu.py` supplies the Lightning pieces Intel lacks |
| CPU (x86-64 Linux) | yes: Xeon Bronze 3408U (8 cores), i7 | slow: about 3 days per voice on 8 cores even at 16 kHz |
| NVIDIA (CUDA 12.8 build) | yes: Tesla T4 16 GB on Google Colab, driver 580, Python 3.13 | one Quick voice (497 epochs, 67 min); other cards and drivers not tried |
| AMD (ROCm 7.1 build) | written, not tested | no AMD card here |
| Apple silicon (MPS) | written, not tested | no Mac here |

`PVB_TORCH_INDEX=<url> ./install.sh` picks another PyTorch build (for example an older CUDA).

## What `build` does

| Step | What happens |
|---|---|
| 1. Check | Imports every package, compares versions with the tested ones, runs a small convolution forward and backward on the chosen device and compares it with the CPU |
| 2. Dataset | Every clip in `metadata.csv` exists and reads; at least 50 clips |
| 3. Plan | On a GPU, times precision and batch-size candidates on your data (5-10 min) and keeps the fastest that stays finite. Sizes the run in passes over your audio: 75 when fine-tuning from a base checkpoint, 150 from scratch (Piper's own guidance) |
| 4. Train | `train_auto.py` → Piper's trainer; a checkpoint every 5 epochs, validation every 10 |
| 5. Export | Piper's exporter on the CPU in fp32 (opset 15, no simplification or quantisation): `<lang>-<name>-<quality>.onnx` + `.onnx.json` |
| 6. Smoke test | Speaks four fixed lines; fails on silence, clipping or a wrong sample rate. A pass means it loads and speaks, not that it sounds right: listen |
| 7. Card | `MODEL_CARD.md`: data source, its licence, consent, base checkpoint, size, device, smoke-test result |

Model sizes: `medium` (22.05 kHz, the default on a GPU), `medium16k` (Piper's "low" quality, 16 kHz, the default on a
CPU: about 28% less CPU time, keeps the whole warm start), `small` / `small16k` (faster, but re-learn most layers;
opt in with `--size`). 16-bit float training is never picked automatically on NVIDIA or AMD: GAN training like
Piper's tends to overflow in fp16 later than a short probe can see.

A medium voice loads and speaks in Home Assistant 2026.12.4 with wyoming-piper 2.5.7 (2027-01-02, containers).
Not yet checked: Home Assistant OS, a Raspberry Pi, and the oldest Piper and
`onnxruntime` versions that load them.

## How it was made (Intel Arc and the speed-up)

Tested setup for the Intel numbers below:

| Item | Version |
| --- | --- |
| GPU | Intel Arc Pro B70 32 GB (Battlemage), Linux `xe` driver |
| OS | Ubuntu 26.04.1, kernel 7.0.0-44 |
| Intel compute runtime | `libze-intel-gpu1` 26.05.37020.3, Level Zero loader `libze1` 1.28.2, `intel-opencl-icd` 26.05.37020.3 (brings the graphics compiler `libigc2` 2.28.4) |
| Python / PyTorch | 3.12.16, `torch 2.10.0+xpu` (from download.pytorch.org/whl/xpu) |
| Trainer | piper1-gpl **v1.9.2** (commit `d38c23a6`), `lightning 2.6.6`, `onnxruntime 1.32.0`, `librosa 0.11.0` |
| Starting voice | `rhasspy/piper-checkpoints` `en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt`, sha256 `ab7e5b8d…a1cd` (matches Hugging Face) |

## Problems and fixes (all in `train_xpu.py`; Piper's code untouched)

| Problem | Symptom | Fix |
| --- | --- | --- |
| Lightning 2.6 has no XPU accelerator (`cpu`, `cuda`, `mps`, `tpu` only) | `--trainer.accelerator xpu` is rejected | Register an `XPUAccelerator` (`torch.xpu`) under the name `xpu` |
| Lightning picks `SingleDeviceStrategy(device="cpu")` for any accelerator it doesn't recognise | **Trains silently on the CPU** even with a custom accelerator | Override `_choose_strategy` to use `xpu:0` |
| Lightning's `bf16-mixed` autocasts on `"cuda"` | Wrong autocast device | Use `MixedPrecision("bf16-mixed", "xpu")` |
| Lightning 2.6 made `Accelerator.name()` abstract | `TypeError: Can't instantiate abstract class XPUAccelerator` | Implement `name()` |
| **oneDNN recompiles a GPU convolution kernel for every new tensor shape**, and Piper pads each batch to its own longest clip | ~100 s per epoch, B70 compute idle ~53%, one CPU core at ~93% | Round padded lengths up to fixed steps + raise `ONEDNN_PRIMITIVE_CACHE_CAPACITY` (below) |

### How the bottleneck was found

`py-spy` on the live training process (Python, then `--native`):

- ~41% of main-thread samples were inside `Conv1d._conv_forward` / `ConvTranspose1d.forward`, although the
  maths runs on the GPU;
- **94% of that** was in `dnnl_primitive_create → gen_fwd_t::create_primitive`, oneDNN JIT-building GPU code.

oneDNN caches compiled kernels by shape. Piper's `LengthBucketSampler` groups similar lengths, but
`UtteranceCollate` still pads each batch to its exact longest member, so nearly every batch is a new shape.

### The fix

`bucket_batch()` pads phonemes to a multiple of 16, spectrogram frames to a multiple of 32 (0.37 s) and audio to
`frames × 256`, after Piper's own collation. True lengths are unchanged, and Piper builds every training mask
from `x.size(2)`, so the extra padding is masked exactly like the padding Piper already adds.
`ONEDNN_PRIMITIVE_CACHE_CAPACITY` is raised from 1024 to 16384 so all the shapes stay compiled.
Steps: `PIPER_XPU_PAD_PHONEMES`, `PIPER_XPU_PAD_FRAMES` (0 disables).

`tools/check_bucketing.py` runs real cached batches through the text encoder, posterior encoder, flow, monotonic
alignment and duration sum with Piper's padding and with bucketed padding: **difference exactly 0** on every
real position (6 batches, 8 clips each, CPU).

## Results (1,287 clips, 0.94 h of audio, batch 32, fp32, fine-tuned from Lessac medium)

| | v1 wrapper (no bucketing) | With bucketing |
| --- | --- | --- |
| Epoch 0 (compiles each shape once) | 1:40 | 1:32 |
| Training time per later epoch | 92–98 s | **25–28 s** |
| Per epoch with validation every epoch | 107–112 s | 32–34 s |
| B70 compute busy (`gt0/gtidle/idle_residency_ms`) | 47% | 86% (94% validating every 5 epochs) |
| `val_vocoder_mel` after epochs 1 / 2 / 3 (lower is better) | 0.528 / 0.494 / 0.486 | 0.526 / 0.491 / 0.483 |
| GPU memory | ~14.7 GiB | — |

`bf16-mixed` trained correctly but was no faster with the v1 wrapper (the bottleneck was on the CPU); not
re-tested since. Piper's guide puts ~2,000 epochs on a voice of under 5 h: about 16 h on the B70 at 28 s per
epoch, versus ~60 h before the fix.

Exported voices: 63 MB `.onnx`; Piper speaks a sentence in ~0.8 s wall time on 4 CPU cores including Python
start-up.

**110-epoch run.** Started with the v1 wrapper, stopped after epoch 19 and resumed with bucketing
(`--ckpt_path`, validation every 5 epochs): epochs 20–109 took 43.7 min, 25 s each after the compile epoch.
`val_vocoder_mel` 0.384 → 0.360; best `val_mel` 0.3773. Whisper base transcribed 4 held-out sentences word for
word at 60 and 110 epochs except one word at 110 ("locked" → "loft"). Listening at 60 epochs: clearly closer to
the Kokoro target, one word ("read") slightly off. Listening at 110 epochs: pending.

## The Kokoro → Piper test

The dataset scripts for this test ran on our own server and are not part of this copy.

1. 1,300 sentences: 720 Harvard sentences, 80 home-assistant phrases, 500 lines from five Project
   Gutenberg books (seed 20261216).
2. Voicebox speaks each with `kokoro:af_heart` (CPU, ~0.7 s per sentence) and transcribes it with
   Whisper base.
3. A filter drops clips with word error rate > 0.34 or an outlier speaking rate. 13 dropped; nearly all were
   Whisper formatting ("350", "junkyard"), not Kokoro errors. 1,022 of 1,300 matched word for word.
4. Training on the B70.
5. `tools/compare.py`: export to ONNX, speak 4 held-out sentences, build target → before → after clips.

Listening is the acceptance test. Whisper scores and `val_mel` are not.

## Does it sound like the target? (speaker similarity)

`tools/speaker_sim.py` scores voices with SpeechBrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`, Apache-2.0, CPU): the
voiceprint is the mean embedding of 30 real clips of the target, and each version gets the mean cosine of its
clips to it. Kokoro `af_heart`, 4 held-out sentences each:

| Version | Similarity |
| --- | --- |
| `af_heart` itself, held-out sentences (ceiling) | 0.830 |
| Lessac (starting voice) | 0.137 |
| Piper after 3 / 20 / 60 / 110 epochs | 0.602 / 0.833 / 0.848 / **0.869** |
| Other female Kokoro voice (`af_bella`) | 0.626 |
| Male Kokoro voice (`am_adam`) | 0.012 |

## Which cloning engine to train from

Four real dataset speakers were cloned with five Voicebox engines on the B70, from clean and phone-quality samples.
Qwen3-TTS (1.7B or 0.6B) came closest to the real speaker (92–94% of the real-recording ceiling) and had the lowest
word errors. A phone-quality sample cost every engine more than the engine choice did. The test also needed a fix
so Chatterbox's CUDA-saved weights load on Intel XPU.
Not yet listened to.

## Long run to 2,000 epochs

6 chained 4-hour runs, 15.5 hours, about 26 s per epoch throughout. Validation loss flattened after about epoch 1,000.
A listening/transcript comparison of epochs 965, 1,442 and 2,000 found no gain past 965.
![loss curves](docs/curves.svg)

Pitfall: `--trainer.max_time` is cumulative over resumes, so a resumed part's own limit is the total minus the
time already trained.

## Hardware-adaptive training: `train_auto.py`

The goal: the fastest Piper training a given machine can do, picked by measuring rather than guessing.
`train_auto.py fit <Piper's usual arguments>` wraps `train_xpu.py` and:

1. **Detects** the device (CUDA, ROCm, Intel XPU, Apple MPS or CPU), its memory, CPU cores per NUMA node and bf16
   support, and drafts settings from rules.
2. **Probes** (once per machine and dataset, a few minutes): short timed runs of the candidates (precision, padding,
   batch ×½/×2), keeping a change only if it is clearly faster (precision ≥1.10×, batch ≥1.15×) and the losses stay finite.
3. **Writes `tuning.json`** with what it measured and chose, and reuses it until the device or model size changes.
4. **Sizes the run** by data passes instead of a fixed epoch count (75 vocoder passes when fine-tuning, 150 from scratch), checkpoints every 5
   epochs, validates every 10 on a fixed seed, and can stop on a plateau.

Model-size presets for slow machines: `medium` (default on a GPU), `medium16k` (default on a CPU: keeps all 784
warm-start layers, ~25% fewer samples per second of audio), `small` and `small16k` (faster, but keep only 188 of 784
warm-start layers).

Measured probes:

| Machine | Candidate | Clips/s | Peak memory | Chosen |
|---|---|---|---|---|
| Intel Arc Pro B70 (32 GB) | fp32, batch 32 | 47.0 | 13.4 GB | |
| | **bf16-mixed, batch 32** | **62.9** | 9.1 GB | yes (1.34×) |
| | bf16-mixed, batch 16 | 30.4 | 5.6 GB | |
| Xeon Bronze 3408U, 8 cores, CPU only | fp32, batch 32 | 2.06 | 15.6 GB | yes |
| | bf16-mixed, batch 32 | 2.10 | 10.7 GB | no (+2% < 10%) |
| | fp32, batch 16 | 1.94 | | no |

First full run on the B70 (CMU ARCTIC `slt`, 1,400 Qwen3-TTS 1.7B clips): the probe took 6 minutes; training ran at
19.6 s per epoch including validation (the same data at fp32 took 28.7 s), and the run was sized at 596 epochs
instead of 1,000. It finished within one 4-hour run: **3 h 13 min in total against ~8 h 20 min** for the hand-set run.

| `slt`, same data and warm start | Hand-set: fp32, 1,000 epochs | `train_auto`: bf16, 596 epochs |
|---|---|---|
| Time on the B70 | ~8 h 20 min | **3 h 13 min** |
| Voice similarity to the real speaker (ECAPA, 8 held-out lines) | 0.744 | **0.744** |
| Word error, held-out lines / Grandma lines (Whisper) | 6.2% / 0% | **6.4% / 0%** |
| Final `val_vocoder_mel` | 0.311 | 0.323 |

The measured scores are the same within noise. The vocoder loss ends a little higher after fewer epochs, but in a
side-by-side listen (one listener) the two voices sounded the same.

The plateau stop was replayed on both finished 1,000-epoch voices and never fired (the vocoder loss was still
falling), so it is a safety net; the time saving comes from the faster epochs and the shorter schedule.

Run once on CUDA (a Tesla T4: 120 own clips, 497 epochs in 67 min); not yet on ROCm or Apple GPUs.

**Shared memory (containers).** Data-loader workers hand batches to the trainer through `/dev/shm`. Docker gives a
container 64 MB unless told otherwise; on the B70 (51 clips of ~5.4 s) that lost a batch and the speed
probe waited 25 minutes with no error. `train_auto` now allows one worker per 1 GB free in `/dev/shm` (0 workers use
none; on the B70 the probe was no slower: 29.3 and 33.8 clips/s with 0 workers in 64 MB, 28.6 and 32.5 with 4), and a
batch that does not arrive within 10 minutes stops training with "not enough shared memory … --shm-size" instead of
a hang. In Docker, `--shm-size 2g` allows two workers and `4g` (or `--ipc=host`) all four.

`medium16k` on the same `slt` data (B70, for comparison): 433 epochs, **2 h 20 min**; voice similarity 0.734
(22 kHz: 0.744), word error 6.4% on held-out lines (same) and 4.8% on the Grandma lines (one misheard phrase). The
similarity model works at 16 kHz, so it cannot hear the missing top band; in a side-by-side listen (one listener)
it sounded the same as 22 kHz, so `medium16k` stays the CPU default.

## Limitations

- One GPU only (no multi-GPU training).
- Tested on one voice (Kokoro `af_heart`) and one base (Lessac medium). Lessac's recordings have their own
  licence (CSTR Blizzard 2013), not checked for redistribution.
- Trained on Qwen3-TTS clones of two dataset voices (M6). A voice only gets as close to the real person as its
  clone did: for DailyTalk speaker 0 Piper matched its Qwen teacher exactly (0.556 vs 0.559 same-sentence similarity).
- `bf16-mixed` is faster on the B70 (1.34× in the probe) and scored and sounded the same as fp32 on one voice
  (`slt`, one listener). A second voice is still to do.
- The 75-pass schedule is below Piper's own warning level (~150). It was enough when fine-tuning from a trained
  voice (one voice, one listener); a from-scratch run uses 150.
- Licence: GPL-3.0-or-later (see `LICENSE`), the same as Piper (piper-tts 1.9.2 declares GPL-3.0-or-later), which this wrapper imports.

## Files

| Path | What it is |
|---|---|
| `install.sh` | hardware detection, GPU or CPU choice, PyTorch + Piper install into `.venv`, then the check |
| `pvb.py` | `check`, `fetch-base`, `build`, `export`, `test` |
| `train_auto.py` | hardware-adaptive launcher for Piper's trainer (detect, probe, plan, callbacks) |
| `train_xpu.py` | Intel XPU support for Lightning and the shape-bucketing fix |
| `tools/` | `check_bucketing.py` (equivalence test), `speaker_sim.py` (ECAPA similarity), `plateau_replay.py`, `plot_metrics.py`, `tb_export.py`, `compare.py` |
| `docs/` | loss and speed plots of the 2,000-epoch run |
