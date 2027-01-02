#!/usr/bin/env python3
"""piper-voice-builder: dataset in, Piper .onnx voice out, on your GPU or your CPU.

    python pvb.py check [--device gpu|cpu]
    python pvb.py fetch-base [--dest bases]
    python pvb.py build DATASET_DIR --name NAME [--device gpu|cpu] [options]
    python pvb.py export CHECKPOINT CONFIG_JSON OUT.onnx
    python pvb.py test VOICE.onnx [--out DIR]

check       Verifies the Python packages are present and the chosen device really computes.
fetch-base  Downloads the LJSpeech medium Piper checkpoint (846 MB, public domain) to fine-tune from.
build       check -> dataset check -> train (train_auto.py) -> export (.onnx + .onnx.json) -> smoke test.
            DATASET_DIR holds metadata.csv ("clip_id|text" per line) and wav/ (clip_id.wav).
            Stop it any time: run the same command again and it resumes from the newest checkpoint.
export      Exports a checkpoint on the CPU in fp32 (whatever device trained it), with Piper's own exporter.
test        Speaks fixed lines with the exported voice; checks it is not silent or clipped; times each line.
"""
import argparse
import array
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTED = {"torch": "2.10.0", "lightning": "2.6.6", "piper-tts": "1.9.2"}
BASES = {
    "ljspeech-medium": {
        "url": "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/en/en_US/ljspeech/medium/lj-med_1000.ckpt",
        "file": "lj-med_1000.ckpt", "bytes": 845889993,
        "sha256": "dcf2449bdbdaad09256a08dfac211c59f6b36ce8d3f244fd844a9eb1d7384c7c",
        "espeak": "en-us", "note": "LJ Speech, public domain; trained from scratch for 1000 epochs by Bryce Beattie",
    },
}
# Every layer name and shape of the LJSpeech medium base: Piper's medium and medium16k sizes keep all 784 of them.
BASE_LAYOUT = HERE / "base_layout" / "ljspeech-medium.json"
# Piper's quality labels: what each size preset is called in a stock voice file name.
QUALITY = {"medium": "medium", "medium16k": "low", "small16k": "x_low", "small": "small"}
TEST_LINES = [
    "The quick brown fox jumps over the lazy dog.",
    "Grandma called to say she will visit on Saturday around noon.",
    "Is it bedtime already?",
    "Turn on the kitchen lights and set the timer for ten minutes.",
]


def say(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------- check
def _version(dist):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


# Builds a trainer and an empty model through Lightning's command line, as Piper's training does, and trains nothing.
START_TRAINER = """
from lightning.pytorch import LightningModule
from lightning.pytorch.cli import LightningCLI
LightningCLI(LightningModule, run=False, save_config_callback=None, args=[
    "--trainer.accelerator=cpu", "--trainer.logger=false", "--trainer.enable_checkpointing=false"])
"""


def check(device="auto", quiet=False):
    """Return (ok, facts). Prints one line per check."""
    rows, ok = [], True

    def row(name, good, detail):
        nonlocal ok
        rows.append((name, "ok" if good is True else ("WARN" if good is None else "FAIL"), detail))
        ok = ok and good is not False

    row("python", (3, 10) <= sys.version_info[:2] <= (3, 14), sys.version.split()[0])
    mods = {"torch": "torch", "lightning": "lightning", "jsonargparse": "jsonargparse", "onnx": "onnx",
            "onnxruntime": "onnxruntime", "librosa": "librosa", "piper_tts": "piper-tts"}
    for mod, dist in mods.items():
        try:
            importlib.import_module(mod)
            v = _version(dist)
            pinned = TESTED.get(dist)
            good = True if not pinned or (v or "").split("+")[0] == pinned else None
            row(mod, good, (v or "?") + ("" if good else f" (tested with {pinned})"))
        except Exception as exc:
            row(mod, False, f"cannot import: {type(exc).__name__}: {exc}".strip()[:160])
    try:
        from piper_tts.train.vits.monotonic_align import maximum_path  # noqa: F401
        row("monotonic_align", True, "C extension built")
    except Exception as exc:
        row("monotonic_align", False, f"not built ({exc}); run install.sh again")
    try:
        from piper_tts.phonemize_espeak import EspeakPhonemizer
        ph = EspeakPhonemizer().phonemize("en-us", "Hello world.")
        row("espeak-ng", bool(ph and ph[0]), "phonemized 'Hello world.' -> " + "".join(ph[0])[:30])
    except Exception as exc:
        row("espeak-ng", False, f"{type(exc).__name__}: {exc}"[:160])

    # Importing the packages is not enough: a new release of one can still break the command line training runs on.
    r = subprocess.run([sys.executable, "-c", START_TRAINER], capture_output=True, text=True)
    row("training command", r.returncode == 0,
        "starts" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["no output"])[-1][:160])

    facts = {}
    try:
        import torch
        facts = device_test(torch, device)
        row("device", facts["ok"], facts["detail"])
    except ImportError:
        row("device", False, "torch missing")
    if not quiet or not ok:
        w = max(len(r[0]) for r in rows)
        for name, status, detail in rows:
            say(f"  {name:<{w}}  {status:<4}  {detail}")
        say("Check: " + ("passed" if ok else "FAILED (fix the FAIL lines, or run install.sh again)"))
    return ok, facts


def device_test(torch, want):
    """Run a small convolution forward and backward on the device, as training would."""
    kind = "cpu"
    if want != "cpu":
        if torch.cuda.is_available():
            kind = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            kind = "xpu"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            kind = "mps"
        elif want == "gpu":
            return {"ok": False, "kind": None, "detail": "no GPU visible to PyTorch " + torch.__version__ +
                    " (driver, access, or the CPU build of PyTorch is installed)"}
    if kind == "xpu":
        sys.path.insert(0, str(HERE))
        import train_xpu  # noqa: F401  registers Lightning's xpu accelerator
    dev = torch.device(kind)
    name = {"cuda": lambda: torch.cuda.get_device_name(0), "xpu": lambda: torch.xpu.get_device_properties(0).name,
            "mps": lambda: "Apple MPS", "cpu": lambda: f"CPU ({os.cpu_count()} logical cores)"}[kind]()
    try:
        torch.manual_seed(0)
        conv = torch.nn.Conv1d(192, 192, 5, padding=2).to(dev)
        x = torch.randn(4, 192, 400, device=dev, requires_grad=True)
        t = time.perf_counter()
        for _ in range(3):
            y = conv(x)
            y.square().mean().backward()
        if kind in ("cuda", "xpu"):
            getattr(torch, kind).synchronize()
        ms = (time.perf_counter() - t) * 1000 / 3
        ref = torch.nn.functional.conv1d(x.detach().cpu(), conv.weight.detach().cpu(), conv.bias.detach().cpu(), padding=2)
        err = (y.detach().float().cpu() - ref).abs().max().item()
        good = math.isfinite(err) and err < 1e-2
        bf16 = ""
        if kind != "cpu" and kind != "mps":
            with torch.autocast(device_type=kind, dtype=torch.bfloat16):
                yb = conv(x)
            bf16 = ", bf16 ok" if torch.isfinite(yb.float()).all().item() else ", bf16 gives non-finite values"
        return {"ok": good, "kind": kind, "name": name,
                "detail": f"{kind}: {name}; conv forward+backward {ms:.1f} ms, max error vs CPU {err:.1e}{bf16}"}
    except Exception as exc:
        return {"ok": False, "kind": kind, "detail": f"{kind}: {name}: {type(exc).__name__}: {exc}"[:200]}


# ---------------------------------------------------------------------------------------------- dataset
def check_dataset(d):
    d = Path(d)
    meta, wavs = d / "metadata.csv", d / "wav"
    if not meta.is_file() or not wavs.is_dir():
        raise SystemExit(f"{d}: needs metadata.csv and a wav/ folder (LJSpeech layout)")
    n, missing, secs, rates, empty = 0, [], 0.0, {}, 0
    for line in meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) < 2 or not parts[-1].strip():
            empty += 1
            continue
        n += 1
        f = wavs / (parts[0] if parts[0].endswith(".wav") else parts[0] + ".wav")
        if not f.is_file():
            missing.append(parts[0])
            continue
        try:
            with wave.open(str(f)) as w:
                secs += w.getnframes() / w.getframerate()
                rates[w.getframerate()] = rates.get(w.getframerate(), 0) + 1
        except (wave.Error, EOFError) as exc:
            missing.append(f"{parts[0]} ({exc})")
    say(f"Dataset: {n} clips, {secs / 3600:.2f} h of audio, sample rates {rates}")
    if missing:
        raise SystemExit(f"{len(missing)} clips listed in metadata.csv are missing or unreadable, e.g. {missing[:3]}")
    if empty:
        raise SystemExit(f"{empty} lines in metadata.csv have no text")
    if n < 50:
        raise SystemExit("fewer than 50 clips: too little to train a voice")
    if secs < 30 * 60:
        say("  note: under 30 minutes of audio; expect a weaker voice")
    return {"clips": n, "hours": round(secs / 3600, 3)}


# ---------------------------------------------------------------------------------------------- base checkpoint
RETRIES, RETRY_WAIT_S = 5, 10  # a dropped download carries on from where it stopped


def fetch_base(dest, name="ljspeech-medium"):
    b = BASES[name]
    dest = Path(dest) / name
    dest.mkdir(parents=True, exist_ok=True)
    f = dest / b["file"]
    if f.is_file() and f.stat().st_size == b["bytes"] and sha256(f) == b["sha256"]:
        say(f"{f} already present and verified")
        return f
    free = shutil.disk_usage(dest).free
    if free < b["bytes"] * 1.2:
        raise SystemExit(f"not enough disk space in {dest}: {free / 1e9:.1f} GB free, need {b['bytes'] / 1e9:.1f} GB")
    say(f"Downloading {b['url']} ({b['bytes'] / 1e6:.0f} MB)")
    tmp = f.with_suffix(".part")
    size = lambda: tmp.stat().st_size if tmp.exists() else 0  # nothing yet if the first request failed
    for attempt in range(1, RETRIES + 1):
        have = size()
        if have >= b["bytes"]:
            break
        req = urllib.request.Request(b["url"], headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resumed = have and r.status == 206  # a server that ignores Range sends it all again
                with open(tmp, "ab" if resumed else "wb") as out:
                    shutil.copyfileobj(r, out, 1 << 20)
        except OSError as e:  # URLError, timeouts and dropped connections are all OSError
            say(f"  download interrupted ({e}); retrying")
        if size() >= b["bytes"]:
            break
        if attempt < RETRIES:
            say(f"  have {size() / 1e6:.0f} of {b['bytes'] / 1e6:.0f} MB; continuing (try {attempt + 1} of {RETRIES})")
            time.sleep(RETRY_WAIT_S)
    else:
        raise SystemExit(f"the download kept failing; {size() / 1e6:.0f} MB are kept in {tmp}. "
                         "Run the same command again to carry on from there.")
    if sha256(tmp) != b["sha256"]:
        tmp.unlink()
        raise SystemExit("download failed its sha256 check; nothing kept")
    tmp.rename(f)
    (dest / "SOURCE.txt").write_text(f"{b['url']}\nsha256 {b['sha256']}\n{b['note']}\n")
    say(f"Saved and verified: {f}")
    return f


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- export + test
def write_settings(config, onnx_path):
    """Save the voice's .onnx.json, with the language, name and quality from its file name (en_US-NAME-medium.onnx).

    The training config has none of them. Home Assistant lists voices by language, and without one Piper reports the
    espeak voice ("en-us") instead of en_US, so the voice was missing from the English list."""
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    m = re.fullmatch(r"([a-z]{2,3})_([A-Z]{2})-(.+)-([a-z_]+)", onnx_path.stem)
    if m:
        family, region, name, quality = m.groups()
        cfg["language"] = {"code": f"{family}_{region}", "family": family, "region": region}
        cfg["dataset"] = name
        cfg["audio"]["quality"] = quality
    else:
        say(f"  note: {onnx_path.name} is not named like en_US-NAME-medium.onnx, so its settings name no language and "
            "Home Assistant may list it under another one")
    Path(str(onnx_path) + ".json").write_text(json.dumps(cfg, indent=2))


def export(ckpt, config, onnx_path):
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # CPU only, so nothing device-specific or bf16 can reach the graph (the checkpoint's weights are fp32).
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ZE_AFFINITY_MASK="", HIP_VISIBLE_DEVICES="")
    t = time.monotonic()
    r = subprocess.run([sys.executable, "-m", "piper_tts.train.export_onnx", "--checkpoint", str(ckpt),
                        "--output-file", str(onnx_path)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("export failed:\n" + (r.stderr or r.stdout)[-2000:])
    write_settings(config, onnx_path)
    say(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.0f} MB) in {time.monotonic() - t:.0f} s")
    return onnx_path


def smoke_test(onnx_path, out_dir=None):
    onnx_path = Path(onnx_path)
    out = Path(out_dir) if out_dir else onnx_path.parent / "test"
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(str(onnx_path) + ".json").read_text())
    rows, ok = [], True
    for i, text in enumerate(TEST_LINES, 1):
        wav_path = out / f"line{i}.wav"
        t = time.monotonic()
        r = subprocess.run([sys.executable, "-m", "piper_tts", "-m", str(onnx_path), "-f", str(wav_path), "--", text],
                           capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        secs = time.monotonic() - t
        if r.returncode != 0 or not wav_path.is_file():
            rows.append((i, "FAIL", f"piper exited {r.returncode}: {(r.stderr or '')[-200:]}"))
            ok = False
            continue
        with wave.open(str(wav_path)) as w:
            sr, frames = w.getframerate(), w.readframes(w.getnframes())
        pcm = array.array("h", frames)
        dur = len(pcm) / sr if sr else 0
        rms = math.sqrt(sum(s * s for s in pcm) / len(pcm)) if pcm else 0
        dbfs = 20 * math.log10(rms / 32768) if rms else -120
        clipped = sum(1 for s in pcm if abs(s) >= 32767) / max(1, len(pcm))
        good = dur > 0.4 and dbfs > -40 and clipped < 0.001 and sr == cfg["audio"]["sample_rate"]
        ok = ok and good
        rows.append((i, "ok" if good else "FAIL",
                     f"{dur:.1f} s audio at {sr} Hz, level {dbfs:.0f} dBFS, clipped {clipped * 100:.2f}%, made in {secs:.1f} s"))
    for i, status, detail in rows:
        say(f"  line {i}  {status:<4}  {detail}")
    say(f"Smoke test: {'passed' if ok else 'FAILED'}. Listen to {out}/line*.wav: a pass only means it loads and speaks.")
    return ok


# ---------------------------------------------------------------------------------------------- build
def newest_last_ckpt(train_dir):
    c = sorted(Path(train_dir).glob("lightning_logs/version_*/checkpoints/last.ckpt"), key=lambda p: p.stat().st_mtime)
    return c[-1] if c else None


def check_base(path, force=False):
    """Stop before training if a checkpoint of your own does not fit: Piper's warm start keeps only the layers whose
    shape matches and starts the rest from nothing, so a mismatch does not fail, it gives a weak voice hours later."""
    import torch
    path = Path(path)
    try:  # a .ckpt is a pickle, which can run code when loaded: use only files you trust
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
    except Exception as exc:
        raise SystemExit(f"{path} is not a Piper training checkpoint (.ckpt): {type(exc).__name__}: {exc}"[:300])
    want = json.loads(BASE_LAYOUT.read_text())
    kept = sum(1 for k, shape in want.items() if k in sd and list(sd[k].shape) == shape)
    hp = ckpt.get("hyper_parameters") or {}
    speakers = int(hp.get("num_speakers") or 1)
    say(f"  base {path.name}: {kept} of {len(want)} layers fit; {speakers} speaker(s), {hp.get('sample_rate')} Hz")
    problems = []
    if kept < len(want):
        problems.append(f"only {kept} of {len(want)} layers fit a Piper medium voice; the rest would start from "
                        "nothing on a fine-tuning schedule, giving a weak voice after hours of training")
    if speakers > 1:
        problems.append(f"it is a {speakers}-speaker voice; use a single-speaker one")
    if problems and not force:
        raise SystemExit("this base voice does not fit:\n  - " + "\n  - ".join(problems) +
                         "\n  Use a single-speaker Piper medium checkpoint, or pass --force-base to train anyway.")
    return kept, len(want)


def base_line(a):
    """MODEL_CARD's "Fine-tuned from": which checkpoint, by checksum, and who answers for its licence."""
    if a.from_scratch:
        return "nothing (from scratch)"
    if not a.base:
        return f"LJSpeech medium (public domain), sha256 {BASES['ljspeech-medium']['sha256'][:16]}"
    return (f"{Path(a.base).name}, sha256 {(a.base_sha or '')[:16]}; its licence is not checked here: "
            "the builder must confirm it allows this use")


def write_card(out, voice, a, info, facts, size, plan, good):
    """MODEL_CARD next to the voice: where its audio came from, so its licence and consent stay answerable later."""
    (out / "MODEL_CARD.md").write_text(f"""# {voice.name}

| | |
|---|---|
| Training audio | {a.source or "not stated (pass --source)"} |
| Audio licence / terms | {a.data_license or "not stated (pass --data-license)"} |
| Speaker consent | {"confirmed by the builder (--consent)" if a.consent else "not confirmed"} |
| Dataset | {info['clips']} clips, {info['hours']} h |
| Fine-tuned from | {base_line(a)} |
| Model size | {size}, {plan['max_epochs']} epochs |
| Trained on | {facts['detail']} |
| Built | {time.strftime("%Y-%m-%d")} with piper-voice-builder, Piper {_version("piper-tts")} |
| Smoke test | {"passed" if good else "FAILED"} (loads and speaks; not a listening test) |

A voice made from a cloning engine's output may carry that engine's terms (some are non-commercial).
""")


PAUSED_EXIT = 3


def progress(a, stage, **extra):
    """Stage file for an app (voice-to-piper): checking, probing, planning, training, exporting, testing, done, paused."""
    if not a.progress:
        return
    f = Path(a.progress)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"stage": stage, "updated": time.time(), **extra}))
    tmp.replace(f)


def paused(a):
    return bool(a.pause_file) and Path(a.pause_file).exists()


def stop_if_paused(a):
    if paused(a):
        progress(a, "paused")
        say("Paused. Run the same command again to resume.")
        raise SystemExit(PAUSED_EXIT)


def run_pausable(a, cmd):
    """Run a step that cannot save part-way (the speed probe): on pause, stop it; it starts over on resume."""
    p = subprocess.Popen(cmd, start_new_session=os.name == "posix")
    while p.poll() is None:
        if paused(a):
            if os.name == "posix":
                import signal
                os.killpg(p.pid, signal.SIGTERM)
            else:
                p.terminate()
            p.wait()
            stop_if_paused(a)
        time.sleep(1)
    return p.returncode


def build(a):
    progress(a, "checking")
    say("== 1. Checking the installation")
    ok, facts = check(a.device, quiet=True)
    if not ok:
        raise SystemExit("installation check failed (see above)")
    device = "cpu" if facts.get("kind") == "cpu" else "gpu"
    say(f"  passed: {facts['detail']}")

    say("== 2. Checking the dataset")
    data = Path(a.dataset).resolve()
    info = check_dataset(data)

    out = Path(a.out or (Path.cwd() / "voices" / a.name)).resolve()
    train_dir, cache = out / "train", out / "cache"
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    if free < 10:
        raise SystemExit(f"only {free:.1f} GB free in {out}; keep at least 10 GB for checkpoints and the cache")

    base = Path(a.base).resolve() if a.base else HERE / "bases" / "ljspeech-medium" / BASES["ljspeech-medium"]["file"]
    if not a.from_scratch and not base.is_file():
        raise SystemExit(f"no base checkpoint at {base}.\n  Get one:  python pvb.py fetch-base   (846 MB), "
                         "or pass --base FILE.ckpt, or --from-scratch (needs many more hours)")
    a.base_sha = ""
    if a.base and not a.from_scratch:  # the verified default needs no check; a checkpoint of your own does
        check_base(base, force=a.force_base)
        a.base_sha = sha256(base)

    say(f"== 3. Training on the {device.upper()} (output in {out})")
    args = [sys.executable, str(HERE / "train_auto.py"), "fit",
            "--data.voice_name", a.name, "--data.csv_path", str(data / "metadata.csv"),
            "--data.audio_dir", str(data / "wav"), "--model.sample_rate", "22050",
            "--data.espeak_voice", a.espeak_voice, "--data.cache_dir", str(cache),
            "--data.config_path", str(train_dir / "config.json"), "--model.mos_metric", "none",
            "--trainer.default_root_dir", str(train_dir), "--auto.device", device,
            "--auto.tuning", str(out / "tuning.json")]
    if a.size:
        args += ["--auto.size", a.size]
    if not a.from_scratch:
        args += ["--model.warmstart_ckpt", str(base)]
    probe = a.probe if a.probe is not None else (device == "gpu")
    if probe and not (out / "tuning.json").is_file():
        say("  timing a few settings on your data first (about 5-10 minutes on a GPU)")
        stop_if_paused(a)
        progress(a, "probing")
        if run_pausable(a, args + ["--auto.probe", "on"]) != 0:
            raise SystemExit("the speed probe failed; see " + str(train_dir / "probe"))
    # Fix the schedule once, so a resumed run keeps the same epoch count and learning-rate curve.
    plan_file = out / "plan.json"
    if not plan_file.is_file():
        progress(a, "planning")
        r = subprocess.run(args + (["--trainer.max_epochs", str(a.epochs)] if a.epochs else []) + ["--auto.dry", "on"],
                           capture_output=True, text=True)
        text = "\n" + r.stdout
        start = text.find("\n{\n")  # the plan JSON follows train_auto's "AUTO:" log lines
        if r.returncode != 0 or start < 0:
            raise SystemExit("planning failed:\n" + (r.stderr or r.stdout)[-2000:])
        summary = json.loads(text[start + 1:])
        epochs = a.epochs or int(next(f.split()[1] for f in summary["added_flags"] if f.startswith("--trainer.max_epochs ")))
        plan_file.write_text(json.dumps({"max_epochs": epochs, "plan": summary["plan"]}, indent=2))
    plan = json.loads(plan_file.read_text())
    p = plan["plan"]
    say(f"  plan: {plan['max_epochs']} epochs, {p.get('size')}, {p.get('precision')}, batch {p.get('batch')}"
        + (f", ~{p['vocoder_passes']} vocoder passes" if p.get("vocoder_passes") else ""))
    args += ["--trainer.max_epochs", str(plan["max_epochs"])]
    resume = newest_last_ckpt(train_dir)
    if resume:
        say(f"  resuming from {resume}")
        args += ["--ckpt_path", str(resume)]
    t = time.monotonic()
    stop_if_paused(a)
    progress(a, "training", epoch=0, max_epochs=plan["max_epochs"])
    if a.pause_file:
        args += ["--auto.stop_file", str(Path(a.pause_file).resolve())]
    if a.progress:
        args += ["--auto.progress", str(Path(a.progress).resolve())]
    r = subprocess.run(args)
    if r.returncode == PAUSED_EXIT or paused(a):
        stop_if_paused(a)
        raise SystemExit(PAUSED_EXIT)
    if r.returncode != 0:
        raise SystemExit(f"training stopped (exit {r.returncode}). Run the same command again to resume.")
    say(f"  training finished in {(time.monotonic() - t) / 3600:.2f} h")

    progress(a, "exporting")
    say("== 4. Exporting the voice")
    ckpt = newest_last_ckpt(train_dir)
    if not ckpt:
        raise SystemExit("no last.ckpt found after training")
    size = plan["plan"].get("size", "medium")
    voice = out / f"{a.lang}-{a.name}-{QUALITY.get(size, size)}.onnx"
    export(ckpt, train_dir / "config.json", voice)

    progress(a, "testing")
    say("== 5. Smoke test")
    good = smoke_test(voice)
    summary = {"voice": str(voice), "dataset": info, "device": facts["detail"], "checkpoint": str(ckpt),
               "size": size, "smoke_test": good, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "build.json").write_text(json.dumps(summary, indent=2))
    write_card(out, voice, a, info, facts, size, plan, good)
    progress(a, "done" if good else "failed", voice=str(voice))
    say(f"Done: {voice} and {voice.name}.json")
    return 0 if good else 1


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="verify packages and the device")
    c.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    f = sub.add_parser("fetch-base", help="download the LJSpeech medium checkpoint to fine-tune from")
    f.add_argument("--dest", default=str(HERE / "bases"))
    b = sub.add_parser("build", help="train, export and test a voice")
    b.add_argument("dataset")
    b.add_argument("--name", required=True, help="voice name, e.g. grandma (letters, digits, _ only)")
    b.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    b.add_argument("--lang", default="en_US", help="language_REGION for the file name (default en_US)")
    b.add_argument("--espeak-voice", default="en-us", help="espeak-ng voice for phonemes (default en-us)")
    b.add_argument("--base", help="checkpoint to fine-tune from (default: bases/ljspeech-medium)")
    b.add_argument("--from-scratch", action="store_true", help="no base checkpoint (much longer)")
    b.add_argument("--force-base", action="store_true", help="train from --base even if its layers do not fit")
    b.add_argument("--size", choices=["medium", "medium16k", "small", "small16k"],
                   help="model size (default: medium on a GPU, medium16k on a CPU)")
    b.add_argument("--epochs", type=int, help="fixed number of epochs (default: sized from the data)")
    b.add_argument("--probe", dest="probe", action="store_true", default=None, help="time settings first (GPU default)")
    b.add_argument("--no-probe", dest="probe", action="store_false")
    b.add_argument("--out", help="output folder (default ./voices/NAME)")
    b.add_argument("--source", help="where the clips came from, for MODEL_CARD.md (e.g. 'my own recordings')")
    b.add_argument("--data-license", help="licence or terms of the clips, for MODEL_CARD.md")
    b.add_argument("--consent", action="store_true", help="the speaker agreed to this voice being made")
    b.add_argument("--pause-file", help="when this file appears, save and stop (exit 3); run again to resume")
    b.add_argument("--progress", help="write the current stage and epoch to this JSON file")
    e = sub.add_parser("export", help="export a checkpoint to .onnx on the CPU")
    e.add_argument("checkpoint")
    e.add_argument("config")
    e.add_argument("onnx")
    t = sub.add_parser("test", help="speak fixed lines with a voice and check the audio")
    t.add_argument("onnx")
    t.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "check":
        return 0 if check(a.device)[0] else 1
    if a.cmd == "fetch-base":
        fetch_base(a.dest)
        return 0
    if a.cmd == "build":
        if not a.name.replace("_", "").isalnum():
            raise SystemExit("--name: letters, digits and _ only")
        return build(a)
    if a.cmd == "export":
        export(a.checkpoint, a.config, a.onnx)
        return 0
    if a.cmd == "test":
        return 0 if smoke_test(a.onnx, a.out) else 1


if __name__ == "__main__":
    sys.exit(main())
