"""Training pipeline for one job: generate → filter → train → export → samples.

Every stage is resumable: generated clips and transcripts are kept, so running the pipeline again after a
restart continues where it stopped. Training runs piper-voice-builder on this computer (GPU or CPU, chosen at install).
"""
from __future__ import annotations

import io
import json
import logging
import re
import zipfile
import os
import shutil
import subprocess
import threading
import time
import unicodedata
from pathlib import Path

from . import asr, audio, jobs, speaker, split, trainer, transcript
from .cards import card_for
from .tiers import TIERS

log = logging.getLogger("c2p.pipeline")
CORPUS = Path(__file__).resolve().parent / "data" / "corpus.tsv"
MIN_CLIPS = 50  # piper-voice-builder refuses fewer ("too little to train a voice")
MAX_WER, MIN_S, MAX_S = 0.34, 0.8, 15.0
ACTIVE = ("starting", "generating", "filtering", "queued", "training", "exporting", "cancelling")
CANCEL_FLAG = "cancel.flag"
SPEED = jobs.DATA.parent / "speed.json"  # this computer's measured cloning and training speed
# Epochs for 75 vocoder passes (the engine's fine-tuning schedule). It depends on the mean clip length, not on how many
# clips there are: measured on slt (1,417 clips), whose sentences are about as long as the cloned ones.
EPOCHS_75_PASSES = {"cpu": 446, "gpu": 596}  # CPU trains the 16 kHz ("low") size, GPU the 22 kHz medium
# The same rule for any recordings: 75 passes of 8192 samples is 75 * rate / 8192 epochs per second of average clip,
# so training time follows minutes of speech. Own recordings of 5.3 s clips (B70, 2026-12-20) planned 1073 epochs,
# not 596: the page had said 16 minutes and training took 35.
EPOCHS_PER_CLIP_SECOND = {"cpu": 75 * 16000 / 8192, "gpu": 75 * 22050 / 8192}
DEFAULT_CLIPS_PER_S = {"cpu": 2.0, "gpu": 30.0}  # Xeon 3408U medium16k 2.12; B70 medium fp32 34.6
PREVIEW_SETUP_S = 60  # making the cloning app's voice from the sample: about 45 s on the 8-core test CPU (2026-12-19)
SETUP_S = 300  # checks, speed probe (GPU), export and smoke test: the 8-core CPU test run took about 3 min of these
# Statuses written while stopping; every other progress update first checks for a cancel request.
_UNCHECKED = ("cancelling", "cancelled", "error")


class Cancelled(Exception):
    """The person pressed Cancel: stop at the next safe point, keeping everything made so far."""


def cancel_requested(job_id: str) -> bool:
    return (jobs.path(job_id) / CANCEL_FLAG).exists()


def request_cancel(job_id: str) -> dict:
    """Ask a running pipeline to stop. A flag file (not memory) so it survives an app restart."""
    (jobs.path(job_id) / CANCEL_FLAG).write_text(str(time.time()))
    return _set(job_id, status="cancelling", step="Stopping…", eta_seconds=None)


def finish_cancel(job_id: str) -> dict:
    (jobs.path(job_id) / CANCEL_FLAG).unlink(missing_ok=True)
    return _set(job_id, status="cancelled", step="Stopped", done=None, total=None, eta_seconds=None)


def _check(job_id: str) -> None:
    if cancel_requested(job_id):
        raise Cancelled()


def record_speed(**measured) -> None:
    data = json.loads(SPEED.read_text()) if SPEED.exists() else {}
    data.update({k: round(v, 3) for k, v in measured.items() if v}, updated=time.time())
    SPEED.parent.mkdir(parents=True, exist_ok=True)
    tmp = SPEED.with_name(f".speed-{os.getpid()}-{threading.get_ident()}.tmp")  # preview and training both write
    tmp.write_text(json.dumps(data))
    tmp.replace(SPEED)


def estimate(tiers: list[str], device: str, card: dict, preview_sentences: int = 3) -> dict:
    """At most how long each tier takes here: rough until this computer has made a preview and trained once."""
    sp = json.loads(SPEED.read_text()) if SPEED.exists() else {}
    kind = "cpu" if device == "cpu" else "gpu"
    clone = sp.get("clone_s_per_sentence") or card["s_per_sentence"][kind]
    rate = sp.get("train_clips_per_s") or DEFAULT_CLIPS_PER_S[kind]
    rows = []
    for t in tiers:
        n = TIERS[t]["sentences"]
        epochs = TIERS[t].get("epochs") or EPOCHS_75_PASSES[kind]
        rows.append({"id": t, "label": TIERS[t]["label"], "sentences": n, "clone_seconds": round(n * clone),
                     "train_seconds": round(epochs * n / rate) + SETUP_S})
    return {"device": kind, "measured": bool(sp.get("clone_s_per_sentence") or sp.get("train_clips_per_s")),
            "tiers": rows, "train_seconds_per_clip": round(EPOCHS_75_PASSES[kind] / rate, 1), "setup_seconds": SETUP_S,
            "train_seconds_per_speech_second": round(EPOCHS_PER_CLIP_SECOND[kind] / rate, 2),
            "preview_seconds": round(preview_sentences * clone) + PREVIEW_SETUP_S, "preview_setup_seconds": PREVIEW_SETUP_S}


class DatasetError(Exception):
    pass


_CLIP_ID = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")
MAX_UNPACKED = 6 * 2**30


def import_recordings(d: Path, data: bytes, min_clips: int) -> dict:
    """Own recordings from a .zip: metadata.csv ("clip_id|text") and wav/clip_id.wav (or wavs/, or beside it).
    Clips are copied under names this app chooses (never paths from the zip). Once every clip has been read, an
    earlier dataset, training and output are moved to old/, not deleted. A ~25 s sample.wav is joined from the first clips (preview and similarity)."""
    import numpy as np
    import soundfile as sf
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise DatasetError("that file is not a .zip") from None
    names = {i.filename: i for i in z.infolist() if not i.is_dir()}
    if len(names) > 50000 or sum(i.file_size for i in names.values()) > MAX_UNPACKED:
        raise DatasetError("the .zip is too large when unpacked")
    metas = sorted((n for n in names if n.rsplit("/", 1)[-1] == "metadata.csv"), key=lambda n: n.count("/"))
    if not metas:
        raise DatasetError("no metadata.csv in the .zip (one line per clip: clip_id|text)")
    root = metas[0][: -len("metadata.csv")]
    rows = []
    for n, line in enumerate(z.read(metas[0]).decode("utf-8-sig", "replace").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) < 2 or not _CLIP_ID.match(parts[0].strip()) or not parts[1].strip():
            raise DatasetError(f"metadata.csv line {n} is not 'clip_id|text': {line[:80]!r}")
        cid = parts[0].strip()
        rows.append((cid[:-4] if cid.lower().endswith(".wav") else cid, parts[1].strip()))  # "c1|…" or "c1.wav|…", as Piper
    found, missing = {}, []
    for cid, _ in rows:
        hit = next((root + sub + cid + ".wav" for sub in ("wav/", "wavs/", "") if root + sub + cid + ".wav" in names), None)
        (found.__setitem__(cid, hit) if hit else missing.append(cid))
    if missing:
        raise DatasetError(f"{len(missing)} clips in metadata.csv have no .wav file, e.g. {', '.join(missing[:3])}")
    if len(rows) < min_clips:
        raise DatasetError(f"{len(rows)} clips is too few; at least {min_clips} are needed (300 or more is better)")

    # Unpack beside the current dataset; an earlier voice is touched only once every clip has been read.
    new = d / "dataset.new"
    shutil.rmtree(new, ignore_errors=True)
    wav_dir = new / "wav"
    wav_dir.mkdir(parents=True)
    try:
        total, joined, joined_sr = 0.0, [], None
        for cid, _ in rows:
            try:
                pcm, sr = sf.read(io.BytesIO(z.read(found[cid])), dtype="float32", always_2d=True)
            except Exception as e:
                raise DatasetError(f"clip {cid} could not be read as WAV: {e}") from None
            mono = pcm.mean(axis=1)
            sf.write(str(wav_dir / f"{cid}.wav"), mono, sr, subtype="PCM_16")
            total += len(mono) / sr
            joined_sr = joined_sr or sr
            if sr == joined_sr and sum(len(x) for x in joined) < 25 * sr:
                joined += [mono, np.zeros(int(0.3 * sr), dtype="float32")]
        (new / "metadata.csv").write_text("".join(f"{c}|{t}\n" for c, t in rows), encoding="utf-8")
        sf.write(str(new / "sample.wav"), np.concatenate(joined), joined_sr, subtype="PCM_16")
    except BaseException:
        shutil.rmtree(new, ignore_errors=True)
        raise
    _swap_in(d, new)
    return {"clips": len(rows), "minutes": round(total / 60, 1), "seconds": round(total, 1), "imported": time.time()}


def _swap_in(d: Path, new: Path) -> None:
    """Put a fully written dataset in place. An earlier dataset, training and output move to old/, not deleted."""
    present = [n for n in ("dataset", "train", "out", "work.json") if (d / n).exists()]
    if present:
        dest = d / "old" / time.strftime("%Y%m%d-%H%M%S")
        dest.mkdir(parents=True, exist_ok=True)
        for n in present:
            shutil.move(str(d / n), str(dest / n))
    (new / "sample.wav").replace(d / "sample.wav")
    new.rename(d / "dataset")


def import_long_recording(d: Path, src: Path, min_clips: int, words_fn, progress=None) -> dict:
    """Own recordings as one long WAV: Whisper writes down every word with its timing (words_fn, asr.words), the
    recording is cut into sentences (split.py) and written as a dataset like a .zip import. Each clip is then heard
    again on its own: over a whole recording Whisper can skip words (B70 run, 2026-12-21: a clip trained with ~3 s of
    its words missing from its text). The result's "review" lists the clips with words Whisper was unsure of, and those
    that said something else on their own (with "heard"), for the page to show. progress(seconds_done,
    seconds_total[, step])."""
    import numpy as np
    import soundfile as sf
    wav, sr = audio.read_mono(src)
    total = len(wav) / sr
    words = words_fn(wav, sr, (lambda done: progress(done, total)) if progress else None)
    clips = [c for c in split.cut(split.group(words), total) if c["end"] - c["start"] >= split.MIN_S and c["text"]]
    if len(clips) < min_clips:
        raise DatasetError(f"found {len(clips)} sentences in {total / 60:.1f} minutes of audio; at least {min_clips} "
                           f"are needed (about {round(min_clips * 5 / 60)} minutes of reading, 25 or more is better)")
    d.mkdir(parents=True, exist_ok=True)
    new = d / "dataset.new"
    shutil.rmtree(new, ignore_errors=True)
    (new / "wav").mkdir(parents=True)
    try:
        rows, review, kept, joined = [], [], 0.0, []
        for n, c in enumerate(clips, 1):
            cid = f"rec_{n:04d}"
            pcm = wav[int(c["start"] * sr):int(c["end"] * sr)]
            sf.write(str(new / "wav" / f"{cid}.wav"), pcm, sr, subtype="PCM_16")
            rows.append((cid, c["text"]))
            kept += len(pcm) / sr
            heard = " ".join("".join(w["word"] for w in words_fn(pcm, sr)).replace("|", " ").split())
            if progress:
                progress(c["end"], total, "Checking each clip")
            differs = transcript.wer(c["text"], heard) > MAX_WER
            if c["unsure"] or differs:
                review.append({"id": cid, "text": c["text"], "unsure": c["unsure"], **({"heard": heard} if differs else {})})
            if sum(len(x) for x in joined) < 25 * sr:
                joined += [pcm, np.zeros(int(0.3 * sr), dtype="float32")]
        (new / "metadata.csv").write_text("".join(f"{c}|{t}\n" for c, t in rows), encoding="utf-8")
        sf.write(str(new / "sample.wav"), np.concatenate(joined), sr, subtype="PCM_16")
    except BaseException:
        shutil.rmtree(new, ignore_errors=True)
        raise
    _swap_in(d, new)
    return {"clips": len(rows), "minutes": round(kept / 60, 1), "seconds": round(kept, 1), "imported": time.time(),
            "source": "recording", "unsure": len(review), "review": review}


def correct_transcripts(d: Path, texts: dict[str, str], min_clips: int) -> dict:
    """Rewrite clips' lines in metadata.csv; an empty text leaves that clip out (its .wav moves to left-out/), and a
    text for a clip left out earlier puts it back."""
    import soundfile as sf
    ds = d / "dataset"
    rows = [ln.split("|", 1) for ln in (ds / "metadata.csv").read_text(encoding="utf-8").splitlines() if ln.strip()]
    drop = {cid for cid, t in texts.items() if not " ".join(t.split())}
    back = [cid for cid in texts if cid not in drop and cid not in {r[0] for r in rows}
            and (ds / "left-out" / f"{cid}.wav").exists()]
    left = len(rows) + len(back) - len(drop & {r[0] for r in rows})
    if left < min_clips:
        raise DatasetError(f"leaving those out would leave {left} clips; at least {min_clips} are needed")
    for cid in back:
        (ds / "left-out" / f"{cid}.wav").replace(ds / "wav" / f"{cid}.wav")
    if back:  # rec_0001… names sort in recording order
        rows = sorted(rows + [[cid, ""] for cid in back])
    kept = [(cid, " ".join(texts[cid].replace("|", " ").split()) if cid in texts else t) for cid, t in rows if cid not in drop]
    (ds / "metadata.csv").write_text("".join(f"{c}|{t}\n" for c, t in kept), encoding="utf-8")
    for cid in drop:
        if (ds / "wav" / f"{cid}.wav").exists():
            (ds / "left-out").mkdir(exist_ok=True)
            (ds / "wav" / f"{cid}.wav").replace(ds / "left-out" / f"{cid}.wav")
    total = sum(sf.info(str(ds / "wav" / f"{cid}.wav")).duration for cid, _ in kept)
    return {"clips": len(kept), "minutes": round(total / 60, 1), "seconds": round(total, 1)}


def select_sentences(n: int) -> list[tuple[str, str]]:
    import random
    rows = [line.split("\t", 1) for line in CORPUS.read_text(encoding="utf-8").splitlines() if "\t" in line]
    random.Random(20261216).shuffle(rows)
    return [(i, t.strip()) for i, t in rows[:n]]


def _set(job_id: str, **train) -> dict:
    if train.get("status") not in _UNCHECKED:
        _check(job_id)
    job = jobs.load(job_id)
    cur = dict(job.get("train") or {})
    cur.update(train, updated=time.time())
    return jobs.update(job_id, train=cur)


def stamp_work(job_id: str, voice_key: str, tier: str) -> None:
    """Record which voice the clips were made with and which tier the training is for."""
    d = jobs.path(job_id)
    (d / "work.json").write_text(json.dumps({"voice": voice_key, "tier": tier, "stamped": time.time()}))


def prepare_work(job_id: str, voice_key: str, tier: str, keep_dataset: bool = False) -> None:
    """Move work made for another voice (clips, training, output) or another tier (training, output) into old/,
    so it is never resumed by mistake. Nothing is deleted."""
    d = jobs.path(job_id)
    stamp = json.loads((d / "work.json").read_text()) if (d / "work.json").exists() else {}
    stale = []
    if stamp.get("voice") != voice_key:
        stale = ["train", "out"] if keep_dataset else ["dataset", "train", "out"]
    elif stamp.get("tier") != tier:
        stale = ["train", "out"]
    present = [n for n in stale if (d / n).exists()]
    if present:
        dest = d / "old" / time.strftime("%Y%m%d-%H%M%S")
        dest.mkdir(parents=True, exist_ok=True)
        for n in present:
            shutil.move(str(d / n), str(dest / n))
        log.warning("job %s: moved %s made for %s to %s", job_id, present, stamp or "an unknown voice", dest)
    stamp_work(job_id, voice_key, tier)


def voice_key(job_id: str, job: dict) -> str:
    """The voice the clips are spoken in: the sample, the consent and the engine voice made from them."""
    import hashlib
    d = jobs.path(job_id)
    h = hashlib.sha256()
    for f in ("sample.wav", "consent.wav"):
        if (d / f).exists():
            h.update((d / f).read_bytes())
    h.update(str(job.get("engine_voice")).encode())
    h.update(str(job.get("engine_voice_made")).encode())
    return h.hexdigest()[:16]


def run(job_id: str, tier: str, engine) -> None:
    if (jobs.load(job_id).get("train") or {}).get("status") not in ACTIVE:
        return  # taken out of the line while waiting, or already run from a later place in it
    try:
        _set(job_id, status="starting", step="Starting")  # its turn; a Cancel pressed while waiting stops it here
        _run(job_id, tier, engine)
    except Cancelled:
        log.warning("training cancelled for %s", job_id)
        finish_cancel(job_id)
    except Exception as e:  # surface every failure on the page
        if cancel_requested(job_id):  # e.g. the engine call that was running when Cancel came failed
            log.warning("training cancelled for %s (%s)", job_id, e)
            finish_cancel(job_id)
            return
        log.exception("training pipeline failed for %s", job_id)
        _set(job_id, status="error", message=str(e)[:600])


def _run(job_id: str, tier: str, engine) -> None:
    d = jobs.path(job_id)
    job = jobs.load(job_id)
    if job.get("mode") == "own":  # the person's own recordings: nothing to clone or check
        prepare_work(job_id, f"own-{(job.get('dataset') or {}).get('imported')}", tier, keep_dataset=True)
        n_clips = job["dataset"]["clips"]
    else:
        n_clips = _make_clips(job_id, tier, engine, job)
    if n_clips < MIN_CLIPS:  # say so now, not after the engine starts
        raise RuntimeError(f"Only {n_clips} clips: the training needs at least {MIN_CLIPS}.")
    # 3. Train Piper with piper-voice-builder; it also exports the .onnx and smoke-tests it.
    tr = d / "train"
    tr.mkdir(exist_ok=True)
    if not (tr / "trained.json").exists():
        _train_direct(job_id, tier, d)
    _finish(job_id, tier, d, n_clips)


def _make_clips(job_id: str, tier: str, engine, job: dict) -> int:
    """Clone mode: speak the tier's sentences in the cloned voice, then keep the clearly spoken ones."""
    d = jobs.path(job_id)
    t = TIERS[tier]
    if not job.get("engine_voice"):  # clone now, so the work below is stamped with the voice that speaks it
        ref = audio.make_reference(d / "sample.wav", d / "reference.wav",
                                   float(os.environ.get("C2P_REF_SECONDS", "18")))
        voice = engine.clone(ref, asr.transcriber(engine)(ref), f"c2p-{job_id}")
        job = jobs.update(job_id, engine_voice=voice, engine_voice_made=time.time())
    prepare_work(job_id, voice_key(job_id, job), tier)
    ds, wav_dir = d / "dataset", d / "dataset" / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    sentences = select_sentences(t["sentences"])

    # 1. Generate the sentences in the cloned voice.
    voice = job["engine_voice"]
    _check(job_id)
    started = time.time()
    made_now = 0
    for i, (sid, text) in enumerate(sentences):
        _check(job_id)  # Cancel waits at most for the sentence being spoken
        out = wav_dir / f"{sid}.wav"
        if not out.exists():
            tmp = wav_dir / f".{sid}.tmp.wav"
            engine.speak(voice, text, tmp)
            tmp.replace(out)
            made_now += 1
        if i % 3 == 0 or i == len(sentences) - 1:
            rate = (time.time() - started) / made_now if made_now else None
            _set(job_id, status="generating", step="Writing sentences in your voice", done=i + 1,
                 total=len(sentences), eta_seconds=round(rate * (len(sentences) - i - 1)) if rate else None)

    # 2. Check every clip with speech recognition; drop mumbled, cut-off or odd-length ones.
    listen = asr.transcriber(engine)
    asr_file = ds / "asr.jsonl"
    checked = {}
    if asr_file.exists():
        for line in asr_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            checked[r["id"]] = r
    kept = []
    with asr_file.open("a", encoding="utf-8") as f:
        for i, (sid, text) in enumerate(sentences):
            _check(job_id)
            if sid not in checked:
                wav, sr = audio.read_mono(wav_dir / f"{sid}.wav")
                heard = listen(wav_dir / f"{sid}.wav")
                checked[sid] = {"id": sid, "heard": heard, "wer": round(transcript.wer(text, heard), 3),
                                "seconds": round(len(wav) / sr, 2)}
                f.write(json.dumps(checked[sid]) + "\n")
                f.flush()
            r = checked[sid]
            if r["wer"] <= MAX_WER and MIN_S <= r["seconds"] <= MAX_S:
                kept.append((sid, text))
            if i % 5 == 0 or i == len(sentences) - 1:
                _set(job_id, status="filtering", step="Checking each sentence", done=i + 1, total=len(sentences),
                     eta_seconds=None)
    if len(kept) < max(12, len(sentences) // 2):
        raise RuntimeError(f"Only {len(kept)} of {len(sentences)} sentences came out clearly. "
                           "Try a cleaner voice sample.")
    (ds / "metadata.csv").write_text("".join(f"{sid}|{text}\n" for sid, text in kept), encoding="utf-8")
    _set(job_id, kept=len(kept), generated=len(sentences))
    return len(kept)


def _finish(job_id: str, tier: str, d: Path, n_clips: int) -> None:
    """Collect the engine's voice and model card, and speak the preview sentences with the finished voice."""
    tr = d / "train"
    _set(job_id, status="exporting", step="Packaging your voice", done=None, total=None, eta_seconds=None)
    build = json.loads((tr / "build.json").read_text())
    src = Path(build["voice"])
    out = d / "out"
    out.mkdir(exist_ok=True)
    for f in (src, Path(str(src) + ".json"), tr / "MODEL_CARD.md"):
        shutil.copy(f, out / f.name)
    onnx, name = out / src.name, src.stem
    from .app import PREVIEW_SENTENCES  # avoid a circular import at module load
    ref = speaker.embed(*audio.read_mono(d / "sample.wav"))
    sims, files = [], []
    for i, text in enumerate(PREVIEW_SENTENCES, 1):
        w = trainer.synthesize(onnx, text, out / f"sample-{i}.wav")
        sims.append(round(speaker.similarity(ref, speaker.embed(*audio.read_mono(w))), 3))
        files.append(w.name)
    (out / "README.txt").write_text(
        f"Piper voice {name}\nMade with voice-to-piper ({TIERS[tier]['label']}: {n_clips} clips, "
        f"model size {build.get('size')}). Details: MODEL_CARD.md.\n"
        "Home Assistant: copy the .onnx and .onnx.json to /share/piper, reload the Piper entry under Settings > "
        "Devices & services > Wyoming Protocol, then choose the voice under Settings > Voice assistants and press Update.\n"
        f"Anywhere else: piper -m {name}.onnx -f out.wav -- 'Hello'\n"
        "Only for the voice of a person who agreed to it (confirmed with the tick box in the app).\n", encoding="utf-8")
    _set(job_id, status="done", step="Your voice is ready", similarity=sims, files=files, voice_name=name,
         finished=time.time())


STAGE_TEXT = {"checking": "Checking the installation", "probing": "Measuring this computer's speed (a few minutes)",
              "planning": "Planning the training", "training": "Training your voice", "exporting": "Exporting the voice",
              "testing": "Testing the voice"}


def _progress(job_id: str, tr: Path, status: str = "training") -> None:
    """Show the engine's progress file on the page."""
    f = tr / "progress.json"
    try:
        p = json.loads(f.read_text()) if f.exists() else {}
    except (OSError, ValueError):  # caught mid-write; the next poll reads it
        return
    stage = p.get("stage", "checking")
    ep, total, spe = p.get("epoch"), p.get("max_epochs"), p.get("sec_per_epoch")
    eta = round((total - ep) * spe) if stage == "training" and ep is not None and total and spe else None
    if stage == "training" and spe:
        job = jobs.load(job_id)
        n = (job.get("train") or {}).get("kept") or (job.get("dataset") or {}).get("clips")
        if n:
            record_speed(train_clips_per_s=n / spe)
    step = STAGE_TEXT.get(stage, "Training your voice")
    if stage == "training" and ep is not None and total:
        step = f"Training your voice (pass {ep} of at most {total})"
    _set(job_id, status=status, step=step, done=ep if stage == "training" else None,
         total=total if stage == "training" else None, eta_seconds=eta)


def piper_name(name: str, job_id: str) -> str:
    """The voice's file name part (en_US-<this>-<quality>.onnx), from the name the person gave it: plain lowercase
    letters, digits and underscores, at most 32. A name with no such letters falls back to myvoice_<id>."""
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:32].strip("_")
    return s or "myvoice_" + job_id[:6]


def chosen_piper_name(job_id: str, job: dict) -> str:
    """The file name part for this voice, chosen once when Start is first pressed, so a rename or a resume never
    changes it. A training the engine had already run under the old fixed name keeps it, so its checkpoints match."""
    if job.get("piper_name"):
        return job["piper_name"]
    if (jobs.path(job_id) / "train" / "train.log").exists():
        return "myvoice_" + job_id[:6]
    return piper_name(job.get("name", ""), job_id)


def _train_direct(job_id: str, tier: str, d: Path) -> None:
    """Run pvb.py build. Pause: the cancel flag doubles as the engine's pause file; it saves and exits 3."""
    tr = d / "train"
    job = jobs.load(job_id)
    if job.get("mode") == "own":
        source, terms = "the speaker's own recordings", "the speaker's own; used with their consent"
    else:  # the card saved when this voice was cloned (older voices: the setting)
        card = job.get("clone_model") or card_for(os.environ.get("C2P_CLONE_MODEL"))
        source = f"speech generated by {card['name']}, cloned from a short sample of the speaker"
        terms = f"Generated with {card['name']} ({card['licence']}). Check the model and service terms before sharing."
        if card['personal_only']:
            terms += ' Noncommercial use only.'
    name = job.get("piper_name")
    if not name:  # a voice queued before this version
        name = chosen_piper_name(job_id, job)
        jobs.update(job_id, piper_name=name)
    cmd = trainer.build_command(
        d / "dataset", tr, name, epochs=TIERS[tier].get("epochs"), pause_file=d / CANCEL_FLAG,
        progress=tr / "progress.json", source=source, data_license=terms,
        consent=bool(job.get("acknowledged")))
    _wait_for_earlier_engine(job_id, tr)
    with (tr / "train.log").open("a") as logf:
        # Its own process group, so a forced stop reaches the data-loader workers too.
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=trainer.env(), cwd=tr,
                             start_new_session=os.name == "posix")
        (tr / ENGINE_PID).write_text(str(p.pid))
        last, asked = 0.0, None
        try:
            while p.poll() is None:
                if cancel_requested(job_id):
                    asked = asked or time.time()
                    if time.time() - asked > PAUSE_GRACE_S:  # the engine did not stop by itself
                        log.warning("engine did not pause within %s s for %s; stopping it", PAUSE_GRACE_S, job_id)
                        stop_process(p)
                elif time.time() - last >= 5:
                    try:
                        _progress(job_id, tr)
                    except Cancelled:  # Pause pressed between the check and the update
                        pass
                    except Exception:  # showing progress must never stop the training
                        log.exception("could not show training progress for %s", job_id)
                    last = time.time()
                time.sleep(POLL_S)
        finally:
            if p.poll() is None:  # an error here: stop training; its checkpoints are kept
                stop_process(p)
            (tr / ENGINE_PID).unlink(missing_ok=True)
    if p.returncode == 0:  # finished, even if Pause came during the export: keep the finished voice
        (tr / "trained.json").write_text(json.dumps({"mode": "direct", "tier": tier, "finished": time.time()}))
        return
    if cancel_requested(job_id) or p.returncode == PAUSED_EXIT:
        raise Cancelled()
    why = [ln[len("AUTO: error: "):] for ln in (tr / "train.log").read_text(errors="replace").splitlines()
           if ln.startswith("AUTO: error: ")]  # the engine's own explanation, when it gives one
    raise RuntimeError(f"Training stopped: {why[-1]}" if why else
                       f"Training stopped (exit {p.returncode}); see train/train.log")


ENGINE_PID = "engine.pid"


def _engine_alive(pid: int) -> bool:
    """Is this the training engine still running? (A recycled pid belongs to another program.)"""
    try:
        return b"pvb.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        if Path("/proc/self").exists():
            return False
    try:  # no /proc (macOS): only whether the pid exists
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def _wait_for_earlier_engine(job_id: str, tr: Path) -> None:
    """The engine runs in its own session, so it outlives an app restart. Wait for it (showing its progress; Pause
    still reaches it through the pause file) instead of starting a second trainer on the same files."""
    f = tr / ENGINE_PID
    try:
        pid = int(f.read_text())
    except (OSError, ValueError):
        return
    while _engine_alive(pid):
        try:
            _progress(job_id, tr)
        except Cancelled:
            pass
        time.sleep(POLL_S)
    f.unlink(missing_ok=True)
    _check(job_id)  # paused while it was finishing: stop here


PAUSED_EXIT = 3
PAUSE_GRACE_S = float(os.environ.get("C2P_PAUSE_GRACE_S", "900"))  # slow CPUs: a batch plus a checkpoint save
POLL_S = 1.0


def stop_process(p: subprocess.Popen, grace: float = 30) -> None:
    """SIGTERM the training process group, then SIGKILL if it has not exited after `grace` seconds."""
    import signal
    def send(sig):
        try:
            if os.name == "posix":
                os.killpg(p.pid, sig)
            else:
                p.terminate() if sig == signal.SIGTERM else p.kill()
        except ProcessLookupError:
            pass
    send(signal.SIGTERM)
    try:
        p.wait(grace)
    except subprocess.TimeoutExpired:
        send(getattr(signal, "SIGKILL", signal.SIGTERM))
        p.wait()
