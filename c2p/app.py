"""voice-to-piper web app: serves the UI and the JSON API.

Run:  C2P_DATA=/path/to/data uvicorn c2p.app:app --host 127.0.0.1 --port 3920
"""
from __future__ import annotations

import io
import logging
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import asr, audio, jobs, pipeline, speaker, trainer
from .cards import clone_card
from .engines.base import EngineError
from .engines.voicebox import VoiceboxEngine
from .engines.voicestudio import VoiceStudioEngine
from .tiers import TIERS

log = logging.getLogger("c2p")
UI = Path(__file__).resolve().parent.parent / "ui"
MAX_UPLOAD = 50 * 1024 * 1024
MAX_ZIP = int(os.environ.get("C2P_MAX_ZIP_MB", "2048")) * 1024 * 1024
MAX_RECORDING_S = float(os.environ.get("C2P_MAX_RECORDING_MIN", "180")) * 60  # one long recording of own reading

READ_ALOUD = ("Good morning! The kitchen lights are on, and the coffee should be ready in about five minutes. "
              "Yesterday's weather was cold and windy, but today looks bright and calm. Would you like me to "
              "read your messages, play some quiet jazz, or remind you about the dentist at half past three? "
              "Just ask, and I'll take care of it. Thank you, and have a wonderful day.")
PREVIEW_SENTENCES = [
    "Hello! I turned on the porch light and locked the back door for you.",
    "The weather today will be mostly sunny, with a high of sixty four degrees.",
    "A curious little otter floated down the river, holding a smooth grey stone.",
]
SERVED_FILES = {"sample.wav", "reference.wav", "preview-1.wav", "preview-2.wav", "preview-3.wav"}
SERVED_OUT = {"sample-1.wav", "sample-2.wav", "sample-3.wav", "my-sentence.wav"}
MAX_SPEAK = 300  # characters in a "Try your voice" line
def offered_tiers(device: str, setting: str | None) -> list[str]:
    """The site's C2P_TIERS, else quick and standard. "Best" only on a known GPU: it would take weeks on a CPU, and
    "auto" may turn out to be one."""
    wanted = setting or "quick,standard,best"
    return [t for t in wanted.split(",") if t in TIERS and (t != "best" or device == "gpu")]


OFFERED_TIERS = offered_tiers(trainer.DEVICE, os.environ.get("C2P_TIERS"))
DEFAULT_CLONE_MODEL = "qwen-tts-1.7B"  # closest to real speakers in the M6 test (Voicebox's name for Qwen3-TTS 1.7B)
ENGINE_NAME = os.environ.get("C2P_ENGINE", "voicebox")
CLONE_MODEL = clone_card(ENGINE_NAME, os.environ.get("C2P_CLONE_MODEL") or
                         (DEFAULT_CLONE_MODEL if ENGINE_NAME == "voicebox" else None))
MIN_OWN_CLIPS = max(pipeline.MIN_CLIPS, int(os.environ.get("C2P_MIN_OWN_CLIPS", "50")))
DEVICE_NOTE = os.environ.get("C2P_DEVICE_NOTE", "")
REF_SECONDS = float(os.environ.get("C2P_REF_SECONDS", "18"))

if ENGINE_NAME == "voicestudio":
    engine = VoiceStudioEngine(url=os.environ.get("C2P_VOICESTUDIO_URL", "http://127.0.0.1:3900"))
else:
    engine = VoiceboxEngine(url=os.environ.get("C2P_VOICEBOX_URL", "http://127.0.0.1:17493"),
                            model=os.environ.get("C2P_CLONE_MODEL", DEFAULT_CLONE_MODEL))
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c2p-worker")
train_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c2p-train")
app = FastAPI(title="voice-to-piper", version="0.1.0")


def _job(job_id: str) -> dict:
    try:
        return jobs.load(job_id)
    except jobs.JobNotFound:
        raise HTTPException(404, "job not found") from None


def _save_upload(data: bytes, filename: str | None, dst_wav: Path) -> None:
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large (50 MB max)")
    with tempfile.TemporaryDirectory(dir=dst_wav.parent, prefix="sample-upload-") as tmp:
        src = Path(tmp) / ("input" + Path(filename or "a").suffix)
        decoded = Path(tmp) / "decoded.wav"
        src.write_bytes(data)
        try:
            audio.to_wav(src, decoded)
        except audio.AudioError as e:
            raise HTTPException(422, str(e)) from None
        # A failed decoder may have partially written its destination.
        decoded.replace(dst_wav)


@app.get("/api/health")
def health():
    return {"app": "ok", "engine": engine.name, "engine_status": engine.health(), "speech_recognition": asr.describe(engine)}


@app.get("/api/script")
def script():
    return {"read_aloud": READ_ALOUD, "preview": PREVIEW_SENTENCES,
            "tiers": [{"id": t, **TIERS[t]} for t in OFFERED_TIERS],
            "device": trainer.DEVICE, "device_note": DEVICE_NOTE, "clone_model": CLONE_MODEL}


@app.get("/api/metadata-sample.csv")
def metadata_sample():
    """A metadata.csv to fill in: record each line as wav/clip_0001.wav and so on, then zip both. 300 lines; at least
    MIN_OWN_CLIPS are needed, and lines can be changed or deleted."""
    rows = pipeline.select_sentences(300)
    body = "".join(f"clip_{n:04d}|{text}\n" for n, (_, text) in enumerate(rows, 1))
    return Response(body, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="metadata.csv"'})


@app.get("/api/estimate")
def estimate():
    """Rough time per tier on this computer, before anything is recorded. Measured speeds replace the defaults."""
    return pipeline.estimate(OFFERED_TIERS, trainer.DEVICE, CLONE_MODEL, len(PREVIEW_SENTENCES))


class NewJob(BaseModel):
    mode: str = "clone"
    acknowledged: bool = False
    name: str = ""


MAX_NAME = 60


def _clean_name(name: str) -> str:
    return " ".join(name.split())[:MAX_NAME]


@app.post("/api/jobs")
def create_job(body: NewJob):
    if body.mode not in ("clone", "own"):
        raise HTTPException(422, "choose 'clone' or 'own'")
    if not body.acknowledged:
        raise HTTPException(422, "confirm that this is your voice, or that its owner agreed, before recording")
    job = jobs.create()
    name = _clean_name(body.name) or f"Voice {len(_all_jobs())}"
    return jobs.update(job["id"], mode=body.mode, acknowledged=True, acknowledged_at=time.time(), name=name)


class Rename(BaseModel):
    name: str


@app.post("/api/jobs/{job_id}/name")
def rename(job_id: str, body: Rename):
    _job(job_id)
    name = _clean_name(body.name)
    if not name:
        raise HTTPException(422, "give the voice a name")
    return jobs.update(job_id, name=name)


def _all_jobs() -> list[dict]:
    out = []
    for d in jobs.DATA.iterdir() if jobs.DATA.exists() else ():
        if (d / "job.json").exists():
            try:
                out.append(jobs.load(d.name))
            except (jobs.JobNotFound, ValueError):
                continue
    return out


def _line(all_jobs: list[dict]) -> list[str]:
    """Waiting voices in the order they will train."""
    waiting = [j for j in all_jobs if (j.get("train") or {}).get("status") == "queued"]
    return [j["id"] for j in sorted(waiting, key=lambda j: j["train"].get("queued_at") or 0)]


@app.get("/api/jobs")
def list_jobs():
    """Every voice on this computer, newest first, with what it is doing now."""
    all_jobs = _all_jobs()
    line = _line(all_jobs)
    rows = [{"id": j["id"], "name": j.get("name") or time.strftime("Voice from %d %b %H:%M", time.localtime(j.get("created") or 0)),
             "mode": j.get("mode"), "stage": j.get("stage"),
             "created": j.get("created"), "train": j.get("train"), "preview": j.get("preview"),
             "place_in_line": line.index(j["id"]) + 1 if j["id"] in line else None}
            for j in all_jobs]
    return {"jobs": sorted(rows, key=lambda r: r["created"] or 0, reverse=True)}


def _require_ack(job: dict) -> None:
    if not job.get("acknowledged"):
        raise HTTPException(409, "start again from the first screen: the consent acknowledgement is missing")


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _job(job_id)


@app.post("/api/jobs/{job_id}/sample")
async def upload_sample(job_id: str, file: UploadFile = File(...)):
    job = _job(job_id)
    _require_ack(job)
    if job.get("mode") == "own":
        raise HTTPException(409, "this voice is made from your recordings; its sample comes from them")
    data = await file.read(MAX_UPLOAD + 1)
    job = _job(job_id)
    if _training(job) or _previewing(job):
        raise HTTPException(409, "wait for the preview or training to finish before changing the sample")
    d = jobs.path(job_id)
    wav_path = d / "sample.wav"
    _save_upload(data, file.filename, wav_path)
    wav, sr = audio.read_mono(wav_path)
    report = audio.check_quality(wav, sr).to_dict()
    # A new sample invalidates the preview.
    return jobs.update(job_id, sample=report, preview={"status": "idle"}, approved=None,
                       sample_transcript=None, recordings_deleted=None,
                       stage="preview" if report["ok"] else "sample")


@app.post("/api/jobs/{job_id}/dataset")
async def upload_dataset(job_id: str, file: UploadFile = File(...)):
    """Own recordings: a .zip with metadata.csv ("clip_id|text" per line) and the clips (wav/clip_id.wav), or one
    long recording (any audio file), which is cut into sentences in the background (_run_split)."""
    job = _job(job_id)
    _require_ack(job)
    if job.get("mode") != "own":
        raise HTTPException(409, "this voice is made by cloning; start again and choose your own recordings")
    data = await file.read(MAX_ZIP + 1)
    job = _job(job_id)
    if _training(job):
        raise HTTPException(409, "this voice is training")
    if _splitting(job):
        raise HTTPException(409, "still reading the last recording; wait for it to finish")
    if len(data) > MAX_ZIP:
        raise HTTPException(413, f"file too large ({MAX_ZIP // 2**20} MB max)")
    if not data.startswith(b"PK"):  # not a .zip: one long recording
        up = jobs.path(job_id) / "recording.upload"
        up.write_bytes(data)
        job = jobs.update(job_id, split={"status": "running", "step": "Reading your recording", "file": file.filename})
        worker.submit(_run_split, job_id)
        return job
    try:
        info = pipeline.import_recordings(jobs.path(job_id), data, MIN_OWN_CLIPS)
    except pipeline.DatasetError as e:
        raise HTTPException(422, str(e)) from None
    wav, sr = audio.read_mono(jobs.path(job_id) / "sample.wav")
    report = audio.check_quality(wav, sr).to_dict()
    # Nothing is cloned, so there is no preview: the first screen's tick box is the consent. New recordings make a
    # new voice: an earlier one was moved to old/ by the import.
    return jobs.update(job_id, dataset=info, sample=report, approved=True, stage="train", train=None, review=None,
                       split=None, recordings_deleted=None)


def _splitting(job: dict) -> bool:
    return (job.get("split") or {}).get("status") == "running"


def _run_split(job_id: str) -> None:
    """One long recording: decode it, let Whisper write down every word, cut it into clips and list the clips with
    words Whisper was unsure of (job["review"]). The upload and the decoded copy are not kept: the clips hold it."""
    d = jobs.path(job_id)
    up, wav = d / "recording.upload", d / "recording.wav"
    split = (jobs.load(job_id).get("split") or {})
    try:
        audio.to_wav(up, wav, sr=22050, max_seconds=MAX_RECORDING_S)
        up.unlink(missing_ok=True)

        def progress(done: float, total: float, step: str = "Writing down what you say") -> None:
            jobs.update(job_id, split={**split, "status": "running", "step": step,
                                       "done": round(done), "total": round(total)})

        info = pipeline.import_long_recording(d, wav, MIN_OWN_CLIPS, asr.words, progress)
        review = info.pop("review")
        report = audio.check_quality(*audio.read_mono(d / "sample.wav")).to_dict()
        jobs.update(job_id, dataset=info, review=review, sample=report, approved=True, stage="train", train=None,
                    recordings_deleted=None,
                    split={**split, "status": "done"})
    except (audio.AudioError, pipeline.DatasetError) as e:
        jobs.update(job_id, split={**split, "status": "error", "message": str(e)[:500]})
    except Exception as e:  # report any failure to the page instead of leaving it spinning
        log.exception("cutting the recording failed for %s", job_id)
        jobs.update(job_id, split={**split, "status": "error", "message": f"could not cut the recording: {e}"[:500]})
    finally:
        up.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)


class Corrections(BaseModel):
    texts: dict[str, str]


@app.post("/api/jobs/{job_id}/transcripts")
def correct_transcripts(job_id: str, body: Corrections):
    """Corrected text for clips listed for review; an empty text leaves that clip out."""
    job = _job(job_id)
    if _splitting(job):
        raise HTTPException(409, "wait for the new recording to finish processing")
    if job.get("train"):
        raise HTTPException(409, "training has already used these transcripts; upload the recording again to change them")
    review = {r["id"]: r for r in job.get("review") or []}
    unknown = [cid for cid in body.texts if cid not in review]
    if unknown:
        raise HTTPException(422, f"not a clip under review: {unknown[0]}")
    try:
        info = pipeline.correct_transcripts(jobs.path(job_id), body.texts, MIN_OWN_CLIPS)
    except pipeline.DatasetError as e:
        raise HTTPException(422, str(e)) from None
    for cid, text in body.texts.items():
        text = " ".join(text.split())
        review[cid].update(text=text or review[cid]["text"], checked=True, left_out=not text)
    return jobs.update(job_id, dataset={**job["dataset"], **info}, review=list(review.values()))


@app.get("/api/jobs/{job_id}/clips/{clip_id}")
def review_clip(job_id: str, clip_id: str):
    """A clip listed for review, to listen to while correcting it."""
    job = _job(job_id)
    p = jobs.path(job_id) / "dataset" / "wav" / f"{clip_id}.wav"
    if clip_id not in {r["id"] for r in job.get("review") or []} or not p.exists():
        raise HTTPException(404, "no such clip")
    return FileResponse(p, media_type="audio/wav", headers={"Cache-Control": "no-store"})


def _run_preview(job_id: str) -> None:
    d = jobs.path(job_id)
    job = jobs.load(job_id)
    try:
        status = engine.health()
        if not status.get("ok"):  # say it plainly; the raw error goes last, for whoever has to fix it
            jobs.update(job_id, preview={"status": "error", "message": (
                "The cloning app is not answering, or not ready. Start Voicebox or VoiceStudio (or let it finish "
                "loading), then press Make preview again, or make a new voice from your own recordings. "
                f"Details: {status.get('detail', 'no reply')}")[:600]})
            return
        if _forget_profile(job):
            raise EngineError("could not remove the previous clone profile. Check the cloning app and try again.")
        jobs.update(job_id, engine_voice=None, engine_copy_left=None)
        jobs.update(job_id, preview={"status": "running", "step": "listening to your sample", "done": 0})
        ref = audio.make_reference(d / "sample.wav", d / "reference.wav", REF_SECONDS)
        transcript = asr.transcriber(engine)(ref)
        voice = engine.clone(ref, transcript, f"c2p-{job_id}")
        jobs.update(job_id, engine_voice=voice, engine_voice_made=time.time(), sample_transcript=transcript,
                    clone_model=CLONE_MODEL)  # the model card records what cloned this voice
        ref = speaker.embed(*audio.read_mono(d / "sample.wav"))
        sims, started = [], time.time()
        for i, text in enumerate(PREVIEW_SENTENCES, 1):
            jobs.update(job_id, preview={"status": "running", "step": f"speaking sentence {i} of "
                                         f"{len(PREVIEW_SENTENCES)}", "done": i - 1})
            out = engine.speak(voice, text, d / f"preview-{i}.wav")
            sims.append(round(speaker.similarity(ref, speaker.embed(*audio.read_mono(out))), 3))
        pipeline.record_speed(clone_s_per_sentence=(time.time() - started) / len(PREVIEW_SENTENCES))
        jobs.update(job_id, preview={"status": "done", "done": len(PREVIEW_SENTENCES), "similarity": sims,
                                     "files": [f"preview-{i}.wav" for i in range(1, len(PREVIEW_SENTENCES) + 1)]})
    except Exception as e:  # report any failure to the page instead of leaving it spinning
        log.exception("preview failed for %s", job_id)
        jobs.update(job_id, preview={"status": "error", "message": str(e)[:500]})


@app.post("/api/jobs/{job_id}/preview")
def start_preview(job_id: str):
    job = _job(job_id)
    _require_ack(job)
    if job.get("mode") == "own":
        raise HTTPException(409, "your own recordings skip the cloning preview")
    if _training(job):
        raise HTTPException(409, "wait for training to finish before making a preview")
    if not (job.get("sample") or {}).get("ok"):
        raise HTTPException(409, "record a good voice sample first")
    if _previewing(job):
        return job
    busy = _busy_elsewhere(job_id)
    if busy:
        raise HTTPException(409, "another voice is " + ("training" if busy == "training" else "making its preview")
                            + "; try again when it finishes")
    job = jobs.update(job_id, preview={"status": "queued"}, approved=None)
    worker.submit(_run_preview, job_id)
    return job


class Approval(BaseModel):
    approved: bool


@app.post("/api/jobs/{job_id}/approve")
def approve(job_id: str, body: Approval):
    job = _job(job_id)
    if job["preview"].get("status") != "done":
        raise HTTPException(409, "no finished preview yet")
    return jobs.update(job_id, approved=body.approved, stage="train" if body.approved else "sample")


class TrainRequest(BaseModel):
    tier: str


def _training(job: dict) -> bool:
    return (job.get("train") or {}).get("status") in pipeline.ACTIVE


def _previewing(job: dict) -> bool:
    return (job.get("preview") or {}).get("status") in ("queued", "running")


def _busy_elsewhere(job_id: str) -> str | None:
    """One job at a time (each uses the whole computer, and a GPU may not fit two): what another voice is doing,
    "training" (or waiting to) or "preview", else None."""
    for other in _all_jobs():
        if other["id"] == job_id:
            continue
        if _training(other):
            return "training"
        if _previewing(other):
            return "preview"
    return None


@app.post("/api/jobs/{job_id}/train")
def start_training(job_id: str, body: TrainRequest):
    job = _job(job_id)
    _require_ack(job)
    if _splitting(job):
        raise HTTPException(409, "still reading your recording; training can start when it is cut into clips")
    if job.get("approved") is not True:
        raise HTTPException(409, "approve the preview first")
    if body.tier not in OFFERED_TIERS:
        raise HTTPException(422, "unknown training option")
    if _training(job):
        return job
    busy = _busy_elsewhere(job_id)
    if busy == "preview":  # a preview takes minutes; training waits only for other trainings
        raise HTTPException(409, "another voice is making its preview; try again when it finishes")
    (jobs.path(job_id) / pipeline.CANCEL_FLAG).unlink(missing_ok=True)
    train = ({"status": "queued", "step": "Waiting for the voice ahead of it to finish", "queued_at": time.time()}
             if busy else {"status": "starting", "step": "Starting"})
    job = jobs.update(job_id, stage="train", train={"tier": body.tier, **train},
                      piper_name=pipeline.chosen_piper_name(job_id, job))
    train_worker.submit(pipeline.run, job_id, body.tier, engine)  # one worker: waiting voices run in turn
    return job


@app.post("/api/jobs/{job_id}/cancel")
def cancel_training(job_id: str):
    """Stop training at the next safe point. Everything made so far is kept; Start continues from there."""
    job = _job(job_id)
    if not _training(job) or job["train"].get("status") == "cancelling":
        return job
    if job["train"].get("status") == "queued":  # not started: out of the line at once (its turn is skipped)
        return pipeline.finish_cancel(job_id)
    return pipeline.request_cancel(job_id)


def _finished_voice(job_id: str) -> tuple[Path, str]:
    """The job's out folder and voice name, or 409 if there is no finished .onnx yet."""
    tr = _job(job_id).get("train") or {}
    if tr.get("status") != "done":
        raise HTTPException(409, "the voice is not ready yet")
    out = jobs.path(job_id) / "out"
    name = tr["voice_name"]
    if not (out / f"{name}.onnx").exists():
        raise HTTPException(409, "the voice file is missing; train again")
    return out, name


class Speak(BaseModel):
    text: str


@app.post("/api/jobs/{job_id}/speak")
def speak(job_id: str, body: Speak):
    """Try your voice: the finished .onnx reads a line the person typed. The newest one is kept as my-sentence.wav
    (served below and put in the download)."""
    text = " ".join(body.text.split())
    if not text:
        raise HTTPException(422, "type a sentence first")
    if len(text) > MAX_SPEAK:
        raise HTTPException(422, f"{MAX_SPEAK} characters at most, please")
    out, name = _finished_voice(job_id)
    fd, tmp = tempfile.mkstemp(dir=out, prefix="my-sentence.", suffix=".part.wav")  # two quick clicks don't collide
    os.close(fd)
    tmp = Path(tmp)
    try:
        trainer.synthesize(out / f"{name}.onnx", text, tmp)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(500, f"the voice could not speak that line: {e}") from None
    tmp.chmod(0o644)  # mkstemp makes it owner-only; the voice's other files (and the unzipped copy) are 644
    os.replace(tmp, out / "my-sentence.wav")
    return {"file": "my-sentence.wav", "text": text}


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str):
    out, name = _finished_voice(job_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in (f"{name}.onnx", f"{name}.onnx.json", "MODEL_CARD.md", "README.txt"):
            if (out / f).exists():
                z.write(out / f, f"{name}/{f}")
        if (out / "sample-1.wav").exists():  # the finished voice speaking, to check the download plays
            z.write(out / "sample-1.wav", f"{name}/test-sentence.wav")
        if (out / "my-sentence.wav").exists():  # the last line the person tried in "Try your voice"
            z.write(out / "my-sentence.wav", f"{name}/my-sentence.wav")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})


RECORDINGS = ("sample.wav", "reference.wav", "consent.wav", "up.wav", "preview-1.wav", "preview-2.wav",
              "preview-3.wav", "dataset", "dataset.new", "train", "old", "work.json", "recording.upload", "recording.wav")


def _forget_profile(job: dict) -> str | None:
    """Retry an earlier failed removal when deleting the remaining project."""
    voice = job.get("engine_voice") or job.get("engine_copy_left")
    if voice:
        try:
            engine.forget(voice)
        except EngineError as e:
            log.warning("could not remove voice %s from the cloning app: %s", voice, e)
            return voice
    return None


@app.delete("/api/jobs/{job_id}/recordings")
def delete_recordings(job_id: str):
    """Delete the person's recordings and everything made from them (clips, checkpoints, the cloning engine's copy)
    but keep a finished voice so it can still be downloaded."""
    job = _job(job_id)
    if _training(job):
        raise HTTPException(409, "pause the training first")
    _refuse_while_working(job)
    left = _forget_profile(job)
    d = jobs.path(job_id)
    paths = [d / name for name in RECORDINGS]
    paths.extend(d.glob("sample-upload-*"))
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    done = (job.get("train") or {}).get("status") == "done"
    return jobs.update(job_id, recordings_deleted=time.time(), engine_voice=None, engine_copy_left=left,
                       sample=None, consent=None, sample_transcript=None, split=None,
                       dataset=None, review=None, preview={"status": "idle"}, approved=None,
                       stage="train" if done else "sample", **({} if done else {"train": None}))


@app.get("/api/jobs/{job_id}/out/{name}")
def out_file(job_id: str, name: str):
    _job(job_id)
    p = jobs.path(job_id) / "out" / name
    if name not in SERVED_OUT or not p.exists():
        raise HTTPException(404, "no such file")
    return FileResponse(p, media_type="audio/wav", headers={"Cache-Control": "no-store"})


def _refuse_while_working(job: dict) -> None:
    """The preview and the cutting of a recording run in the background and would keep writing into what is deleted."""
    if _previewing(job):
        raise HTTPException(409, "the preview is being made; delete when it is finished")
    if _splitting(job):
        raise HTTPException(409, "your recording is being cut into clips; delete when that is finished")


@app.on_event("startup")
def resume_training():
    """Continue any training that was running when the app stopped (every stage is resumable)."""
    for job in _all_jobs():  # cutting a recording is not resumable: say so, and allow a new upload
        if _splitting(job):
            for n in ("recording.upload", "recording.wav"):
                (jobs.path(job["id"]) / n).unlink(missing_ok=True)
            jobs.update(job["id"], split={**job["split"], "status": "error",
                                          "message": "the app restarted while reading your recording; upload it again"})
        if _previewing(job):  # nor is a preview; left "running" it would block every other voice
            jobs.update(job["id"], preview={"status": "error",
                                            "message": "the app restarted while making it; press Make preview again"})
    # The one that was running first, then the waiting ones in their order.
    order = sorted((j for j in _all_jobs() if _training(j)),
                   key=lambda j: (j["train"].get("status") == "queued", j["train"].get("queued_at") or 0))
    for job in order:
        if job["train"].get("status") == "cancelling" or pipeline.cancel_requested(job["id"]):
            log.warning("training for %s was being cancelled when the app stopped; marking it stopped", job["id"])
            pipeline.finish_cancel(job["id"])
        else:
            log.warning("resuming training for %s", job["id"])
            train_worker.submit(pipeline.run, job["id"], job["train"]["tier"], engine)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = _job(job_id)
    if _training(job):
        raise HTTPException(409, "this voice is training; wait for it to finish before deleting")
    _refuse_while_working(job)
    left = _forget_profile(job)
    jobs.delete(job_id)
    return {"deleted": job_id, "engine_copy_left": left}


@app.get("/api/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str):
    _job(job_id)
    p = jobs.path(job_id) / name
    if name not in SERVED_FILES or not p.exists():
        raise HTTPException(404, "no such file")
    return FileResponse(p, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.get("/")
def index():
    return FileResponse(UI / "index.html")


app.mount("/ui", StaticFiles(directory=UI), name="ui")
