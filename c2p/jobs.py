"""Job folders: one per voice being made. State lives in job.json; files sit beside it."""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

DATA = Path(os.environ.get("C2P_DATA", Path.home() / ".local/share/voice-to-piper")).resolve() / "jobs"
_ID = re.compile(r"^[0-9a-f]{16}$")
_lock = threading.Lock()


class JobNotFound(Exception):
    pass


def _dir(job_id: str) -> Path:
    if not _ID.match(job_id):
        raise JobNotFound(job_id)
    d = DATA / job_id
    if not (d / "job.json").exists():
        raise JobNotFound(job_id)
    return d


def create() -> dict:
    job_id = secrets.token_hex(8)
    d = DATA / job_id
    d.mkdir(parents=True, mode=0o700)
    job = {"id": job_id, "created": time.time(), "stage": "sample", "sample": None, "consent": None,
           "preview": {"status": "idle"}, "approved": None, "engine_voice": None}
    (d / "job.json").write_text(json.dumps(job, indent=2))
    return job


def path(job_id: str) -> Path:
    return _dir(job_id)


def load(job_id: str) -> dict:
    return json.loads((_dir(job_id) / "job.json").read_text())


def update(job_id: str, **changes) -> dict:
    with _lock:
        d = _dir(job_id)
        job = json.loads((d / "job.json").read_text())
        job.update(changes)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job, indent=2))
        tmp.replace(d / "job.json")
        return job


def delete(job_id: str) -> None:
    shutil.rmtree(_dir(job_id))
