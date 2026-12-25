"""Clone engine backed by a running Voicebox (https://github.com/jamiepine/voicebox, MIT).

Uses Voicebox's HTTP API: voice profiles + samples for cloning, the OpenAI-compatible
/v1/audio/speech and /v1/audio/transcriptions endpoints for speech and Whisper.
"""
from __future__ import annotations

import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from .base import CloneEngine, EngineError


HEALTH_TIMEOUT = 5  # seconds; the 900 s timeout is for speaking


class VoiceboxEngine(CloneEngine):
    name = "voicebox"
    label = "Voicebox"  # in messages; VoiceStudio reuses this code

    def __init__(self, url: str = "http://127.0.0.1:17493", model: str = "qwen-tts-0.6B",
                 asr_model: str = "whisper-base", timeout: float = 900):
        self.url, self.model, self.asr_model, self.timeout = url.rstrip("/"), model, asr_model, timeout

    # --- HTTP helpers -------------------------------------------------------------------------
    def _req(self, method: str, path: str, body: bytes | None = None, ctype: str | None = None,
             timeout: float | None = None) -> bytes:
        req = urllib.request.Request(self.url + path, data=body, method=method)
        if ctype:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise EngineError(f"{self.label} {method} {path}: HTTP {e.code} {e.read()[:300]!r}", status=e.code) from None
        except OSError as e:
            raise EngineError(f"{self.label} not reachable at {self.url}: {e}") from None

    def _json(self, method: str, path: str, payload: dict) -> dict:
        return json.loads(self._req(method, path, json.dumps(payload).encode(), "application/json") or b"{}")

    def _multipart(self, path: str, fields: dict[str, str], files: dict[str, Path]) -> bytes:
        boundary = uuid.uuid4().hex
        parts: list[bytes] = []
        for k, v in fields.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        for k, p in files.items():
            ct = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{p.name}"\r\n'
                         f"Content-Type: {ct}\r\n\r\n".encode() + p.read_bytes() + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        return self._req("POST", path, b"".join(parts), f"multipart/form-data; boundary={boundary}")

    # --- CloneEngine ------------------------------------------------------------------------------
    def health(self) -> dict:
        try:
            h = json.loads(self._req("GET", "/health", timeout=HEALTH_TIMEOUT))
            if not isinstance(h, dict):
                raise ValueError("not a health reply")
            return {"ok": True, "detail": f"Voicebox {h.get('status', 'ok')}"}
        except Exception as e:  # anything else answering on that port is not a cloning app we can use
            return {"ok": False, "detail": str(e)[:300]}

    def clone(self, sample_wav: Path, transcript: str, label: str) -> str:
        prof = self._json("POST", "/profiles", {"name": label[:100], "language": "en", "voice_type": "cloned",
                                                 "description": "voice-to-piper job"})
        pid = prof.get("id")
        if not pid:
            raise EngineError(f"Voicebox did not return a profile id: {prof}")
        try:
            self._multipart(f"/profiles/{pid}/samples", {"reference_text": transcript}, {"file": sample_wav})
        except EngineError:
            try:
                self.forget(pid)
            except EngineError:
                pass  # the error that matters is the one being raised
            raise
        return pid

    def speak(self, voice_id: str, text: str, out_wav: Path) -> Path:
        audio = self._req("POST", "/v1/audio/speech", json.dumps(
            {"model": self.model, "voice": voice_id, "input": text, "response_format": "wav"}).encode(),
            "application/json")
        if audio[:4] != b"RIFF":
            raise EngineError(f"{self.label} returned no WAV: {audio[:200]!r}")
        out_wav.write_bytes(audio)
        return out_wav

    def transcribe(self, wav: Path) -> str:
        r = json.loads(self._multipart("/v1/audio/transcriptions", {"model": self.asr_model}, {"file": wav}))
        return r.get("text", "").strip()

    def forget(self, voice_id: str) -> None:
        """Delete the voice from the cloning app. Raises EngineError if it may still be there."""
        try:
            self._req("DELETE", f"/profiles/{voice_id}")
        except EngineError as e:
            if e.status != 404:  # 404: already gone
                raise
