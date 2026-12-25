"""Clone engine backed by a running VoiceStudio (https://github.com/debpalash/VoiceStudio, AGPL-3.0).

Uses its HTTP API: voice profiles (multipart ref_audio + ref_text) and the
OpenAI-compatible /v1/audio/speech and /v1/audio/transcriptions endpoints. Which TTS model clones (for example
OmniVoice, whose weights are CC BY-NC) is whatever that VoiceStudio has selected; check its licence before any
non-private use.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .base import EngineError
from .voicebox import HEALTH_TIMEOUT, VoiceboxEngine


class VoiceStudioEngine(VoiceboxEngine):
    name = "voicestudio"
    label = "VoiceStudio"

    def __init__(self, url: str = "http://127.0.0.1:3900", api_key: str | None = None, timeout: float = 900):
        super().__init__(url=url, model="tts-1", asr_model="whisper-1", timeout=timeout)
        self.api_key = api_key or os.environ.get("C2P_VOICESTUDIO_KEY") or None

    def _req(self, method, path, body=None, ctype=None, timeout=None):
        if not self.api_key:
            return super()._req(method, path, body, ctype, timeout)
        import urllib.error
        import urllib.request
        req = urllib.request.Request(self.url + path, data=body, method=method)
        req.add_header("Authorization", "Bearer " + self.api_key)
        if ctype:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise EngineError(f"VoiceStudio {method} {path}: HTTP {e.code} {e.read()[:300]!r}", status=e.code) from None
        except OSError as e:
            raise EngineError(f"VoiceStudio not reachable at {self.url}: {e}") from None

    def health(self) -> dict:
        try:
            h = json.loads(self._req("GET", "/health", timeout=HEALTH_TIMEOUT))
            if not isinstance(h, dict):
                raise ValueError("not a health reply")
            return {"ok": h.get("status") == "ok", "detail": f"VoiceStudio {h.get('version', '')} ({h.get('device', '?')}), "
                                                           f"status {h.get('status')!r}"}
        except Exception as e:  # anything else answering on that port is not a cloning app we can use
            return {"ok": False, "detail": str(e)[:300]}

    def clone(self, sample_wav: Path, transcript: str, label: str) -> str:
        prof = json.loads(self._multipart("/profiles", {"name": label[:100], "ref_text": transcript,
                                                        "language": "en"}, {"ref_audio": sample_wav}))
        pid = prof.get("id") or prof.get("profile_id") or (prof.get("profile") or {}).get("id")
        if not pid:
            raise EngineError(f"VoiceStudio did not return a profile id: {str(prof)[:300]}")
        return pid
