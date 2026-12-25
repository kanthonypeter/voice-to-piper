"""Interface every clone engine implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class EngineError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status  # the HTTP status, when the cloning app answered with an error


class CloneEngine(ABC):
    name = "base"

    @abstractmethod
    def health(self) -> dict:
        """{"ok": bool, "detail": str}"""

    @abstractmethod
    def clone(self, sample_wav: Path, transcript: str, label: str) -> str:
        """Create a voice from a sample; return the engine's voice id."""

    @abstractmethod
    def speak(self, voice_id: str, text: str, out_wav: Path) -> Path:
        """Synthesize text in the cloned voice to a WAV file."""

    @abstractmethod
    def transcribe(self, wav: Path) -> str:
        """Speech to text (used to check the clips it speaks)."""

    def forget(self, voice_id: str) -> None:
        """Delete the engine-side voice (optional)."""
