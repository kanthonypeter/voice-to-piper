"""What the page says about the cloning model in use: licence, GPU need, speed and how close it sounds.

Closeness and speed come from the M6 test (2026-12-17: four real speakers, clean
~20 s references, B70 GPU): similarity to the real speaker as a share of the real recordings' own score. A model that
was not in that test says so (closeness None). Seconds per sentence on a CPU are rough guesses, not measurements; the
app replaces both speeds with this computer's own once the preview has run.
"""
from __future__ import annotations

CARDS = {
    "qwen3-tts-1.7b": {"name": "Qwen3-TTS 1.7B", "licence": "Apache-2.0", "personal_only": False,
                       "gpu": "recommended", "closeness": 0.94, "s_per_sentence": {"gpu": 13.1, "cpu": 60.0}},
    "qwen-tts-0.6b": {"name": "Qwen3-TTS 0.6B", "licence": "Apache-2.0", "personal_only": False,
                      "gpu": "recommended", "closeness": 0.92, "s_per_sentence": {"gpu": 14.2, "cpu": 30.0}},
    "chatterbox": {"name": "Chatterbox", "licence": "MIT", "personal_only": False,
                   "gpu": "recommended", "closeness": 0.91, "s_per_sentence": {"gpu": 8.1, "cpu": 40.0}},
    "luxtts": {"name": "LuxTTS", "licence": "Apache-2.0", "personal_only": False,
               "gpu": "optional", "closeness": 0.89, "s_per_sentence": {"gpu": 3.2, "cpu": 15.0}},
    "omnivoice": {"name": "OmniVoice", "licence": "CC BY-NC weights (noncommercial)", "personal_only": True,
                  "gpu": "recommended", "closeness": None, "s_per_sentence": {"gpu": 10.0, "cpu": 90.0}},
}
ALIASES = {"qwen-tts-1.7b": "qwen3-tts-1.7b", "qwen3-tts-0.6b": "qwen-tts-0.6b", "chatterbox-turbo": "chatterbox"}
DEFAULT = "qwen3-tts-1.7b"


def clone_card(engine: str, model: str | None) -> dict:
    """The card for the model that actually clones. VoiceStudio clones with whichever model it has selected, so
    without C2P_CLONE_MODEL saying which, the page must not claim one (and its licence)."""
    if engine == "voicestudio" and not model:
        return {"id": "voicestudio", "name": "VoiceStudio's selected model", "licence": "check that model's licence",
                "personal_only": None, "gpu": "recommended", "closeness": None,
                "s_per_sentence": {"gpu": 15.0, "cpu": 90.0}}
    return card_for(model)


def card_for(model: str | None) -> dict:
    key = (model or DEFAULT).lower()
    key = ALIASES.get(key, key)
    card = CARDS.get(key)
    if card is None:  # a model we have no facts about: say so rather than guess
        return {"id": key, "name": model, "licence": "check the model's licence", "personal_only": None,
                "gpu": "unknown", "closeness": None, "s_per_sentence": {"gpu": 15.0, "cpu": 90.0}}
    return {"id": key, **card}
