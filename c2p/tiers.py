"""Training tiers: how many sentences the cloning model speaks.
The number of training epochs is set by the engine (piper-voice-builder) from the amount of audio."""

TIERS = {
    "quick": {"sentences": 300, "epochs": None, "label": "Quick"},
    "standard": {"sentences": 800, "epochs": None, "label": "Standard"},
    "best": {"sentences": 1300, "epochs": None, "label": "Best"},
    # small end-to-end check for development; offered only when C2P_TIERS lists it. 64 sentences, so that about
    # 80% clear clips still meets the engine's 50-clip minimum.
    "test": {"sentences": 64, "epochs": 2, "label": "Pipeline test", "hidden": True},
}
