# Settings (`voice-to-piper.env`)

The installer writes this file next to `run.sh`. It holds shell lines that `./run.sh` reads, so quote a value that has spaces. Running `./install.sh` again keeps the file as it is. The installer creates new files with owner-only access. For an existing file, use `chmod 600 voice-to-piper.env` before adding a key. Load settings only from a file you trust.

| Setting | Default |
|---|---|
| `C2P_DATA` | `~/.local/share/voice-to-piper` (job folders; contain voice recordings) |
| `C2P_ENGINE` | `voicebox` (or `voicestudio`) |
| `C2P_VOICEBOX_URL` / `C2P_VOICESTUDIO_URL` | `http://127.0.0.1:17493` / `http://127.0.0.1:3900` |
| `C2P_VOICESTUDIO_KEY` | VoiceStudio API key, if yours needs one |
| `C2P_CLONE_MODEL` | Voicebox: the model it clones with (default `qwen-tts-1.7B`). VoiceStudio: the model selected in it (e.g. `omnivoice`); unset, the card says "check that model's licence". Each voice's model card records the model used for its preview |
| `C2P_DEVICE` | what the installer chose (`gpu` or `cpu`) |
| `C2P_DEVICE_NOTE` | optional text shown on the page about the device |
| `C2P_TIERS` | `quick,standard,best` (`test` = 64-sentence pipeline check). Best is never offered unless the engine was installed for a GPU |
| `C2P_BASE_CKPT` | the downloaded LJSpeech medium checkpoint. Another must be a single-speaker Piper *medium* training checkpoint (`.ckpt`); training checks its layers first and stops if they do not fit. Only English has been tested. Use only a file you trust (loading a `.ckpt` can run code); the model card records it by checksum and leaves its licence to you |
| `C2P_ENGINE_DIR`, `C2P_PIPER_PY` | the training engine folder and its Python (default: `piper-voice-builder/.venv`) |
| `C2P_MIN_OWN_CLIPS`, `C2P_MAX_ZIP_MB` | `50` (can be raised, not lowered), `2048` (own recordings) |
| `C2P_MAX_RECORDING_MIN` | `180`: the longest single recording that is cut into clips (longer is cut off) |
| `C2P_REF_SECONDS` | `18`: how much of your sample the cloning app gets as its reference |
| `C2P_PAUSE_GRACE_S` | `900` (how long Pause waits for the engine to save before stopping it) |
| `C2P_MODEL_DIR` | `~/.cache/voice-to-piper` (speaker-check model; downloaded by the installer) |
| `C2P_CPU_THREADS` | `4`: CPU threads for the speaker check |
| `C2P_WHISPER_MODEL` | `base.en`: the bundled speech recognition (faster-whisper, MIT) that checks each clip says its sentence |
| `C2P_ASR` | `whisper`; `engine` uses the cloning app's speech recognition to check cloned sentences (long recordings use Whisper and ZIP uploads use your own transcripts) |
| `C2P_HOST`, `C2P_PORT` | `127.0.0.1`, `3920` (`run.sh`; see [remote access](../README.md#your-data-and-the-network)) |
