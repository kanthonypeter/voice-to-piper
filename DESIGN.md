# How voice-to-piper works

The [web app](README.md) provides two ways to prepare training audio. Both use the same
[command-line training engine](piper-voice-builder/README.md) and export a Piper model and settings.
See the [workflow diagrams](docs/diagrams/voice-to-piper-flow.html) for a visual tour.

## From audio to a voice

| Stage | Your own recordings | Short sample |
|---|---|---|
| Start | Name the voice and acknowledge permission | Same |
| Audio | Upload a long recording or a ZIP of clips and transcripts | Record or upload a sample |
| Review | For long audio, review the uncertain sentences and correct or exclude clips | Listen to the preview and approve it or replace the sample |
| Prepare | Use at least 50 usable clips | Generate the selected number of sentences and filter them with speech recognition |
| Train | Fine-tune the base checkpoint on the accepted clips | Same |
| Export | Listen to samples, try a custom line and download the ZIP | Same |

## Components

- `ui/` contains the HTML, JavaScript and CSS. The browser calls the API on the same origin.
- `c2p/app.py` serves the page, handles uploads and checks permission and project state.
  The checkbox records the user's acknowledgement. It does not verify the speaker's identity.
- `c2p/audio.py` decodes audio using FFmpeg or PyAV and checks short samples for problems such as clipping.
- `c2p/asr.py` and `c2p/split.py` transcribe and split long recordings. ZIP imports supply their own transcripts.
- `c2p/engines/` connects to Voicebox or VoiceStudio for short-sample cloning.
  A recordings-only project skips that service.
- `c2p/pipeline.py` prepares clips, tracks progress and assembles the download.
  `c2p/speaker.py` compares speaker embeddings. Its similarity score is a diagnostic, not proof of identity.
- `c2p/trainer.py` invokes `piper-voice-builder/pvb.py build` in a separate process.
  The engine plans training, writes checkpoints, exports ONNX and checks that the voice can synthesize audio.

## Project state and recovery

Each project has a folder under `C2P_DATA/jobs/`. `job.json` holds the current stage and progress.
The browser remembers the active project ID locally. Closing a tab leaves the server running.
Use one server process per data directory. Its training queue runs one build at a time.

Pausing requests a checkpoint after the current batch. The engine exits with code 3 after a successful pause.
Resume uses the latest checkpoint. Audio preparation and preview generation may need to be restarted after
an interruption. Changing tiers can move previous training into `old/`.

## Privacy

The app has no account system. Everyone who can reach the server has access to its projects.
Keep the default loopback binding or protect access externally. Review the
[storage and deletion details](README.md#your-data-and-the-network) and
[service settings](docs/CONFIGURATION.md) before working with real voices.
