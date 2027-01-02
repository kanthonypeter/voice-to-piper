<h1 align="center">voice-to-piper</h1>

<p align="center">
  <strong>Train an offline Piper voice from your own recordings in a Linux web app.</strong><br/>
  Download a ZIP containing the <code>.onnx</code> model, its settings and a sample.
  Use it with <a href="https://github.com/OHF-Voice/piper1-gpl">Piper</a> on a computer,
  Raspberry Pi or Home Assistant system.
</p>

<p align="center">
  <a href="https://github.com/kanthonypeter/voice-to-piper/actions/workflows/tests.yml"><img src="https://github.com/kanthonypeter/voice-to-piper/actions/workflows/tests.yml/badge.svg?branch=main" alt="Automatic tests" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-GPL--3.0--or--later-blue" alt="Licence: GPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/python-3.11%E2%80%933.14-blue" alt="Python 3.11–3.14" />
  <img src="https://img.shields.io/badge/platform-Linux-lightgrey" alt="Platform: Linux" />
  <img src="https://img.shields.io/badge/GPU-optional%20(Intel%20Arc%20%C2%B7%20NVIDIA)%20or%20CPU-lightgrey" alt="GPU optional" />
  <img src="https://img.shields.io/badge/status-early%20development-orange" alt="Status: early development" />
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#use-it-in-home-assistant">Home Assistant</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#how-long-does-it-take">How long</a> ·
  <a href="#troubleshooting">Troubleshooting</a> ·
  <a href="docs/TESTED.md">What has been tested</a> ·
  <a href="docs/CONFIGURATION.md">Settings</a>
</p>

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/images/start.jpg" alt="Start page: your voices, and the choice between cloning from a short sample and using your own recordings" width="100%" /><br/><sub>Start screen from a test build. Choose a recording or a short sample.</sub></td>
    <td width="50%" valign="top"><img src="docs/images/voice-ready.jpg" alt="Finished voice: three sample sentences, Try your voice and the Download button" width="100%" /><br/><sub>Download screen from a two-pass synthetic test. The score illustrates the interface, not full training quality.</sub></td>
  </tr>
</table>

## Choose a way to make your voice

| What you have | Choose | What happens |
|---|---|---|
| A recording of you reading for at least five minutes, ideally 25 or more | **Use my own recordings** | Whisper cuts the audio into sentences and flags uncertain text for review. No cloning service is required. |
| At least 50 short clips with their transcripts | **Use my own recordings** | Upload a [ZIP with metadata.csv](#how-it-works). The app checks the files and uses the text you supply. |
| About 30 seconds of clear speech | **Clone from a short sample** | A separate Voicebox or VoiceStudio service generates a preview. Approve it to generate training clips. |

The app currently supports US English. Use your own voice or get the speaker’s permission first.
You can close the page while training runs, queue several voices, pause and resume training, and try a
sentence before downloading. **Delete my recordings** keeps the finished voice available.

> **For a single user on a trusted machine.** The app has no login. Keep the default loopback address
> unless you have protected access to the server. [Read about privacy and remote access](#your-data-and-the-network).

## Quick start

Linux with Python 3.11–3.14, git, a C compiler and CMake. On Ubuntu:

```bash
sudo apt install python3-venv python3-dev build-essential git cmake
```

```bash
git clone https://github.com/kanthonypeter/voice-to-piper.git
cd voice-to-piper
./install.sh            # asks GPU or CPU and which cloning app you run
./run.sh                # then open http://127.0.0.1:3920
```

Open [the local app](http://127.0.0.1:3920) on the machine running `./run.sh`.
For your first voice, choose **Use my own recordings**, name the voice, confirm permission and press **Start**.
Upload your audio, review any flagged transcripts, then press **Start training**.

If you only have recordings, accept the default cloning setting during installation. You can ignore the
offline cloning message. For a noninteractive CPU installation, use `./install.sh --device cpu --clone voicebox`.
The installer saves that choice without installing Voicebox. It leaves GPU drivers and system packages to you.

## Requirements

| | Needed |
|---|---|
| System | Linux (tested: Ubuntu 24.04 and 26.04) |
| Python | 3.11–3.14 with its `venv` module and headers (tested: 3.12, 3.13, 3.14). A Python that is not the distribution's default needs its own packages, for example `python3.13-venv python3.13-dev`; the installer names them |
| Tools | git, a C compiler, CMake |
| GPU (optional) | **Intel Arc:** Intel's compute runtime and graphics compiler (Ubuntu 26.04: `sudo apt install libze-intel-gpu1 libze1 intel-opencl-icd`) and your user in the `render` group. **NVIDIA:** a driver that supports CUDA 12.8 (570 or newer; tested with 580). AMD and Apple code paths are written but not tested |
| Disk | About 1.1 GB for models, roughly 2 GB (CPU) or 8 GB (GPU) for the environment, plus at least 10 GB for checkpoints and space for your audio |
| Cloning (optional) | A running [Voicebox](https://github.com/jamiepine/voicebox) (MIT source) or [VoiceStudio](https://github.com/debpalash/VoiceStudio) (AGPL-3.0) on the same computer, installed separately; their models are several GB each. Cloning has been tested with VoiceStudio; Voicebox is not yet tested with this app. Your own recordings train without one |

The installer puts Python packages in `piper-voice-builder/.venv` and downloads the LJSpeech medium Piper checkpoint to
fine-tune from (846 MB, public domain), the Whisper base.en speech recognition model (about 140 MB) and the
speaker-check model (about 85 MB), so the recordings workflow can run offline. Cloning also needs the selected engine and its models. If the connection drops, the base download carries
on from where it stopped (up to 5 tries); if it still fails, run `./install.sh` again and it continues. Your choices
are saved in `voice-to-piper.env` ([settings](docs/CONFIGURATION.md)); running the installer again keeps that file.
With VoiceStudio, set `C2P_CLONE_MODEL` there to the model selected in it (for example `omnivoice`), so the page
shows that model's licence.

**In a container** (Docker, Kubernetes), give it shared memory: `docker run --shm-size 2g …` (Docker's default is
64 MB). With less, training still runs, with fewer data-loader workers.

## How it works

```mermaid
flowchart TD
    A["Name the voice and tick the consent box"] --> B{"How is it made?"}
    B -->|"Clone from a short sample"| C["Record or upload about 30 s"]
    C --> D["Make preview: the cloning app speaks a few sentences in your voice"]
    D -->|"Sounds like me"| E["The cloning app speaks a few hundred sentences, each is checked with Whisper"]
    B -->|"Use my own recordings"| F["Upload one long recording, or a zip of clips"]
    F --> G["Review Whisper transcripts for long recordings or use the text in your ZIP"]
    E --> H["Start training: Piper fine-tunes the LJSpeech base on your clips"]
    G --> H
    H -->|"Pause / Resume"| H
    H --> I["Export the .onnx, smoke-test it, write the model card"]
    I --> J["Listen, try a line, download the .zip"]
```

**Clone from a short sample.** Record or upload about 30 seconds (an upload over 50 MB is refused; only the first 90
seconds are used). **Make preview** asks the cloning app to speak a few sentences in your voice. If it sounds like
you, press **Sounds like me**, choose a tier and press **Start training**. The cloning service generates the
sentences and Whisper checks them before Piper learns from the accepted clips.

**Use my own recordings.** Upload one long recording of yourself reading (mp3, wav, m4a…; at least about 5 minutes,
25 or more is best). Whisper writes down what you say, the app cuts it into sentences, then listens to each cut clip
again on its own. Clips with words it was unsure of, and clips where the second listen heard something else ("Heard
on its own", with a **Use this** button), are listed for you to listen to and correct. You can leave out any of them
as long as 50 clips remain, and put one back until training starts; **Start training** saves corrections you have
not saved yet. Nothing is cloned. The page offers a sample `metadata.csv` of 300 sentences to record from.

Or upload a `.zip` you made yourself, with at least 50 clips:

```text
voice.zip
├── metadata.csv        # one line per clip: clip_id|text   (clip_id.wav|text works too)
└── wav/
    ├── clip_0001.wav
    ├── clip_0002.wav
    └── …
```

```text
clip_0001|The birch canoe slid on the smooth planks.
clip_0002|Glue the sheet to the dark blue background.
```

Already have one clip per sentence but no `metadata.csv`? `./make-metadata.sh FOLDER` writes it with Whisper, lists
the clips worth a listen, and with `--zip voice.zip` packs a zip the page accepts. See
[docs/MAKE_METADATA.md](docs/MAKE_METADATA.md).

**Training.** The app runs the training engine, [`piper-voice-builder/`](piper-voice-builder/README.md), as a
separate process. The engine checks the dataset, on a GPU times a few settings on your data (on a CPU it uses tested
defaults), plans the batch size and number of epochs, trains, exports the `.onnx` on the CPU, smoke-tests it and
writes the model card. The tier you pick (Quick, Standard, Best) sets only how many sentences are cloned; the engine
sizes the training. On a CPU, cloning offers Quick and Standard only, and training uses Piper's 16 kHz ("low") size,
which takes about 28% less CPU time.

## How long does it take?

| Computer | Voice | Time |
|---|---|---|
| Intel Arc Pro B70 | Quick, 120 own clips | **35 min** measured |
| Intel Arc Pro B70 | one 4.6-minute recording, 53 clips | **33 min** measured (page said "at most 36 min") |
| NVIDIA Tesla T4 (free Colab) | Quick, 120 own clips | **67 min** measured |
| 8-core CPU | 60 own clips | about 4 h, page estimate |
| 8-core CPU | cloned Quick voice | most of a day: about 5 h cloning and 11.5 h training, page estimate after one test run (before any run it says about 19 h training) |

The CPU rows are estimates. A full CPU build has yet to be timed from start to finish. For larger datasets,
allow up to several days on eight cores. The page estimates the time based on the training server.

## Pause, resume and saves

**Pause** asks the engine to finish the current batch and save a checkpoint. **Resume** reloads the checkpoint.
If you stop partway through an epoch, the data loader may repeat some clips. Training also saves every 10 minutes
and every few epochs. After an interruption, the next run uses the most recent completed checkpoint.
The app keeps generated clips so cloning can resume too.

On a slow machine, Pause waits up to 15 minutes (`C2P_PAUSE_GRACE_S`) for a checkpoint before stopping the
engine. Switching tiers starts a new training run and moves the previous work to `old/` in the project folder.

## What you download

```text
en_US-<name>-<quality>/                      # e.g. en_US-launch_check-medium for a voice called "Launch check"
├── en_US-<name>-<quality>.onnx              # the voice (rename it if you like; keep the two names matching)
├── en_US-<name>-<quality>.onnx.json         # its settings
├── MODEL_CARD.md                            # where it came from, base model, licence, consent
├── README.txt
├── test-sentence.wav                        # the finished voice speaking
└── my-sentence.wav                          # the last line you tried, if any
```

`<name>` is the name you gave the voice in plain lowercase letters, digits and `_` (at most 32), fixed when training
starts. A name with none of those, such as one in another alphabet, becomes `myvoice_<id>`.

Under **Try your voice**, type up to 300 characters and press **Speak**: the server runs the `.onnx` with Piper on its CPU (about a second per sentence in our CPU test) and the page plays it.

## Use it in Home Assistant

<img src="docs/images/home-assistant-voice.jpg" alt="Home Assistant's assistant settings: Text-to-speech set to piper, language en_US, voice my_voice (medium)" width="640" />

You need Piper set up in Home Assistant first ([Home Assistant's guide](https://www.home-assistant.io/integrations/piper/)).

1. Unzip the download. You need the `.onnx` and the `.onnx.json`.
2. Add both files to Piper. In the Piper app, press **Open Web UI** and upload them, or copy them to `/share/piper`.
   If you run Piper as a container, put them in a folder it reads with `--data-dir`. Piper needs no restart.
3. Go to **Settings → Devices & services → Wyoming Protocol**, open the ⋮ menu beside Piper and press **Reload**
   ([screenshot](docs/images/home-assistant-reload.jpg)). Your voice is not listed until you do.
4. Go to **Settings → Voice assistants**, open your assistant and, under **Text-to-speech**, choose Piper, `en_US`
   and your voice. Press **Try voice** to hear it, then **Update** to save.

Tested with a `medium` and a `low` voice in Home Assistant 2026.12.4 and Piper (wyoming-piper 2.5.7), both as containers
([what was run](docs/TESTED.md#home-assistant)). Home Assistant OS and a Raspberry Pi have not been tested.

**Voice missing from the `en_US` list?** Voices made before 2 January 2027 did not name their language, so Home
Assistant lists them under `en-us`. Choose that language, or add `"language": {"code": "en_US"}` to the `.onnx.json`
and reload.

## Your data and the network

- The browser sends audio to the machine running the app. That machine stores projects under
  `C2P_DATA` (default `~/.local/share/voice-to-piper`). **Use my own recordings** processes the audio there.
- **Clone from a short sample** also sends reference audio, text and generation requests to the configured
  cloning service. With `C2P_ASR=engine`, that service also receives clips for transcription.
- **Delete my recordings** removes training audio, transcripts and checkpoints from the project. The finished
  model, sample outputs and last **Try your voice** audio remain. **Delete this voice** removes the whole
  project. Both actions request removal of its clone profile. If that fails, check the profile in the cloning app.
  Copies you downloaded or backed up remain separate.
- **Anyone who can reach the app can read, download and delete voices.** It listens on `127.0.0.1` by default.
  For remote use, keep that default and use an SSH tunnel or an authenticated HTTPS proxy. Avoid public exposure.
  Never commit `voice-to-piper.env`. It can contain an API key.
- Microphone recording requires localhost or HTTPS. For an SSH tunnel, run
  `ssh -N -L 3920:127.0.0.1:3920 user@server` on your client and open [localhost](http://localhost:3920).
  If you serve TLS directly, `./run.sh --ssl-keyfile key.pem --ssl-certfile cert.pem` enables encryption.
  You still need to restrict access.

## Consent and responsible use

The speaker must agree to the use of their voice. The app requires an acknowledgement before creating a
project and records it in the model card. The checkbox cannot verify the speaker’s identity or establish
permission on its own. Do not use a generated voice to impersonate someone.

## Models and licences

voice-to-piper is GPL-3.0-or-later. The models it uses carry their own licences:

| Part | Used for | Licence |
|---|---|---|
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | training and synthesis software | GPL-3.0-or-later |
| LJSpeech medium Piper checkpoint | the base voice that is fine-tuned | public domain |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with OpenAI Whisper base.en | checking and cutting clips | MIT (code and weights) |
| SpeechBrain `spkrec-ecapa-voxceleb` | speaker check | Apache-2.0 |
| Qwen3-TTS 1.7B (Voicebox's default) | cloning, optional | Apache-2.0 |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice#license) | cloning, optional | **CC BY-NC weights**. Check the [tokenizer](https://huggingface.co/eustlb/higgs-audio-v2-tokenizer) and [service terms](https://github.com/jamiepine/voicebox) before use. Keep this workflow noncommercial. |

Each voice includes a model card documenting its source. Check the terms for your recordings, base model,
cloning service and tokenizer before sharing a voice. The cloning model shown is based on your configuration.
Its similarity percentage compares speaker embedding scores against real recordings of four speakers.
A score of 94% means 94% of that baseline score. It cannot predict how convincing your own voice will sound.
The app decodes audio with FFmpeg when installed and otherwise uses PyAV.

The [sentence list](c2p/data/corpus.tsv) contains 720 Harvard sentences, 80 home automation phrases and 500
sentences from Project Gutenberg books. You can edit the sample CSV before recording your own clips.

A base checkpoint of your own (`C2P_BASE_CKPT`) must be a single-speaker Piper *medium* training checkpoint; training
checks its layers first and stops if they do not fit. Use only a file you trust (loading a `.ckpt` can run code). The
model card records it by checksum and leaves its licence to you.

## Troubleshooting

**`./install.sh` stopped with "STOPPED: missing: …".** Run the one `apt` line it prints, then run `./install.sh`
again. Nothing was downloaded yet.

**Training stops at once with "no attribute 'add_instantiator'".** The app was installed between 31 December 2026 and
2 January 2027, when a new release of a package it uses broke training. Run `git pull`, then `./install.sh` again.

**"The cloning app is not answering".** Nothing usable answers at the cloning app's address in `voice-to-piper.env`
within 5 seconds, or it is still loading. The start page then picks **Use my own recordings**, which needs no cloning
app, and says so under **Clone from a short sample**; **Make preview** says the same, with the error at the end. Start
Voicebox or VoiceStudio and reload the page to clone.

**The Record button does nothing on a phone.** Browsers allow the microphone only on `localhost` or HTTPS. Serve the
page over HTTPS (see [Your data and the network](#your-data-and-the-network)) or upload a recording.

**My zip is refused.** It needs `metadata.csv` and the clips in `wav/` (or `wavs/`, or beside the csv), at least
50 clips and 2048 MB at most. Each line is `clip_id|text` or `clip_id.wav|text`, and every line needs its `.wav`;
the page says how many are missing, with examples. `./make-metadata.sh FOLDER --zip voice.zip` builds one that fits.

**Training on the CPU is very slow.** It is: a CPU voice takes hours to a day. For cloning, Quick is the smallest
tier; a GPU is much faster. You can Pause and Resume, and close the page while it runs.

**Training in Docker is slower than expected.** Docker gives a container 64 MB of shared memory, so training uses
fewer data-loader workers. Start the container with `--shm-size 2g`.

**Pause is taking a long time.** On a slow computer it waits up to 15 minutes for the engine to save, then stops it.

## Documentation

| Page | What is in it |
|---|---|
| [docs/TESTED.md](docs/TESTED.md) | Recorded test runs, machines, timings and remaining gaps |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | All settings in `voice-to-piper.env` |
| [docs/MAKE_METADATA.md](docs/MAKE_METADATA.md) | `make-metadata.sh`: write `metadata.csv` for a folder of clips |
| [piper-voice-builder/README.md](piper-voice-builder/README.md) | The training engine on its own (`pvb.py check, fetch-base, build, export, test`) |
| [DESIGN.md](DESIGN.md) | Why the app is built the way it is |

## Development

```text
c2p/                  the web app (FastAPI)
ui/                   the page (plain JavaScript)
piper-voice-builder/  the training engine, also usable from the command line
tests/                app tests (pytest)
install.sh, run.sh    install and start
```

Run the tests after `./install.sh`:

```bash
piper-voice-builder/.venv/bin/pip install pytest httpx
piper-voice-builder/.venv/bin/python -m pytest tests
(cd piper-voice-builder && .venv/bin/python -m pytest tests)
```

The optional [pause and resume test](piper-voice-builder/tests/test_pause_resume.py) trains a real model.
Set `PVB_E2E=1` and point `PVB_DATA` at a test dataset using its absolute path to include it.

Bug reports and pull requests are welcome. Please include your Linux version, Python version, GPU (or CPU), and the
last lines of the installer or page error. Never attach recordings of anyone who has not agreed.

## Licence

GPL-3.0-or-later; see [LICENSE](LICENSE). Model licences are listed [above](#models-and-licences).

## Acknowledgements

voice-to-piper stands on [Piper](https://github.com/OHF-Voice/piper1-gpl) by the Open Home Foundation and Rhasspy
contributors, the [LJ Speech dataset](https://keithito.com/LJ-Speech-Dataset/),
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) and OpenAI Whisper,
[SpeechBrain](https://speechbrain.github.io/), [Voicebox](https://github.com/jamiepine/voicebox) and
[VoiceStudio](https://github.com/debpalash/VoiceStudio).
