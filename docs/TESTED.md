# What has been tested

## Release checks

On 25 December, on the code published as the first GitHub commit (3e7e476), the standard Linux suites passed
168 app tests and 39 engine tests (1 skipped) in an Ubuntu 24.04 container on an 8-core CPU. A browser check of
the start screen, an opened finished voice and **New voice** passed with no page errors.

The next two runs were reported when the code was prepared for publication. Their logs were not kept and they
have not been repeated since. The optional CPU training test passed separately. It paused and resumed a three-epoch build on 72 synthetic speech clips, exported an
ONNX voice and synthesized four sample lines. This took about 2 minutes 25 seconds on the test server.

A separate run exercised the HTTP API in an isolated project with Voicebox unavailable. The app imported a ZIP
of 72 eSpeak NG clips, trained for two epochs and spoke a custom line. The downloaded ZIP passed its integrity
check. It contained the ONNX model and JSON settings, model card, instructions and two 16 kHz WAV files.
A separate offline Whisper transcription of a short synthetic clip contained word errors. Review the transcript
before using it for training.

These short tests exercise the software. They do not measure the quality or duration of a full build.
See [the test commands](../README.md#development) to reproduce the suites.

## Fresh installs from 31 December 2026

A new install on 2 January 2027 passed the installer's check, then every training stopped at once: jsonargparse 5.0,
released on 31 December, no longer has a method that Lightning 2.6.6 calls. The installer now holds jsonargparse below 5,
and its check builds a trainer, so a break like this stops the install. With 5.0.0 the new check fails; with 4.55.0 it
passes. The test suites also run on GitHub every week, on a fresh install.

## Home Assistant

On 2 January 2027 a finished medium voice (the 120-clip build on the Arc Pro B70 below) was added to a new Home
Assistant 2026.12.4 with wyoming-piper 2.5.7, both in containers on a CPU-only server:

- **A bug was found and fixed.** The voice loaded in Piper, but its settings file did not name a language, so Home
  Assistant listed it under `en-us` and it was missing from `en_US`. Exported voices now carry their language, name
  and quality, as Piper's own voices do.
- With its settings file rewritten by the fixed code, the medium voice was listed after the Piper entry was reloaded in Home Assistant. Before
  the reload it was not listed. Piper was not restarted.
- Home Assistant spoke a sentence with it (22,050 Hz WAV), and Assist answered "what time is it" using that voice.
- Piper's own upload page accepted the two files and listed the voice.
- A 16 kHz `low` voice, the kind a CPU build makes, was exported from a real checkpoint (a short pipeline test) with the
  fix in place. It was listed under `en_US`, spoke a sentence and answered through Assist.

This was not Home Assistant OS, and nobody has judged the sound through a speaker. The
[settings screenshot](images/home-assistant-voice.jpg) is from this run.

## Earlier hardware tests

The following results come from earlier project runs. Machine logs and recordings are excluded from this
repository. The examples include earlier versions of the interface and timing labels.

## At a glance

| Where | Install | Own recordings | Cloning | Full build timed |
|---|---|---|---|---|
| CPU: Ubuntu 24.04 container, 8-core Intel Xeon Bronze 3408U, Python 3.12 | passed (5–6 min) | through the page | through the page (VoiceStudio + OmniVoice) | no (2-pass pipeline tests only) |
| Intel Arc Pro B70: Ubuntu 26.04 container, Python 3.14 | passed | through the page and the API | not tested | yes: Quick, 120 clips, 35 min |
| NVIDIA Tesla T4 16 GB: Google Colab, Ubuntu 24.04, Python 3.13 | passed (6 min 44 s) | through the API | not tested | yes: Quick, 120 clips, 67 min |
| AMD, Apple | not tested | not tested | not tested | no |

## Runs

**Sandboxes.** The installer and the app were run in two fresh containers, with only the packages the
installer asked for added:

| | CPU | GPU |
|---|---|---|
| Machine | Ubuntu 24.04 container on an 8-core Intel Xeon Bronze 3408U, Python 3.12 | Ubuntu 26.04 container with an Intel Arc Pro B70, Python 3.14 |
| Install | passed | passed |
| Own recordings | through the page: 60 clips, pipeline test (2 passes), paused and resumed, downloaded | through the app's API: 120 clips, **full Quick build** (497 epochs, 35 min), paused and resumed, downloaded |
| Cloning | through the page, VoiceStudio + OmniVoice: 33 s sample, preview approved, 64 sentences cloned in 1 h 42 min (all 64 passed the check), pipeline test trained, downloaded | not tested (here the cloning app and training share one GPU) |

**NVIDIA**, on a free Google Colab runtime (Tesla T4 16 GB, driver 580 already installed, Ubuntu
24.04, Python 3.13): install passed (6 min 44 s; it used the existing driver), then 120 own clips through the app's API,
**full Quick build** (497 epochs, 67 min), paused and resumed during the speed check, downloaded.

**Try your voice**, in the CPU sandbox: about a second to speak a sentence.

**One long recording, B70**: a fresh container and an empty home, installed from scratch
(15 min, passed), then everything through the page: one 4.6-minute mp3 uploaded, cut into 53 clips in about 15
seconds, 16 clips listed with words Whisper was unsure of, one corrected, full training (1034 epochs) in 33 minutes
against the page's "at most 36 min", Try your voice, downloaded. Later that day, with each clip heard again on its own, the same
mp3 took 34 seconds to cut and listed 18 clips: the 16 unsure ones plus the two whose text did not match the clip.

**Making metadata.csv** (`make-metadata.sh`), on copies of those 53 clips with the bundled
Whisper on the CPU: checked against the script that was read, 51 kept and the same two left out (28 s); from a flat
folder with a renamed clip and mp3s, a `.zip` the upload accepted (53 clips); a script whose names match no clip, the
script saved as the output `metadata.csv`, and `--zip` pointing at a clip all stopped before Whisper ran; a 2-minute
`.m4a` was kept whole.

**Fixes from the review of the README and the setup**: unit tests for each, plus a browser check that
**Start training** saves an unsaved correction first, and a check that the speaker-check model the installer fetches
loads with the network off.

**Clean install from scratch, CPU**: in a new Ubuntu 24.04 container the installer
stopped in under a second and named the five missing packages with one `apt` line; after that line it passed in
5 min 15 s. With the network off, the page loaded, the bundled Whisper transcribed a sentence in 1.7 s, and 120 own
clips went through Start, Pause, Resume, a 2-pass pipeline test and download in 181 s.

**Installer output and base-voice check**: a second clean install passed in 5 min 47 s
with the misleading lines gone; `pvb.py build --base` now refuses a checkpoint whose layers do not fit. App suite 141
passed; engine suite 39 passed, 1 skipped.

**Launch check through the page**, in that clean CPU container, by clicks and uploads
only: the start page, consent box, the 110-clip own-recordings zip, Start, Pause, Resume, a pipeline test, Try your
voice (about 1 s), download, **Delete my recordings**, **Delete this voice** and a 375 px phone-width layout all
worked. With no cloning app installed, **Make preview** failed with
"Connection refused"; the page offered Clone first and said "Clone engine offline" only in its footer.

**Launch fixes**, in the same CPU container: with no cloning app running, the start page picked **Use
my own recordings** and showed the warning under Clone (screenshot), and **Make preview** now says "The cloning
app is not answering, or not ready" before the error details (unit test). A voice named "Fix check", 60 clips, pipeline test:
downloaded as `en_US-fix_check-low.zip`. App suite 152 passed; engine suite 39 passed, 1 skipped.

## Not tested

- AMD and Apple GPUs (the code paths are written).
- Cloning on NVIDIA or on the B70.
- Voicebox with this app (VoiceStudio was used).
- A full Quick or Standard voice on a CPU, timed from start to finish.
- The time-based save during a long run.
- The app picking up a running training after a restart (unit tests only).
- Home Assistant OS with its Piper app, and a Raspberry Pi.
