#!/usr/bin/env bash
# voice-to-piper installer: the training engine (GPU or CPU), the web app and the base voice it fine-tunes.
#
#   ./install.sh                                   ask GPU or CPU, and which cloning app you run
#   ./install.sh --device cpu --clone voicebox     no questions
#
# Installs Python packages into piper-voice-builder/.venv and downloads the 846 MB base voice, a speech recognition
# model (Whisper, C2P_WHISPER_MODEL, default base.en) and the speaker-check model, so the app then works offline.
# It never installs GPU drivers or system packages (it says what to run and stops), and it does not install a
# cloning app: Voicebox or VoiceStudio are separate, large installs (models of several GB).
# Then start the app with ./run.sh.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$HERE/piper-voice-builder"
VENV="${PVB_VENV:-$ENGINE/.venv}"
SETTINGS="$HERE/voice-to-piper.env"
DEVICE_ARGS=()
CLONE="ask"

while [ $# -gt 0 ]; do
  case "$1" in
    --device|--clone) [ $# -ge 2 ] || { echo "$1 needs a value (see --help)"; exit 2; } ;;
  esac
  case "$1" in
    --device) DEVICE_ARGS=(--device "$2"); shift 2 ;;
    --device=*) DEVICE_ARGS=(--device "${1#*=}"); shift ;;
    --clone) CLONE="$2"; shift 2 ;;
    --clone=*) CLONE="${1#*=}"; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) echo "unknown option $1 (see --help)"; exit 2 ;;
  esac
done
case "$CLONE" in ask|voicebox|voicestudio) ;; *) echo "--clone must be voicebox or voicestudio"; exit 2 ;; esac
# A re-run keeps your settings, and uses them (the Whisper model, the model folder, the cloning app).
if [ -f "$SETTINGS" ]; then set -a; . "$SETTINGS"; set +a; fi
WHISPER="${C2P_WHISPER_MODEL:-base.en}"
say() { printf '\n== %s\n' "$*"; }
stop() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }

# The app needs Python 3.11+ (pyproject.toml); the engine alone would accept 3.10. Check before installing anything.
PY_SYS="${PYTHON:-python3}"
command -v "$PY_SYS" >/dev/null || stop "$PY_SYS not found. Install Python 3.11 to 3.14 (set PYTHON=python3.12 to pick one)."
"$PY_SYS" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 14))' \
  || stop "voice-to-piper needs Python 3.11 to 3.14; $PY_SYS is $("$PY_SYS" -V 2>&1). Set PYTHON=python3.12 (or another) to pick one."

say "1/4 Training engine (piper-voice-builder)"
PVB_VENV="$VENV" PVB_NEXT_STEP=0 "$ENGINE/install.sh" "${DEVICE_ARGS[@]}"
PY="$VENV/bin/python"
INDEX="$(cat "$VENV/pvb-torch-index.txt" 2>/dev/null || true)"
[ -n "$INDEX" ] || stop "the engine install did not record its PyTorch index ($VENV/pvb-torch-index.txt)"

say "2/4 Web app packages"
# torchaudio must match the engine's torch build, so it comes from the same index; the rest from PyPI.
"$PY" -m pip install -q --index-url "$INDEX" --extra-index-url https://pypi.org/simple \
  -c "$VENV/pvb-constraints.txt" "torchaudio==$("$PY" -c 'import torch; print(torch.__version__.split("+")[0])')"
"$PY" -m pip install -q -c "$VENV/pvb-constraints.txt" \
  "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9" soundfile av "speechbrain>=1.0" "faster-whisper>=1.1"
"$PY" -c "import fastapi, uvicorn, soundfile, av, speechbrain, torchaudio, faster_whisper" \
  || stop "the web app packages did not import"

say "3/4 Base voice to fine-tune from, speech recognition (Whisper $WHISPER) and the speaker check"
"$PY" "$ENGINE/pvb.py" fetch-base
# Downloaded once now (into the Hugging Face cache, shared with other apps), so the app works offline. Public models:
# no token needed, so Hugging Face's "Please set a HF_TOKEN" notice is hidden (errors still show).
HF_HUB_VERBOSITY=error "$PY" -c "import sys; from faster_whisper import WhisperModel; WhisperModel(sys.argv[1], device='cpu', compute_type='int8')" \
  "$WHISPER" || stop "could not download the Whisper model $WHISPER"
# The speaker check (SpeechBrain spkrec-ecapa-voxceleb) compares every finished voice with its sample.
HF_HUB_VERBOSITY=error "$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); from c2p import speaker; speaker._model()" "$HERE" \
  || stop "could not download the speaker-check model"

say "4/4 Cloning app"
if [ -f "$SETTINGS" ]; then
  KEPT="${C2P_ENGINE:-voicebox}"
  echo "Keeping your settings in $SETTINGS (not changed): C2P_ENGINE=$KEPT."
  if [ "$CLONE" != ask ] && [ "$CLONE" != "$KEPT" ]; then
    echo "To use $CLONE instead, set C2P_ENGINE=$CLONE (and its URL, see README.md) in that file,"
    echo "or delete the file and run ./install.sh again."
  fi
  CLONE="$KEPT"
  case "$CLONE" in
    voicestudio) URL="${C2P_VOICESTUDIO_URL:-http://127.0.0.1:3900}" ;;
    *) URL="${C2P_VOICEBOX_URL:-http://127.0.0.1:17493}" ;;
  esac
elif [ "$CLONE" = "ask" ]; then
  if [ -t 0 ]; then
    echo "Cloning needs Voicebox or VoiceStudio running on this computer (installed separately)."
    echo "Your own recordings do not need one."
    read -r -p "Which one do you run? [voicebox/voicestudio] (voicebox): " CLONE
    CLONE="${CLONE:-voicebox}"
  else CLONE="voicebox"; fi
fi
if [ ! -f "$SETTINGS" ]; then
  # The model's name feeds the page's licence card. Voicebox clones with Qwen3-TTS 1.7B by default; VoiceStudio uses
  # whatever model was selected in it, which this installer cannot see, so the user names it (or the card says so).
  case "$CLONE" in
    voicebox) URL_VAR="C2P_VOICEBOX_URL"; URL="http://127.0.0.1:17493"; MODEL_LINE="C2P_CLONE_MODEL=qwen-tts-1.7B" ;;
    voicestudio) URL_VAR="C2P_VOICESTUDIO_URL"; URL="http://127.0.0.1:3900"
      MODEL_LINE="# C2P_CLONE_MODEL=omnivoice   <- the model selected in VoiceStudio, for the page's licence card" ;;
    *) stop "--clone must be voicebox or voicestudio" ;;
  esac
  # The user may later add a VoiceStudio key. Only the owner should read this file.
  (umask 077
  cat > "$SETTINGS" <<EOF
# voice-to-piper settings, read by ./run.sh as shell lines: quote a value that has spaces. See README.md.
C2P_DATA="$HOME/.local/share/voice-to-piper"
C2P_ENGINE=$CLONE
$URL_VAR=$URL
$MODEL_LINE
EOF
  )
  echo "Wrote $SETTINGS"
fi
answers() {  # is anything listening there? (its root page may redirect elsewhere or return an error)
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import socket, sys, urllib.parse
u = urllib.parse.urlsplit(sys.argv[1])
socket.create_connection((u.hostname, u.port or (443 if u.scheme == "https" else 80)), timeout=3).close()
PYEOF
}
if answers "$URL"; then
  echo "$CLONE answers at $URL."
else
  echo "Note: nothing answers at $URL yet. You can use your own recordings now. Start $CLONE for short-sample cloning."
fi

say "Done"
echo "Start the app:  ./run.sh    then open http://127.0.0.1:3920 on this computer."
echo "Training runs on: $(cat "$VENV/pvb-device.txt")."
