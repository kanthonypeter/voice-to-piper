#!/usr/bin/env bash
# Make metadata.csv for a folder of recorded clips: ./make-metadata.sh FOLDER [--script SCRIPT.csv] [--zip VOICE.zip]
# Uses the app's install (run ./install.sh first). See c2p/make_metadata.py, or --help.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${PVB_VENV:-$HERE/piper-voice-builder/.venv}"
[ -x "$VENV/bin/python" ] || { echo "Not installed yet: run ./install.sh first."; exit 1; }
if [ -f "$HERE/voice-to-piper.env" ]; then set -a; . "$HERE/voice-to-piper.env"; set +a; fi
# No cd: FOLDER, --script and --zip are paths from where this is run.
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" exec "$VENV/bin/python" -m c2p.make_metadata "$@"
