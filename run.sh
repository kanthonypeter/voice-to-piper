#!/usr/bin/env bash
# Start voice-to-piper on this computer: http://127.0.0.1:3920 (C2P_HOST / C2P_PORT to change).
# The microphone works on localhost; from another device use HTTPS (see README.md).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${PVB_VENV:-$HERE/piper-voice-builder/.venv}"
[ -x "$VENV/bin/python" ] || { echo "Not installed yet: run ./install.sh first."; exit 1; }
if [ -f "$HERE/voice-to-piper.env" ]; then set -a; . "$HERE/voice-to-piper.env"; set +a; fi
exec "$VENV/bin/python" -m uvicorn c2p.app:app --app-dir "$HERE" \
  --host "${C2P_HOST:-127.0.0.1}" --port "${C2P_PORT:-3920}" "$@"  # e.g. --ssl-keyfile/--ssl-certfile
