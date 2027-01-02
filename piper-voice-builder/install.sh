#!/usr/bin/env bash
# piper-voice-builder installer: one Python environment for training Piper voices on your GPU or your CPU.
#
#   ./install.sh                 detect the hardware, ask GPU or CPU, install, then run the check
#   ./install.sh --device cpu    no questions: CPU build of PyTorch
#   ./install.sh --device gpu    no questions: the GPU build that matches the card found
#
# It installs Python packages into ./.venv only. It never installs or changes GPU drivers, groups or system
# packages: when one of those is missing it says what to run and stops. Environment overrides:
#   PVB_VENV=DIR          where to create the environment (default ./.venv)
#   PVB_TORCH_INDEX=URL   another PyTorch wheel index (for example a different CUDA or ROCm build)
#   PYTHON=python3.12     which Python to build the environment from
#   PVB_NEXT_STEP=0       do not print the "Next: pvb.py build" line (for an app that installs this as one step)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${PVB_VENV:-$HERE/.venv}"
PY_SYS="${PYTHON:-python3}"
TORCH_VERSION="2.10.0"          # the version these scripts were tested with
LIGHTNING_VERSION="2.6.6"       # train_xpu.py patches Lightning internals: keep the tested version
PIPER_REPO="https://github.com/OHF-Voice/piper1-gpl.git"
PIPER_TAG="v1.9.2"
PIPER_COMMIT="d38c23a6bfcd8f35341a01f44136883a622402bd"
PIPER_SRC="$HERE/.piper-src"
CHOICE="ask"

while [ $# -gt 0 ]; do
  case "$1" in
    --device) CHOICE="$2"; shift 2 ;;
    --device=*) CHOICE="${1#*=}"; shift ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$CHOICE" in ask|gpu|cpu) ;; *) echo "--device must be gpu or cpu" >&2; exit 2 ;; esac

say()  { printf '\n== %s\n' "$*"; }
stop() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------ 1. basic tools
say "Checking basic tools"
command -v "$PY_SYS" >/dev/null || stop "$PY_SYS not found. Install Python 3.10-3.14 (and its venv module)."
"$PY_SYS" - <<'EOF' || stop "Python 3.10 to 3.14 is needed (set PYTHON=python3.12 to pick another one)."
import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 14) else 1)
EOF
# Everything missing is reported in one stop, with one install command.
MISSING=""; APT=""; DNF=""
need() { MISSING="$MISSING, $1"; case " $APT " in *" $2 "*) ;; *) APT="$APT $2" ;; esac; DNF="$DNF $3"; }
# Debian/Ubuntu package names carry the version: python3-venv only covers the distribution's default Python.
PYV="$("$PY_SYS" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
"$PY_SYS" -c "import venv, ensurepip" 2>/dev/null || need "Python's venv module" "python$PYV-venv" ""
"$PY_SYS" -c "import os, sysconfig, sys; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h')) else 1)" \
  || need "Python's C headers" "python$PYV-dev" python3-devel
command -v git >/dev/null || need "'git'" git git
command -v cc >/dev/null || need "'cc'" build-essential gcc
command -v make >/dev/null || need "'make'" build-essential make
command -v cmake >/dev/null || need "'cmake'" cmake cmake
[ -z "$MISSING" ] || stop "missing: ${MISSING#, }. Piper compiles two small C extensions (its espeak bridge is built with CMake).
  Debian/Ubuntu: sudo apt install$APT
  Fedora:        sudo dnf install $(echo $DNF)"
echo "Python $("$PY_SYS" -c 'import platform; print(platform.python_version())'), git, C compiler, CMake: ok"

# ------------------------------------------------------------------ 2. what hardware is here
say "Looking for a GPU"
OS="$(uname -s)"; ARCH="$(uname -m)"
GPU=""; GPU_NAME=""; DRIVER_OK=0; ACCESS_OK=1; FIX=""
if [ "$OS" = "Darwin" ]; then
  if [ "$ARCH" = "arm64" ]; then GPU="mps"; GPU_NAME="Apple silicon (Metal)"; DRIVER_OK=1; fi
elif command -v nvidia-smi >/dev/null 2>&1 || ls /proc/driver/nvidia/gpus/* >/dev/null 2>&1; then
  GPU="cuda"; GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
  if nvidia-smi >/dev/null 2>&1; then DRIVER_OK=1
  else FIX="The NVIDIA driver is not working (nvidia-smi fails). Install it from your distribution or https://www.nvidia.com/drivers"; fi
else
  for dev in /sys/class/drm/card[0-9]*/device; do
    [ -r "$dev/vendor" ] || continue
    vendor="$(cat "$dev/vendor")"; class="$(cat "$dev/class" 2>/dev/null || echo)"
    case "$class" in 0x03*) ;; *) continue ;; esac
    if [ "$vendor" = "0x1002" ] && [ -z "$GPU" ]; then GPU="rocm"; GPU_NAME="AMD GPU $(cat "$dev/device")"; fi
    if [ "$vendor" = "0x8086" ] && [ -z "$GPU" ]; then
      # Integrated Intel graphics are slower than the CPU for this; only offer a discrete Arc / Data Center GPU.
      if [ -e "$dev/tile0" ] || lspci -s "$(basename "$(readlink -f "$dev")")" 2>/dev/null | grep -qiE "Arc|Battlemage|Alchemist|Data Center|Flex|Max|\[0xe2|0x56"; then
        GPU="xpu"; GPU_NAME="Intel GPU $(cat "$dev/device")"
      fi
    fi
  done
  if [ "$GPU" = "rocm" ]; then
    if [ -e /dev/kfd ]; then DRIVER_OK=1; else FIX="The AMD compute driver (/dev/kfd) is missing. See https://rocm.docs.amd.com (install guide for your distribution)."; fi
    { [ -r /dev/kfd ] && [ -w /dev/kfd ]; } || ACCESS_OK=0
  fi
  if [ "$GPU" = "xpu" ]; then
    # PyTorch needs the Level Zero driver and Intel's graphics compiler (IGC, which intel-opencl-icd brings in).
    # Without IGC the first GPU call aborts inside the driver (seen 2026-12-19 in a fresh Ubuntu 26.04 container).
    LIBS="$(ldconfig -p 2>/dev/null || true)"
    if echo "$LIBS" | grep -q "libze_intel_gpu" && echo "$LIBS" | grep -q "libigc\.so"; then DRIVER_OK=1
    else FIX="Intel's GPU compute runtime is missing or incomplete (it needs the Level Zero driver and the graphics compiler). Ubuntu 26.04: sudo apt install libze-intel-gpu1 libze1 intel-opencl-icd. Others: https://dgpu-docs.intel.com/driver/installation.html"; fi
  fi
  if [ "$GPU" = "rocm" ] || [ "$GPU" = "xpu" ]; then
    for node in /dev/dri/renderD*; do { [ -r "$node" ] && [ -w "$node" ]; } || ACCESS_OK=0; done
  fi
fi

if [ -n "$GPU" ]; then
  echo "Found: ${GPU_NAME:-$GPU} (PyTorch backend: $GPU)"
  [ "$DRIVER_OK" = 1 ] && echo "Driver: ok" || echo "Driver: NOT READY. $FIX"
  if [ "$ACCESS_OK" = 0 ]; then
    echo "Access: your user cannot open the GPU device. Run:  sudo usermod -aG render,video $USER   then log out and back in."
  fi
else
  echo "No supported GPU found. Training will use the CPU (slow: expect days per voice on 8 cores)."
fi

# ------------------------------------------------------------------ 3. GPU or CPU: the user's choice
if [ "$CHOICE" = "ask" ]; then
  if [ -n "$GPU" ] && [ -t 0 ]; then
    read -r -p "Train on the GPU or the CPU? [gpu/cpu] (gpu): " CHOICE
    CHOICE="${CHOICE:-gpu}"
  elif [ -n "$GPU" ]; then CHOICE="gpu"
  else CHOICE="cpu"; fi
fi
case "$CHOICE" in gpu|cpu) ;; *) stop "answer gpu or cpu" ;; esac
if [ "$CHOICE" = "gpu" ]; then
  [ -n "$GPU" ] || stop "no supported GPU found. Run again with --device cpu."
  [ "$DRIVER_OK" = 1 ] || stop "$FIX  (Or run again with --device cpu.)"
  [ "$ACCESS_OK" = 1 ] || stop "no access to the GPU device yet (see the usermod line above). Or run again with --device cpu."
  BACKEND="$GPU"
else
  BACKEND="cpu"
fi

case "$BACKEND" in
  cuda) INDEX="https://download.pytorch.org/whl/cu128"; TORCH_PIN="torch==$TORCH_VERSION+cu128"; TESTED="yes (NVIDIA Tesla T4)" ;;
  rocm) INDEX="https://download.pytorch.org/whl/rocm7.1"; TORCH_PIN="torch==$TORCH_VERSION+rocm7.1"; TESTED="no (written, not tested)" ;;
  xpu)  INDEX="https://download.pytorch.org/whl/xpu"; TORCH_PIN="torch==$TORCH_VERSION+xpu"; TESTED="yes (Intel Arc Pro B70)" ;;
  mps)  INDEX="https://pypi.org/simple"; TORCH_PIN="torch==$TORCH_VERSION"; TESTED="no (written, not tested)" ;;
  cpu)  if [ "$OS" = "Darwin" ]; then INDEX="https://pypi.org/simple"; TORCH_PIN="torch==$TORCH_VERSION"
        else INDEX="https://download.pytorch.org/whl/cpu"; TORCH_PIN="torch==$TORCH_VERSION+cpu"; fi
        TESTED="yes (x86-64 Linux)" ;;
esac
if [ -n "${PVB_TORCH_INDEX:-}" ]; then INDEX="$PVB_TORCH_INDEX"; TORCH_PIN="torch==$TORCH_VERSION"; fi
echo "Training on: $BACKEND. Tested on this backend: $TESTED"

# ------------------------------------------------------------------ 4. Python environment
say "Creating the Python environment in $VENV"
[ -x "$VENV/bin/python" ] || "$PY_SYS" -m venv "$VENV"
PY="$VENV/bin/python"
"$PY" -m pip install -q --upgrade pip wheel setuptools
CONSTRAINTS="$VENV/pvb-constraints.txt"
# jsonargparse 5.0 (2026-12-31) removed add_instantiator, which Lightning 2.6.6 calls: every training stopped at once.
printf '%s\nlightning==%s\njsonargparse<5\n' "$TORCH_PIN" "$LIGHTNING_VERSION" > "$CONSTRAINTS"

say "Installing PyTorch ($TORCH_PIN from $INDEX)"
"$PY" -m pip install -q --index-url "$INDEX" --extra-index-url https://pypi.org/simple -c "$CONSTRAINTS" "$TORCH_PIN"

say "Getting Piper $PIPER_TAG source"
if [ ! -d "$PIPER_SRC/.git" ]; then
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$PIPER_TAG" "$PIPER_REPO" "$PIPER_SRC"
fi
got="$(git -C "$PIPER_SRC" rev-parse HEAD)"
[ "$got" = "$PIPER_COMMIT" ] || stop "Piper source is at $got, expected $PIPER_COMMIT ($PIPER_TAG). Delete $PIPER_SRC and run again."

say "Installing Piper's training packages (builds espeak-ng; takes a few minutes)"
# Piper's own packaging prints long setuptools warnings that are harmless here: shown only if the install fails.
PIP_LOG="$(cd "$PIPER_SRC" && "$PY" -m pip install -q -c "$CONSTRAINTS" --extra-index-url "$INDEX" -e ".[train]" 2>&1)" || { printf '%s\n' "$PIP_LOG" >&2; stop "installing Piper's training packages failed (output above)"; }

say "Building Piper's C extensions"
# Cython's output (three harmless "performance hint" notes) is shown only if the build fails.
CY_LOG="$(cd "$PIPER_SRC/src/piper_tts/train/vits/monotonic_align" && mkdir -p monotonic_align && rm -f core.c && "$VENV/bin/cythonize" -q -i core.pyx 2>&1 && mv core*.so monotonic_align/ 2>&1)" || { printf '%s\n' "$CY_LOG" >&2; stop "building Piper's alignment extension failed (output above)"; }
( cd "$PIPER_SRC" && "$PY" setup.py -q build_ext --inplace >/dev/null 2>&1 ) || stop "building Piper's espeak bridge failed: run 'cd $PIPER_SRC && $PY setup.py build_ext --inplace' to see why"
"$PY" -m pip freeze > "$VENV/pvb-freeze.txt"
printf '%s\n' "$BACKEND" > "$VENV/pvb-device.txt"
printf '%s\n' "$INDEX" > "$VENV/pvb-torch-index.txt"   # for apps that add packages built against this torch

# ------------------------------------------------------------------ 5. verify
say "Checking the installation"
"$PY" "$HERE/pvb.py" check --device "$CHOICE"
echo
# An app that runs this as one of its own steps (voice-to-piper) sets PVB_NEXT_STEP=0 and says what comes next itself.
if [ "${PVB_NEXT_STEP:-1}" = 0 ]; then echo "Training engine installed."
else echo "Installed. Next:  $VENV/bin/python $HERE/pvb.py build DATASET_DIR --name myvoice"; fi
