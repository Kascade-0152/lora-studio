#!/usr/bin/env bash
# LoRA Studio - install a training backend on macOS / Linux
#
#   ./setup/install_backend.sh mps     # Apple Silicon (M1-M6, Metal / MPS)  <- default on macOS
#   ./setup/install_backend.sh cpu     # CPU only
#   ./setup/install_backend.sh cu126   # Linux + NVIDIA CUDA 12.6 (optional: cu130 / cu118)
#   ./setup/install_backend.sh         # auto: macOS -> mps, nvidia-smi -> cu126, else cpu
#
# Options:
#   -Python <exe>   use this python instead of creating .venv
#   -NoVenv         install into python3 on PATH (no .venv)
#   -Force          reinstall torch even if a matching build is already present
set -euo pipefail

BACKEND="auto"
PY=""
NOVENV=0
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    auto|mps|cpu|cu130|cu126|cu118) BACKEND="$1"; shift ;;
    -Python) PY="$2"; shift 2 ;;
    -NoVenv|--no-venv) NOVENV=1; shift ;;
    -Force|--force) FORCE=1; shift ;;
    *) echo "Unknown argument: $1"; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -z "$PY" ]; then
  if [ "$NOVENV" -eq 0 ]; then
    if [ ! -x ".venv/bin/python" ]; then
      echo "Creating venv -> $ROOT/.venv"
      python3 -m venv .venv
    fi
    PY="$ROOT/.venv/bin/python"
  else
    PY="$(command -v python3)"
  fi
fi
echo "Python: $PY"
"$PY" -c "import sys; print('Python', sys.version.split()[0])"

if [ "$BACKEND" = "auto" ]; then
  if [ "$(uname -s)" = "Darwin" ]; then
    BACKEND="mps"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    BACKEND="cu126"
  else
    BACKEND="cpu"
  fi
  echo "Backend auto -> $BACKEND"
fi

case "$BACKEND" in
  mps)   INDEX="" ;;
  cpu)   INDEX="https://download.pytorch.org/whl/cpu" ;;
  cu130) INDEX="https://download.pytorch.org/whl/cu130" ;;
  cu126) INDEX="https://download.pytorch.org/whl/cu126" ;;
  cu118) INDEX="https://download.pytorch.org/whl/cu118" ;;
esac

NEED_INSTALL=$FORCE
if [ "$NEED_INSTALL" -eq 0 ]; then
  if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    NEED_INSTALL=1
  elif [ "$BACKEND" = "mps" ]; then
    "$PY" -c "import torch,sys; b=getattr(torch.backends,'mps',None); sys.exit(0 if (b and b.is_available()) else 1)" || NEED_INSTALL=1
  elif [ "$BACKEND" != "cpu" ]; then
    "$PY" -c "import torch,sys; sys.exit(0 if torch.version.cuda else 1)" || NEED_INSTALL=1
  fi
fi

if [ "$NEED_INSTALL" -eq 1 ]; then
  "$PY" -m pip install --upgrade pip
  if [ -n "$INDEX" ]; then
    echo "Installing torch from $INDEX"
    "$PY" -m pip install --no-cache-dir torch --index-url "$INDEX"
  else
    echo "Installing torch from PyPI (macOS arm64 wheel includes MPS)"
    "$PY" -m pip install --no-cache-dir torch
  fi
else
  echo "torch already installed and matching backend, skip (use -Force to reinstall)"
fi

"$PY" -m pip install -r setup/requirements.txt

echo
echo "Verify:"
"$PY" - <<'PYEOF'
import torch
print('torch', torch.__version__)
mps_b = getattr(torch.backends, 'mps', None)
print('mps available:', bool(mps_b and mps_b.is_available()))
print('cuda available:', torch.cuda.is_available())
PYEOF
echo
echo "Done. Start the app: ./start.sh   (or: \"$PY\" app.py)"
