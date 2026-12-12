#!/usr/bin/env bash
# [E850] Python venv + ONNX Runtime (CPU). Run in the repo root on the board; on the Mac it runs on the board via deploy.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Linux ]; then exec bash e850/deploy.sh --run e850/setup.sh "$@"; fi
VENV=${E850_VENV:-$HOME/venvs/e850-sdxs}
if [ ! -x "$VENV/bin/pip" ]; then
  # Debian 12 without the python3-venv package has no ensurepip: make the venv without pip, then bootstrap pip.
  if python3 -c 'import ensurepip' 2>/dev/null; then python3 -m venv "$VENV"; else
    python3 -m venv --without-pip "$VENV"
    t=$(mktemp); wget -qO "$t" https://bootstrap.pypa.io/get-pip.py; "$VENV/bin/python" "$t" -q; rm -f "$t"
  fi
fi
"$VENV/bin/pip" install -q -r e850/requirements-e850.txt
"$VENV/bin/python" e850/check_runtime.py
