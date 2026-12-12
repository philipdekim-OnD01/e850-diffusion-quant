#!/usr/bin/env bash
# [E850] Text -> one 512x512 image with the final E850 configuration
# (dynamic-INT8 text encoder, mixed INT8 + FP32 UNet, FP32 decoder, ONNX Runtime CPU, 1 Euler step, guidance 0).
#   bash e850/run_text2image.sh "prompt" [seed]        # THREADS=4 by default
# On the Mac it copies code + models to the board, runs there, and fetches results/e850 back.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Linux ]; then
  bash e850/deploy.sh --run e850/run_text2image.sh "$@"
  exec bash e850/deploy.sh --fetch
fi
PROMPT=${1:?usage: bash e850/run_text2image.sh "prompt" [seed]}
SEED=${2:-0}
PY=${E850_VENV:-$HOME/venvs/e850-sdxs}/bin/python
OUT=results/e850/images/t2i_$(date +%Y%m%d-%H%M%S)_seed$SEED.png
"$PY" 05_generate.py --model-dir models/sdxs --threads "${THREADS:-4}" --low-mem --no-arena \
  --unet unet/model.int8-mixed-xup2sc.onnx --text-encoder text_encoder/model.dyn-int8.onnx \
  --prompt "$PROMPT" --seed "$SEED" --out "$OUT"
echo "$PROMPT" > "${OUT%.png}.txt"
