#!/usr/bin/env bash
# [E850] Text -> one 512x512 image with the final E850 configuration
# (dynamic-INT8 text encoder, mixed INT8 + FP32 UNet, FP32 decoder, ONNX Runtime CPU, 1 Euler step, guidance 0).
#   bash e850/run_text2image.sh "prompt" [seed]        # THREADS=4, TE=<text encoder file> to override
#   ENGINE=ncnn bash e850/run_text2image.sh "prompt"    # NCNN FP16: faster and closer to FP32, 1.8 GB peak
# NCNN with THREADS=8 only under the CPU cap of e850/root_session.sh (8-core FP16 at full clock hung the board).
# On the Mac it copies code + models to the board, runs there, and fetches results/e850 back.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Linux ]; then
  [ "${ENGINE:-}" = ncnn ] && export E850_FILES=e850/files-ncnn.txt
  RUN_ENV="${ENGINE:+ENGINE=$ENGINE} ${THREADS:+THREADS=$THREADS} ${TE:+TE=$TE}" \
    bash e850/deploy.sh --run e850/run_text2image.sh "$@"
  exec bash e850/deploy.sh --fetch
fi
PROMPT=${1:?usage: bash e850/run_text2image.sh "prompt" [seed]}
SEED=${2:-0}
PY=${E850_VENV:-$HOME/venvs/e850-sdxs}/bin/python
OUT=results/e850/images/t2i_$(date +%Y%m%d-%H%M%S)_seed$SEED.png
if [ "${ENGINE:-ort}" = ncnn ]; then
  TE=ncnn/text.ncnn.param
  RUN=(e850/ncnn/run.py 05_generate.py --unet ncnn/unet.ncnn.param --vae-decoder ncnn/vae.ncnn.param)
else
  TE=${TE:-text_encoder/model.dyn-int8.onnx}
  RUN=(05_generate.py --unet unet/model.int8-mixed-xup2sc.onnx)
fi
# ssh logins and services on the board are held to CPUs 0-6 (systemd CPUAffinity); 8 threads need CPU7 back
taskset -c "${CPUS:-0-7}" "$PY" "${RUN[@]}" --text-encoder "$TE" --model-dir models/sdxs --threads "${THREADS:-4}" --low-mem --no-arena \
  --prompt "$PROMPT" --seed "$SEED" --out "$OUT" | tee "${OUT%.png}.log"
printf '%s\nseed %s, %s threads on CPUs %s, engine %s, text encoder %s\n' "$PROMPT" "$SEED" "${THREADS:-4}" "${CPUS:-0-7}" \
  "${ENGINE:-ort}" "$TE" \
  > "${OUT%.png}.txt"
