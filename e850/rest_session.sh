#!/usr/bin/env bash
# [E850] The measurements left after the cap sweep, in one go, under the cap and memory clock e850/root_session.sh set.
# NCNN first (the main result); every step is guarded (PMIC event -> exit 3 ends the session). About 80 minutes.
set -uo pipefail
cd "$(dirname "$0")/.."
RB="bash e850/run_benchmark.sh"
step() { echo; echo "$(date) == $1"; }
step "NCNN quality, 48 images (8 threads, models released after each stage)"
E850_LOW_MEM=1 RUNNER=e850/ncnn/run.py $RB quality e850-ncnn 8 \
  "ncnn/unet.ncnn.param@ncnn/vae.ncnn.param#ncnn/text.ncnn.param" || exit
step "NCNN 4 threads x10, text encoder FP32 (ORT), Winograd off"
NCNN_THREADS=4 NCNN_COOLDOWN=20 BEST_T=8 $RB ncnn || exit
step "ORT INT8 quality, resume e850-int8-te32 (6 threads, as e850-int8)"
$RB quality e850-int8-te32 6 "unet/model.int8-mixed-xup2sc.onnx#text_encoder/model.onnx" || exit
step "ORT E00-E09 (8 threads)"
EXP_COOLDOWN=10 BEST_T=8 $RB exp || exit
step "ORT real INT4 text encoder (8 threads)"
EXP_COOLDOWN=10 BEST_T=8 $RB int4 || exit
step "rest session done"
