#!/usr/bin/env bash
# [E850] The last measurements, under the cap and memory clock e850/root_session.sh sets (1456 MHz, MIF 1539 MHz):
# the prompt images with NCNN FP16 8 threads and with the default command (ORT INT8 4 threads), then E00 (FP32
# everywhere). E00 runs in a user-level memory cgroup, which needs the user's systemd bus: keep an ssh login to the
# board open while this runs. About 5 minutes.
set -uo pipefail
cd "$(dirname "$0")/.."
PROMPT=${PROMPT:-A futuristic semiconductor fabrication factory in Seoul}
step() { echo; echo "$(date) == $1"; }
step "prompt image, NCNN FP16 8 threads, seeds 0 and 1"
for s in 0 1; do ENGINE=ncnn THREADS=8 bash e850/run_text2image.sh "$PROMPT" "$s" || exit; sleep 20; done
step "prompt image, default command (ORT INT8, 4 threads)"
bash e850/run_text2image.sh "$PROMPT" 0 || exit
step "E00 FP32 everywhere (8 threads, memory cgroup)"
if [ -S "/run/user/$(id -u)/bus" ]; then
  ONLY='e850_E00_*' EXP_COOLDOWN=10 BEST_T=8 bash e850/run_benchmark.sh exp || exit
else
  echo "skipped: no /run/user/$(id -u)/bus (no ssh login open)"
fi
step "final session done"
