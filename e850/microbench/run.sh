#!/usr/bin/env bash
# [E850] Memory bandwidth (STREAM copy/triad) and peak NEON throughput (FP32 FMA, INT8 without Dot Product) at
# 1/4/8 threads. Binaries are static aarch64 builds made on the Mac (see stream.c, peak.c). Output appended to
# results/e850/metrics/microbench.txt. Run on an idle board: other load lowers every number.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=results/e850/metrics/microbench.txt
{
  echo "# $(date -Is) $(uname -n) governor=$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor)"
  for n in 1 4 8; do
    cpus=$([ "$n" = 1 ] && echo 4 || echo 0-$((n - 1)))   # 1 thread on CPU4: CPU0 takes the device IRQs
    echo "## cpus $cpus"
    OMP_NUM_THREADS=$n OMP_PROC_BIND=true taskset -c "$cpus" e850/microbench/stream 128
    OMP_NUM_THREADS=$n OMP_PROC_BIND=true taskset -c "$cpus" e850/microbench/peak
  done
  echo "# temps $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"
} | tee -a "$out"
