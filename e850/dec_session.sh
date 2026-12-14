#!/usr/bin/env bash
# [E850] The RP5 decoder comparison (upstream 6297da9, bundle/pi_dec.sh) on board 10, under the cap and memory clock
# e850/root_session.sh sets (1456 MHz, MIF 1539 MHz). About 25 minutes:
#   1. NEON peak per thread with FP16 FMA (e850/microbench/peak) at 1 and 4 threads: the instruction-level reason
#      INT8 helps on the Pi's A76 (sdot) and FP16 on the E850's A55 (no sdot). Not 8 threads: an 8-core SIMD loop
#      is what tripped the PMIC (docs/E850_SYSTEM_INFO.md 3.2).
#   2. FP32 / FP16 / INT8 TAESD decoder, same INT8 UNet and dynamic-INT8 text encoder, 4 threads as on the Pi
#      (8 threads is E01/E06/E07).
#   3. 48 quality images with the INT8 decoder and the FP32 text encoder, as the Pi's CLIP 34.01.
#   sudo systemd-run --collect --unit=e850-session --setenv=SUDO_USER=$USER --setenv=CAP_KHZ=1456000 \
#     --setenv=MIF_KHZ=1539000 bash $PWD/e850/root_session.sh e850/dec_session.sh
set -uo pipefail
cd "$(dirname "$0")/.."
step() { echo; echo "$(date) == $1"; }
pmic() { awk '/BUCK_(OCP|OI)_IRQ|TEMP_IRQ/{for(i=2;i<=9;i++) s+=$i} END{print s+0}' /proc/interrupts; }

step "NEON peak per thread (FP32 FMA, INT8 smull+sadalp, FP16 FMA), 1 and 4 threads"
p0=$(pmic)
{ echo "# $(date -Is) $(uname -n) cap ${CAP_KHZ:-none} kHz, mif min $(cat /sys/class/devfreq/17000010.devfreq_mif/min_freq)"
  echo "## cpus 4"; OMP_NUM_THREADS=1 OMP_PROC_BIND=true taskset -c 4 e850/microbench/peak
  echo "## cpus 0-3"; OMP_NUM_THREADS=4 OMP_PROC_BIND=true taskset -c 0-3 e850/microbench/peak
} | tee -a results/e850/metrics/microbench.txt
[ "$(pmic)" = "$p0" ] || { echo "[ABORT] PMIC event during the peak test ($p0 -> $(pmic))"; exit 3; }
sleep 20

step "decoder FP32 / FP16 / INT8, 4 threads"
DEC_T=4 EXP_COOLDOWN=20 bash e850/run_benchmark.sh dec || exit

step "quality: 48 images, INT8 UNet + INT8 decoder + FP32 text encoder (8 threads)"
bash e850/run_benchmark.sh quality e850-int8dec-te32 8 \
  "unet/model.int8-mixed-xup2sc.onnx@vae_decoder/model.int8-full.onnx#text_encoder/model.onnx" || exit
step "decoder session done"
