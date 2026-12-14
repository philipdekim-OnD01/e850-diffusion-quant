#!/usr/bin/env bash
# [E850] Benchmarks with the original 06_benchmark.py, plus e850/monitor.py beside each run.
#   bash e850/run_benchmark.sh              # baseline: the original Pi command (4 threads, warmup 1, 3 runs, image)
#   bash e850/run_benchmark.sh threads      # 1, 2, 4, 6, 8 threads: warmup 1 + 10 runs each
#   bash e850/run_benchmark.sh best 6       # 30 runs at 6 threads
#   BEST_T=6 bash e850/run_benchmark.sh exp # E00-E09 (docs/E850_OPTIMIZATION.md); models from e850/files-exp.txt
#   ONLY='e850_E00_*' BEST_T=8 bash e850/run_benchmark.sh exp   # only the configs whose tag matches
#   BEST_T=6 bash e850/run_benchmark.sh int4 # text encoder with real 4-bit weights (e850/make_int4.py)
#   DEC_T=4 bash e850/run_benchmark.sh dec    # FP32 / FP16 / INT8 decoder as the RP5 run (upstream bundle/pi_dec.sh)
#   bash e850/run_benchmark.sh ncnn         # NCNN FP16 (e850/ncnn/), NCNN_THREADS="8 4" NCNN_RUNS=10
#   bash e850/run_benchmark.sh ncnn1 <tag> <threads> <runs>  # one NCNN config, NCNN_COOLDOWN s between runs
#   bash e850/run_benchmark.sh quality <name> <threads> <spec>  # 07_evaluate.py images for one variant
# Results: results/e850/bench/<tag>.json, summary.csv, <tag>.monitor.csv, <tag>.background.txt; then
# e850/analyze_results.py. Env: COOL_C (start each config at or below this CPU temperature, default 62),
# COOL_MAX_S (max wait, default 600), CPUS (CPU list for taskset, default 0-7: the board's systemd keeps CPU7 free),
# CAP_KHZ (a CPU frequency cap set on purpose by e850/cap_sweep.sh: accepted instead of the hardware max).
# Every run stops at the first PMIC over-current trip, over-current warning or temperature IRQ, and the script
# exits 3: 8-core FP16 load hung board 10 twice (2026-12-12/13, docs/E850_SYSTEM_INFO.md 3.2).
set -uo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Linux ]; then
  E850_FILES=${E850_FILES:-e850/files-exp.txt} bash e850/deploy.sh --run e850/run_benchmark.sh "$@"
  exec bash e850/deploy.sh --fetch
fi
PY=${E850_VENV:-$HOME/venvs/e850-sdxs}/bin/python
OUT=${OUT:-results/e850/bench}
COOL_C=${COOL_C:-62}
COOL_MAX_S=${COOL_MAX_S:-600}
CPUS=${CPUS:-0-7}
U8=unet/model.int8-mixed-xup2sc.onnx
TE8=text_encoder/model.dyn-int8.onnx
BASE="--low-mem --no-arena --unet $U8 --text-encoder $TE8"
mkdir -p "$OUT"

temp() { "$PY" -c 'from rp5diff.sysmon import cpu_temp_c; print(cpu_temp_c())'; }
wait_cool() {
  local t0=$SECONDS t
  while :; do
    t=$(temp)
    awk -v t="$t" -v c="$COOL_C" 'BEGIN{exit !(t<=c)}' && { echo "[cool] ${t}C"; return; }
    [ $((SECONDS - t0)) -ge "$COOL_MAX_S" ] && { echo "[cool] ${t}C after ${COOL_MAX_S}s, start anyway"; return; }
    sleep 10
  done
}
capped() {  # a CPU max below the hardware max (or below CAP_KHZ): e850-sleep or a thermal limit
  local p; for p in /sys/devices/system/cpu/cpufreq/policy*; do
    [ "$(cat "$p/scaling_max_freq")" = "${CAP_KHZ:-$(cat "$p/cpuinfo_max_freq")}" ] || return 0; done; return 1
}
pmic() {  # pmic OCP|OI|TEMP: PMIC buck over-current trip, over-current warning, or PMIC temperature IRQs, all CPUs
  local n=BUCK_$1_IRQ; [ "$1" = TEMP ] && n=TEMP_IRQ
  awk -v n="$n" '$NF==n{for(i=2;i<=NF && $i~/^[0-9]+$/;i++) s+=$i} END{print s+0}' /proc/interrupts
}
pmic3() { echo "$(pmic OCP) $(pmic OI) $(pmic TEMP)"; }
VREG=$(dirname "$(grep -lx vdd_cpu /sys/class/regulator/*/name 2>/dev/null | head -1)")
MIF=$(ls -d /sys/class/devfreq/*mif* 2>/dev/null | head -1)
ocp_guard() {  # ocp_guard <pid> <heartbeat file>: stop <pid> at the first PMIC event; every 2 s a synced heartbeat
  local pid=$1 hb=$2 n0 n i=0; n0=$(pmic3)
  echo "# wall temp0 temp1 khz0 khz4 vdd_cpu_uV mif_khz OCP OI TEMP" > "$hb"
  while kill -0 "$pid" 2>/dev/null; do
    n=$(pmic3)
    [ "$n" = "$n0" ] || { kill "$pid"; echo "$n0 -> $n" > "$OUT/.ocp_abort"; }
    if [ $((i++ % 10)) = 0 ]; then  # sync: a hang loses the unwritten journal (board 10, 2026-12-13)
      echo "$(date +%s) $(cat /sys/class/thermal/thermal_zone[01]/temp /sys/devices/system/cpu/cpufreq/policy[04]/scaling_cur_freq \
        "$VREG/microvolts" "$MIF/cur_freq" 2>/dev/null | tr '\n' ' ')$n" >> "$hb"; sync
    fi
    sleep 0.2
  done
}
prepare() {  # prepare <tag>: cool down, refuse a capped CPU, record the background processes
  wait_cool
  if capped; then
    echo "[ABORT] CPU max frequency is capped: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_max_freq | tr '\n' ' ')"
    echo "        (e850-sleep.service, or a thermal limit). Results would not be valid; not measuring."
    exit 1
  fi
  ps -eo pid,pcpu,rss,psr,args --sort=-pcpu | head -10 | cut -c1-150 > "$OUT/$1.background.txt"
}
guarded() {  # guarded <tag> <cmd...>: run with e850/monitor.py and the PMIC guard beside it (CMD_LOG: its output)
  local tag=$1; shift
  if [ -n "${CMD_LOG:-}" ]; then "$@" > "$CMD_LOG" 2>&1 & else "$@" & fi  # not > /dev/stdout: it truncates a log file
  local pid=$! oi0 ocp0; oi0=$(pmic OI); ocp0=$(pmic OCP); rm -f "$OUT/.ocp_abort"
  "$PY" e850/monitor.py --pid "$pid" --out "$OUT/$tag.monitor.csv" &
  ocp_guard "$pid" "$OUT/$tag.heartbeat.txt" &
  wait "$pid" || echo "[FAILED] $tag exit $?"
  wait
  echo "[pmic] $tag cap ${CAP_KHZ:-none} OI +$(($(pmic OI) - oi0)) OCP +$(($(pmic OCP) - ocp0))" | tee -a "$OUT/pmic.txt"
  if [ -e "$OUT/.ocp_abort" ]; then
    echo "[ABORT] PMIC event during $tag (OCP OI TEMP: $(cat "$OUT/.ocp_abort")): stopped it, measuring nothing more."; exit 3
  fi
}
bench() {  # bench <tag> <06_benchmark args...>; TAG_SFX (from e850/root_session.sh) names the cap and memory clock
  local tag=$1${TAG_SFX:-}; shift
  [[ $tag == ${ONLY:-*} ]] || return 0  # ONLY=<glob>: run just the matching configs of a mode
  prepare "$tag"
  echo "##### $tag (taskset $CPUS): $*"
  guarded "$tag" ${WRAP:-} taskset -c "$CPUS" "$PY" ${RUNNER:-} 06_benchmark.py --model-dir models/sdxs --out "$OUT" \
    --tag "$tag" --seed 0 "$@"
}

case "${1:-baseline}" in
  baseline)
    bench e850_int8_baseline --threads 4 $BASE --warmup 1 --runs 3 --save-image ;;
  threads)
    for t in 1 2 4 6 8; do
      bench "e850_t$t" --threads "$t" $BASE --warmup 1 --runs 10 $([ "$t" = 4 ] && echo --save-image)
    done ;;
  best)
    t=${2:?usage: run_benchmark.sh best <threads>}
    bench "e850_best_t$t" --threads "$t" $BASE --warmup 1 --runs 30 --save-image ;;
  exp)  # docs/E850_OPTIMIZATION.md; BEST_T = thread count from the thread experiment
    T=${BEST_T:-4}; R="--warmup 1 --runs ${EXP_RUNS:-3} --cooldown ${EXP_COOLDOWN:-0}"; M="--threads $T --low-mem --no-arena"
    bench e850_E01_mixed_xup2sc  $M --unet $U8 --text-encoder $TE8 $R --profile --save-image
    bench e850_E02_full          $M --unet unet/model.int8-full.onnx --text-encoder $TE8 $R --profile --save-image
    bench e850_E03_mixed_noexcl  $M --unet unet/model.int8-mixed.onnx --text-encoder $TE8 $R --save-image
    bench e850_E03_full_xup2sc   $M --unet unet/model.int8-full-xup2sc.onnx --text-encoder $TE8 $R --save-image
    bench e850_E04_mixed_split   $M --unet unet/model.int8-mixed-split.onnx --text-encoder $TE8 $R --save-image
    bench e850_E04_full_split    $M --unet unet/model.int8-full-split.onnx --text-encoder $TE8 $R --save-image
    bench e850_E05_te_fp32       $M --unet $U8 --text-encoder text_encoder/model.onnx $R --save-image
    bench e850_E05_te_fp16       $M --unet $U8 --text-encoder text_encoder/model.fp16.onnx $R --profile --save-image
    bench e850_E06_vae_fp16      $M --unet $U8 --text-encoder $TE8 --vae-decoder vae_decoder/model.fp16.onnx $R --profile --save-image
    bench e850_E07_vae_int8      $M --unet $U8 --text-encoder $TE8 --vae-decoder vae_decoder/model.int8-full.onnx $R --profile --save-image
    bench e850_E08_arena_on      --threads $T --low-mem --unet $U8 --text-encoder $TE8 $R
    bench e850_E09_lowmem_off    --threads $T --no-arena --unet $U8 --text-encoder $TE8 $R
    bench e850_E09_ort_default   --threads $T --unet $U8 --text-encoder $TE8 $R
    # FP32 everywhere (1.76 GB of weights) only inside a memory-capped cgroup, so an OOM kills this run only
    export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
    WRAP="systemd-run --user --scope -q -p MemoryMax=${FP32_MEM_MAX:-2400M} -p MemorySwapMax=${FP32_SWAP_MAX:-1G}" \
      bench e850_E00_fp32 $M $R --save-image ;;
  int4)  # real 4-bit weights (MatMulNBits) in the text encoder: e850/make_int4.py; compare with E05
    T=${BEST_T:-4}; R="--warmup 1 --runs ${EXP_RUNS:-3} --cooldown ${EXP_COOLDOWN:-0}"; M="--threads $T --low-mem --no-arena"
    bench e850_E05_te_int4       $M --unet $U8 --text-encoder text_encoder/model.int4.onnx $R --profile --save-image
    bench e850_E05_te_int4g      $M --unet $U8 --text-encoder text_encoder/model.int4g.onnx $R --profile --save-image ;;
  dec)  # the RP5 decoder comparison (upstream 6297da9, bundle/pi_dec.sh): FP32 / FP16 / INT8 TAESD decoder,
        # same INT8 UNet and dynamic-INT8 text encoder, DEC_T threads (4 as on the Pi; 8 threads is E01/E06/E07)
    T=${DEC_T:-4}; R="--warmup 1 --runs ${EXP_RUNS:-3} --cooldown ${EXP_COOLDOWN:-20}"
    M="--threads $T --low-mem --no-arena --unet $U8 --text-encoder $TE8"
    bench "e850_dec_fp32_t$T" $M $R --profile --save-image
    bench "e850_dec_fp16_t$T" $M --vae-decoder vae_decoder/model.fp16.onnx $R --profile --save-image
    bench "e850_dec_int8_t$T" $M --vae-decoder vae_decoder/model.int8-full.onnx $R --profile --save-image ;;
  quality)  # quality <name> <threads> <unet[@vae][#text]>: 07_evaluate.py images of one variant (resumes), guarded
    name=${2:?name} t=${3:?threads}; tag="eval_$name${TAG_SFX:-}"
    prepare "$tag"
    echo "##### $tag (taskset $CPUS): 07_evaluate --threads $t --variants $name=${4:?spec}"
    CMD_LOG=results/e850/logs/eval_$name.log guarded "$tag" taskset -c "$CPUS" "$PY" ${RUNNER:-} 07_evaluate.py \
      --model-dir models/sdxs --seeds 2 --threads "$t" --out results/e850/eval --variants "$name=$4"
    tail -3 "results/e850/logs/eval_$name.log" ;;
  ncnn1)  # one NCNN config: ncnn1 <tag> <threads> <runs>
    RUNNER=e850/ncnn/run.py bench "${2:?tag}" --threads "${3:?threads}" --low-mem --no-arena \
      --unet ncnn/unet.ncnn.param --vae-decoder ncnn/vae.ncnn.param --text-encoder ncnn/text.ncnn.param \
      --warmup 1 --runs "${4:?runs}" --cooldown "${NCNN_COOLDOWN:-0}" --save-image ;;
  ncnn)  # FP16 arithmetic with NCNN (e850/ncnn): models from e850/ncnn/export_ncnn.py, threads ${NCNN_THREADS}
    NC="--low-mem --no-arena --cooldown ${NCNN_COOLDOWN:-0} --unet ncnn/unet.ncnn.param --vae-decoder ncnn/vae.ncnn.param"
    for t in ${NCNN_THREADS:-8 4}; do
      RUNNER=e850/ncnn/run.py bench "e850_ncnn_t$t" --threads "$t" $NC --text-encoder ncnn/text.ncnn.param \
        --warmup 1 --runs "${NCNN_RUNS:-10}" --save-image
    done
    T=${BEST_T:-8}
    RUNNER=e850/ncnn/run.py bench e850_ncnn_te32_t$T --threads "$T" $NC --text-encoder text_encoder/model.onnx \
      --warmup 1 --runs 3 --save-image
    NCNN_WINOGRAD=0 RUNNER=e850/ncnn/run.py bench e850_ncnn_nowino_t$T --threads "$T" $NC \
      --text-encoder ncnn/text.ncnn.param --warmup 1 --runs 3 ;;
  *) echo "unknown mode: $1"; exit 2 ;;
esac
"$PY" e850/analyze_results.py --dir "$OUT"
