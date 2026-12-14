#!/usr/bin/env bash
# [E850] Run with sudo. NCNN FP16 on 8 threads under a CPU frequency cap, lowest cap first: each cap gets a probe
# (warmup 1 + PROBE_RUNS), and the sweep stops at the first PMIC event or failure; the highest clean cap is then
# measured (warmup 1 + NCNN_RUNS). Runs are separated by NCNN_COOLDOWN seconds (default 20) so the load comes in
# bursts, like one image at a time. 8-core FP16 hung board 10 uncapped (2026-12-12) and again after about 4 minutes
# of back-to-back runs at 1586 MHz (2026-12-13). Thermal protection is not touched: the cap only lowers
# scaling_max_freq. The cap and e850-sleep.service are restored on exit; nothing outlives a reboot.
# Start it detached from the ssh session (a plain sudo in the background dies with the terminal), from the repo:
#   sudo systemd-run --collect --unit=e850-capsweep --setenv=SUDO_USER=$USER bash $PWD/e850/cap_sweep.sh
#   (memory clock held: add --setenv=MIF_KHZ=1539000 before bash)
# Output: results/e850/logs/cap-sweep.log. Stop early: sudo systemctl stop e850-capsweep (restores the cap).
# CAPS="1300000 1456000" (kHz, lowest first), PROBE_RUNS=3, NCNN_RUNS=10, NCNN_COOLDOWN=20.
# MIF_KHZ=1539000 also holds the memory controller at that clock (devfreq min_freq): a CPU cap otherwise pulls the
# memory clock down with it (1014 MHz at a 1300 MHz cap, 1539 MHz uncapped). MIF is not on the CPU rail (BUCK1).
set -uo pipefail
cd "$(dirname "$0")/.."
[ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] || { echo "run as root with SUDO_USER set: see the header"; exit 1; }
P=/sys/devices/system/cpu/cpufreq
M=$(ls -d /sys/class/devfreq/*mif* | head -1)
LOG=results/e850/logs/cap-sweep.log
mkdir -p "${LOG%/*}"
exec >>"$LOG" 2>&1 </dev/null
echo "$(date) == cap sweep start"
setcap() { local p; for p in $P/policy*; do echo "$1" > "$p/scaling_max_freq"; done; }
sleep_was=$(systemctl is-active e850-sleep 2>/dev/null)
mif_was=$(cat "$M/min_freq")
restore() {
  setcap "$(cat $P/policy0/cpuinfo_max_freq)"
  echo "$mif_was" > "$M/min_freq"
  [ "$sleep_was" = active ] && systemctl start e850-sleep
  echo "$(date) [cap] restored: max $(cat $P/policy*/scaling_max_freq | tr '\n' ' ')mif min $(cat "$M/min_freq") e850-sleep $(systemctl is-active e850-sleep)"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
[ "$sleep_was" = active ] && systemctl stop e850-sleep
if [ -n "${MIF_KHZ:-}" ]; then
  echo "$MIF_KHZ" > "$M/min_freq"; sleep 1
  echo "$(date) [mif] min_freq $(cat "$M/min_freq"), cur_freq $(cat "$M/cur_freq")"
  [ "$(cat "$M/cur_freq")" -ge "$MIF_KHZ" ] || { echo "memory clock did not follow min_freq, not measuring"; exit 1; }
fi
TAG_M=${MIF_KHZ:+_m$((MIF_KHZ / 1000))}
run() { sudo -H -u "$SUDO_USER" env CAP_KHZ="$CAP" NCNN_COOLDOWN="${NCNN_COOLDOWN:-20}" bash e850/run_benchmark.sh ncnn1 "$@"; }
best=
for CAP in ${CAPS:-1300000 1456000}; do
  setcap "$CAP"
  echo "$(date) == cap $CAP kHz"
  run "e850_ncnn_t8_c$((CAP / 1000))${TAG_M}_probe" 8 "${PROBE_RUNS:-3}" || { echo "$(date) == cap $CAP: stopped (exit $?)"; break; }
  best=$CAP
done
[ -n "$best" ] || { echo "$(date) == no clean cap"; exit 3; }
CAP=$best; setcap "$CAP"
run "e850_ncnn_t8_c$((CAP / 1000))${TAG_M}" 8 "${NCNN_RUNS:-10}"
echo "$(date) == done: cap $CAP kHz, exit $?"
