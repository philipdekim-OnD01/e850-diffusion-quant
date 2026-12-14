#!/usr/bin/env bash
# [E850] Run with sudo. Runs a user-level script as $SUDO_USER with e850-sleep.service stopped, and optionally a CPU
# frequency cap (CAP_KHZ, scaling_max_freq) and a held memory clock (MIF_KHZ, devfreq min_freq); all three are
# restored on exit. Thermal protection is not touched; nothing outlives a reboot. Benchmark tags get _c<MHz>_m<MHz>.
# Start it detached from the ssh session, from the repo:
#   sudo systemd-run --collect --unit=e850-session --setenv=SUDO_USER=$USER --setenv=CAP_KHZ=1456000 \
#        --setenv=MIF_KHZ=1539000 bash $PWD/e850/root_session.sh e850/rest_session.sh
# Output: results/e850/logs/root-session.log. Stop early: sudo systemctl stop e850-session (restores everything).
# shortcut: setcap/restore repeat e850/cap_sweep.sh's; merge them if a third root script appears.
set -uo pipefail
cd "$(dirname "$0")/.."
[ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] && [ -n "${1:-}" ] || { echo "run as root with SUDO_USER set: see the header"; exit 1; }
P=/sys/devices/system/cpu/cpufreq
M=$(ls -d /sys/class/devfreq/*mif* | head -1)
LOG=results/e850/logs/root-session.log
mkdir -p "${LOG%/*}"
exec >>"$LOG" 2>&1 </dev/null
echo "$(date) == root session: $* (cap ${CAP_KHZ:-none}, memory clock ${MIF_KHZ:-auto})"
setcap() { local p; for p in $P/policy*; do echo "$1" > "$p/scaling_max_freq"; done; }
sleep_was=$(systemctl is-active e850-sleep 2>/dev/null)
mif_was=$(cat "$M/min_freq")
restore() {
  setcap "$(cat $P/policy0/cpuinfo_max_freq)"
  echo "$mif_was" > "$M/min_freq"
  [ "$sleep_was" = active ] && systemctl start e850-sleep
  echo "$(date) [session] restored: max $(cat $P/policy*/scaling_max_freq | tr '\n' ' ')mif min $(cat "$M/min_freq") e850-sleep $(systemctl is-active e850-sleep)"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
[ "$sleep_was" = active ] && systemctl stop e850-sleep
[ -n "${CAP_KHZ:-}" ] && setcap "$CAP_KHZ"
if [ -n "${MIF_KHZ:-}" ]; then
  echo "$MIF_KHZ" > "$M/min_freq"; sleep 1
  echo "$(date) [mif] min_freq $(cat "$M/min_freq"), cur_freq $(cat "$M/cur_freq")"
  [ "$(cat "$M/cur_freq")" -ge "$MIF_KHZ" ] || { echo "memory clock did not follow min_freq, not measuring"; exit 1; }
fi
sudo -H -u "$SUDO_USER" env CAP_KHZ="${CAP_KHZ:-}" TAG_SFX="${CAP_KHZ:+_c$((CAP_KHZ / 1000))}${MIF_KHZ:+_m$((MIF_KHZ / 1000))}" \
  bash "$@"
echo "$(date) == root session done (exit $?)"
