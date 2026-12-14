#!/usr/bin/env python3
"""[E850] Sample a process and the SoC until the process exits; one CSV row per interval.

    python e850/monitor.py --pid <PID> --out results/e850/metrics/<tag>.monitor.csv [--interval 0.25]

Columns: wall time, the process's CPU use in cores (utime+stime per wall second: 3.6 = 3.6 cores busy),
its RSS and thread count, per-CPU utilisation (%), cpufreq of each policy (MHz), every thermal zone (°C),
thermal-cpufreq cooling states, MemAvailable and swap used (MiB).
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

TCK = os.sysconf("SC_CLK_TCK")
THERMAL = Path("/sys/class/thermal")


def rd(p) -> str:
    with open(p) as f:
        return f.read().strip()


def cpu_times() -> dict[str, tuple[int, int]]:
    """cpuN -> (busy, total) jiffies."""
    out = {}
    for line in rd("/proc/stat").splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:9]))
            idle = v[3] + v[4]
            out[f[0]] = (sum(v) - idle, sum(v))
    return out


def proc_cpu(pid: int) -> tuple[float, float, int]:
    """(cpu seconds, RSS MiB, threads)."""
    st = rd(f"/proc/{pid}/stat").rsplit(")", 1)[1].split()
    cpu = (int(st[11]) + int(st[12])) / TCK  # utime, stime
    rss = int(st[21]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    return cpu, rss, int(st[17])


def meminfo() -> tuple[int, int]:
    m = {l.split(":")[0]: int(l.split()[1]) for l in rd("/proc/meminfo").splitlines()}
    return m["MemAvailable"] // 1024, (m["SwapTotal"] - m["SwapFree"]) // 1024


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.25)
    args = ap.parse_args()

    policies = sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*"), key=lambda p: int(p.name[6:]))
    zones = sorted(THERMAL.glob("thermal_zone*"), key=lambda p: int(p.name[12:]))
    zone_names = [rd(z / "type") for z in zones]
    cools = [d for d in sorted(THERMAL.glob("cooling_device*")) if rd(d / "type").startswith("thermal-cpufreq")]
    cpus = sorted(cpu_times(), key=lambda c: int(c[3:]))
    head = (["t_wall", "proc_cores", "proc_rss_mib", "proc_threads"] + [f"util_{c}" for c in cpus]
            + [f"freq_{p.name}_mhz" for p in policies] + [f"temp_{n}" for n in zone_names]
            + [d.name.replace("cooling_device", "cool_") for d in cools] + ["mem_avail_mib", "swap_used_mib"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        prev_t, prev_cpu, prev_sys = time.time(), proc_cpu(args.pid)[0], cpu_times()
        while True:
            time.sleep(args.interval)
            try:
                pc, rss, nth = proc_cpu(args.pid)
            except (FileNotFoundError, ProcessLookupError):
                break
            now, sys_t = time.time(), cpu_times()
            util = []
            for c in cpus:
                db, dt = sys_t[c][0] - prev_sys[c][0], sys_t[c][1] - prev_sys[c][1]
                util.append(round(100 * db / dt, 1) if dt else 0.0)
            avail, swap = meminfo()
            w.writerow([round(now, 3), round((pc - prev_cpu) / (now - prev_t), 2), round(rss, 1), nth] + util
                       + [int(rd(p / "scaling_cur_freq")) // 1000 for p in policies]
                       + [int(rd(z / "temp")) / 1000 for z in zones]
                       + [rd(d / "cur_state") for d in cools] + [avail, swap])
            f.flush()
            prev_t, prev_cpu, prev_sys = now, pc, sys_t


if __name__ == "__main__":
    main()
