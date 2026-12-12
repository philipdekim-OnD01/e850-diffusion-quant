#!/usr/bin/env python3
"""[E850] Record the board's hardware and software state as measured values (no assumptions).

    python e850/detect_hardware.py [--out results/e850/metrics/system_info.json]

CPU features come from three places that can disagree: /proc/cpuinfo (kernel HWCAP), and, if the binary was built
(e850/isa_probe), executing one instruction per extension. Background processes are recorded because they share
the CPUs with the benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rp5diff.sysmon import _read, throttled  # noqa: E402

CPU = Path("/sys/devices/system/cpu")


def sh(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpus() -> dict:
    info = Path("/proc/cpuinfo").read_text().split("\n\n")
    feats = sorted({l.split(":", 1)[1].strip() for b in info for l in b.splitlines() if l.startswith("Features")})
    parts = sorted({l.split(":", 1)[1].strip() for b in info for l in b.splitlines() if l.startswith("CPU part")})
    flags = feats[0].split() if feats else []
    return {
        "cpu_count": os.cpu_count(), "affinity": sorted(os.sched_getaffinity(0)),
        "cpu_part": parts, "features_kernel": flags,
        "has": {k: k in flags for k in ("asimd", "asimddp", "fphp", "asimdhp", "i8mm", "bf16", "sve")},
        "features_identical_on_all_cpus": len(feats) == 1,
        "online": _read(CPU / "online"),
    }


def cpufreq() -> list[dict]:
    out = []
    for p in sorted(CPU.glob("cpufreq/policy*")):
        r = {k: _read(p / k) for k in ("related_cpus", "scaling_governor", "scaling_cur_freq", "scaling_min_freq",
                                       "scaling_max_freq", "cpuinfo_min_freq", "cpuinfo_max_freq",
                                       "scaling_available_frequencies", "scaling_available_governors")}
        r["policy"] = p.name
        out.append(r)
    return out


def thermal() -> dict:
    zones = []
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        trips = []
        for t in sorted(z.glob("trip_point_*_temp"), key=lambda q: int(q.name.split("_")[2])):
            trips.append({"temp_c": int(_read(t) or 0) / 1000, "type": _read(str(t)[: -len("_temp")] + "_type")})
        zones.append({"zone": z.name, "type": _read(z / "type"), "temp_c": int(_read(z / "temp") or 0) / 1000,
                      "policy": _read(z / "policy"), "trips": trips})
    cool = [{"dev": d.name, "type": _read(d / "type"), "cur_state": _read(d / "cur_state"),
             "max_state": _read(d / "max_state"), "total_trans": _read(d / "stats" / "total_trans")}
            for d in sorted(Path("/sys/class/thermal").glob("cooling_device*"))]
    return {"zones": zones, "cooling": cool, "throttled": throttled()}


def memory() -> dict:
    mi = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
    swaps = Path("/proc/swaps").read_text().splitlines()[1:]
    return {"mem_total_mib": mi["MemTotal"] // 1024, "mem_available_mib": mi["MemAvailable"] // 1024,
            "swap_total_mib": mi["SwapTotal"] // 1024, "swap_free_mib": mi["SwapFree"] // 1024,
            "cma_total_mib": mi.get("CmaTotal", 0) // 1024, "swaps": [s.split()[:4] for s in swaps]}


def gpu() -> dict:
    g = {"dev_mali": sorted(str(p) for p in Path("/dev").glob("mali*")),
         "dri": sorted(str(p) for p in Path("/dev/dri").glob("*")) if Path("/dev/dri").exists() else []}
    for p in Path("/sys/devices/platform").glob("*.mali"):
        g.update(sysfs=str(p), gpuinfo=_read(p / "gpuinfo"), dvfs_table=_read(p / "dvfs_table"),
                 clock_khz=_read(p / "clock"))
    # npu_throughput* are vendor PM QoS request nodes, not an NPU
    g["npu_dev"] = sorted(str(p) for p in Path("/dev").iterdir()
                          if p.name.lower().startswith(("npu", "vertex")) and "throughput" not in p.name)
    g["pm_qos_nodes"] = sorted(p.name for p in Path("/dev").iterdir() if p.name.endswith("_throughput"))
    return g


def runtime() -> dict:
    r = {"python": platform.python_version()}
    try:
        import onnxruntime as ort
        r.update(onnxruntime=ort.__version__, providers=ort.get_available_providers())
    except ImportError:
        r["onnxruntime"] = None
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/e850/metrics/system_info.json")
    args = ap.parse_args()
    probe = Path(__file__).resolve().parent / "isa_probe" / "isa_probe"
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "uname": " ".join(platform.uname()), "os_release": _read("/etc/os-release"),
        "board": (_read("/proc/device-tree/model") or "").strip("\x00"),
        "kernel_cmdline": re.sub(r"serialno=\S+", "serialno=<redacted>", _read("/proc/cmdline") or ""),
        "cpu": cpus(), "cpufreq": cpufreq(), "thermal": thermal(), "memory": memory(),
        "disk_root_gib": round(shutil.disk_usage("/").free / 2**30, 1), "gpu": gpu(), "runtime": runtime(),
        "isa_probe": {cpu: sh(["taskset", "-c", str(cpu), str(probe)]) for cpu in (0, 4, 7)} if probe.exists() else None,
        "loadavg": _read("/proc/loadavg"),
        "top_processes": (sh(["ps", "-eo", "pid,pcpu,rss,psr,comm", "--sort=-pcpu"]) or "").splitlines()[:12],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    c, m = rec["cpu"], rec["memory"]
    print(f"{rec['board']} | {c['cpu_count']} CPUs (affinity {c['affinity']}) parts {c['cpu_part']}")
    print(f"kernel features: {' '.join(k for k, v in c['has'].items() if v)} | missing: "
          f"{' '.join(k for k, v in c['has'].items() if not v)}")
    if rec["isa_probe"]:
        print("isa probe cpu0:", (rec["isa_probe"][0] or "").replace("\n", " | "))
    print(f"RAM {m['mem_total_mib']} MiB (available {m['mem_available_mib']}), swap {m['swap_total_mib']} MiB"
          f" | temps {[z['temp_c'] for z in rec['thermal']['zones']]} | throttled {rec['thermal']['throttled']}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
