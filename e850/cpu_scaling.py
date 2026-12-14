#!/usr/bin/env python3
"""Thread scaling from e850/analyze_results.py output: speedup, parallel efficiency, Karp-Flatt serial fraction.

    python e850/cpu_scaling.py [--summary results/e850/metrics/bench_summary.json] [--prefix e850_t]

For n threads: S(n) = T(1) / T(n), efficiency S(n) / n, Karp-Flatt e(n) = (1/S - 1/n) / (1 - 1/n) (the serial
fraction that would explain S(n) under Amdahl's law; growing e(n) means overhead or a shared limit such as
memory bandwidth or a thermal frequency cap, not serial code). Threads are what ORT was asked for; "cores" is the
CPU time the process really got during the UNet stage (from the monitor), with the cluster frequencies at the time.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def karp_flatt(s: float, n: int) -> float | None:
    return None if n == 1 else (1 / s - 1 / n) / (1 - 1 / n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="results/e850/metrics/bench_summary.json")
    ap.add_argument("--prefix", default="e850_t")
    ap.add_argument("--out", default="results/e850/metrics/cpu_scaling.csv")
    args = ap.parse_args()
    rows = [r for r in json.load(open(args.summary)) if r["tag"].startswith(args.prefix) and r["tag"][len(args.prefix):].isdigit()]
    rows.sort(key=lambda r: r["threads"])
    if not rows or rows[0]["threads"] != 1:
        raise SystemExit("need a 1-thread result")
    base = rows[0]
    out = []
    for r in rows:
        n = int(r["threads"])
        rec = {"threads": n, "unet_cores": r.get("unet_cores"), "unet_cpus_over50": r.get("unet_cpus_over50"),
               "unet_freq_eff_mhz": r.get("unet_freq_eff_mhz"), "temp_max_c": r.get("temp_max_c"),
               "cool_max": r.get("cool_max"), "peak_rss_mb": r["peak_rss_mb"]}
        for st in ("unet", "vae", "text", "infer", "e2e"):
            t = r[f"{st}_s_median"]
            s = base[f"{st}_s_median"] / t
            rec[f"{st}_s"] = t
            rec[f"{st}_speedup"] = s
            rec[f"{st}_eff"] = s / n
            rec[f"{st}_karp_flatt"] = karp_flatt(s, n)
        out.append(rec)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        for rec in out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})
    print(f"{'thr':>3}{'infer s':>9}{'S':>6}{'eff':>6}{'e_KF':>7} | {'unet S':>7}{'vae S':>7}{'text S':>7} |"
          f"{'cores':>6}{'cpu>50':>7}{'MHz':>6}{'Tmax':>6}")
    for r in out:
        kf = f"{r['infer_karp_flatt']:.3f}" if r["infer_karp_flatt"] is not None else "-"
        print(f"{r['threads']:>3}{r['infer_s']:>9.2f}{r['infer_speedup']:>6.2f}{r['infer_eff']:>6.2f}{kf:>7} | "
              f"{r['unet_speedup']:>7.2f}{r['vae_speedup']:>7.2f}{r['text_speedup']:>7.2f} |"
              f"{(r['unet_cores'] or 0):>6.2f}{r['unet_cpus_over50'] or '-':>7}{(r['unet_freq_eff_mhz'] or 0):>6.0f}"
              f"{(r['temp_max_c'] or 0):>6.1f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    assert abs(karp_flatt(2.0, 4) - (0.5 - 0.25) / 0.75) < 1e-12 and karp_flatt(1.0, 1) is None  # self-check
    main()
