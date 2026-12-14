#!/usr/bin/env python3
"""Summarise 06_benchmark.py results (+ e850/monitor.py CSVs) into one table: mean, median, std, P95 per stage.

    python e850/analyze_results.py --dir results/e850/bench [--out results/e850/metrics/bench_summary]

Per tag: latency statistics over the measured runs (warmup excluded); peak RSS; load time; from the monitor,
restricted to the UNet stage of the measured runs: CPU time of the process in cores (threads != cores used),
CPUs busier than 50 %, lowest cpufreq, hottest CPU zone, cooling state; swap growth over the whole run.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

STAGES = {"text_s": "text_encode", "unet_s": "unet_total", "vae_s": "vae_decode", "infer_s": "total_wo_load",
          "e2e_s": "total"}


def stats(v: list[float]) -> dict:
    s = sorted(v)
    p95 = s[min(len(s) - 1, max(0, round(0.95 * (len(s) - 1))))] if s else float("nan")  # nearest rank
    return {"mean": st.fmean(v), "median": st.median(v), "std": st.stdev(v) if len(v) > 1 else 0.0, "p95": p95,
            "min": s[0], "max": s[-1], "n": len(v)}


def busy_freq(rows: list[dict], cpu_cols: list[str], freq_cols: list[str]) -> float | None:
    """Utilization-weighted frequency: CPU i belongs to policy N, the largest N <= i (cpufreq policies are named
    after their first CPU)."""
    pol = sorted(int(c[len("freq_policy"):-len("_mhz")]) for c in freq_cols)
    num = den = 0.0
    for r in rows:
        for c in cpu_cols:
            i = int(c[len("util_cpu"):])
            n = max(p for p in pol if p <= i)
            u = float(r[c])
            num += u * int(r[f"freq_policy{n}_mhz"])
            den += u
    return num / den if den else None


def monitor_stats(csv_path: Path, rec: dict) -> dict:
    if not csv_path.exists():
        return {}
    with open(csv_path) as f:
        rd = csv.reader(f)
        head = next(rd, [])
        # early monitor CSVs named both cooling columns "cool_"; number duplicates instead of dropping one
        head = [h + str(head[:i].count(h)) if head.count(h) > 1 else h for i, h in enumerate(head)]
        rows = [dict(zip(head, r)) for r in rd]
    if not rows:
        return {}
    off = rec.get("perf_to_wall")
    meas = [r for r in rec["runs"] if not r["warmup"] and "marks" in r]
    win = [(m["marks"]["text_end"] + off, m["marks"]["unet_end"] + off) for m in meas] if off is not None else []
    unet = [r for r in rows if any(a <= float(r["t_wall"]) <= b for a, b in win)]
    cpu_cols = [k for k in rows[0] if k.startswith("util_cpu")]
    freq_cols = [k for k in rows[0] if k.startswith("freq_")]
    temp_cols = [k for k in rows[0] if k.startswith("temp_") and "G3D" not in k]
    cool_cols = [k for k in rows[0] if k.startswith("cool_")]
    out = {"temp_max_c": max(max(float(r[c]) for c in temp_cols) for r in rows),
           "temp_start_c": max(float(rows[0][c]) for c in temp_cols),
           "cool_max": max(max(int(r[c]) for c in cool_cols) for r in rows) if cool_cols else None,
           "swap_growth_mib": max(int(r["swap_used_mib"]) for r in rows) - int(rows[0]["swap_used_mib"]),
           "mem_avail_min_mib": min(int(r["mem_avail_mib"]) for r in rows)}
    if unet:
        out["unet_cores"] = st.fmean(float(r["proc_cores"]) for r in unet)
        util = {c[5:]: st.fmean(float(r[c]) for r in unet) for c in cpu_cols}
        out["unet_cpus_over50"] = sum(v > 50 for v in util.values())
        out["unet_util_per_cpu"] = {k: round(v) for k, v in util.items()}
        # an idle cluster sits at its lowest step, so a plain mean or min over clusters says little: weight each
        # sample's cluster frequency by how busy that cluster's CPUs were (freq the work actually ran at)
        out["unet_freq_eff_mhz"] = busy_freq(unet, cpu_cols, freq_cols)
        for c in freq_cols:  # freq_policy0_mhz -> unet_policy0_min_mhz / _mean_mhz
            out[f"unet_{c[5:-4]}_min_mhz"] = min(int(r[c]) for r in unet)
            out[f"unet_{c[5:-4]}_mean_mhz"] = st.fmean(int(r[c]) for r in unet)
        out["unet_samples"] = len(unet)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/e850/bench")
    ap.add_argument("--out", default="results/e850/metrics/bench_summary")
    args = ap.parse_args()
    d = Path(args.dir)
    table = []
    for jf in sorted(d.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        if "runs" not in rec:
            continue
        meas = [r for r in rec["runs"] if not r["warmup"]] or rec["runs"]
        row = {"tag": rec["tag"], "threads": rec["config"].get("threads"), "low_mem": rec["config"].get("low_mem"),
               "arena": rec["config"].get("arena"), "unet": Path(rec["files"]["unet"]["path"]).name,
               "text_encoder": Path(rec["files"]["text_encoder"]["path"]).name,
               "vae_decoder": "/".join(Path(rec["files"]["vae_decoder"]["path"]).parts[-2:]),
               "unet_mb": rec["files"]["unet"]["mb"], "load_s": rec["summary"]["load_s"],
               "peak_rss_mb": rec["summary"]["peak_rss_mb"], "peak_unet_mb": rec["summary"]["peak_unet_mb"],
               "peak_vae_mb": rec["summary"]["peak_vae_mb"], "throttled": rec["summary"]["throttled"]}
        for k, src in STAGES.items():
            for sk, v in stats([float(r[src]) for r in meas]).items():
                row[f"{k}_{sk}"] = v
        row.update(monitor_stats(d / f"{rec['tag']}.monitor.csv", rec))
        table.append(row)
    if not table:
        raise SystemExit(f"no results in {d}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = sorted({k for r in table for k in r if not isinstance(r.get(k), dict)}, key=lambda k: (k != "tag", k))
    with open(args.out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in table:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"{'tag':<30}{'thr':>4}{'n':>4}{'text':>7}{'unet':>8}{'vae':>7}{'infer':>8}{'±std':>6}{'p95':>7}"
          f"{'e2e':>7}{'peakMB':>8}{'cores':>6}{'cpu>50':>7}{'fEff':>6}{'Tmax':>6}{'cool':>5}")
    for r in table:
        print(f"{r['tag']:<30}{r['threads'] or '-':>4}{r['infer_s_n']:>4}{r['text_s_median']:>7.2f}"
              f"{r['unet_s_median']:>8.2f}{r['vae_s_median']:>7.2f}{r['infer_s_median']:>8.2f}{r['infer_s_std']:>6.2f}"
              f"{r['infer_s_p95']:>7.2f}{r['e2e_s_median']:>7.2f}{r['peak_rss_mb']:>8.0f}"
              f"{r.get('unet_cores', float('nan')):>6.2f}{r.get('unet_cpus_over50', '-'):>7}"
              f"{r.get('unet_freq_eff_mhz') or float('nan'):>6.0f}{r.get('temp_max_c', float('nan')):>6.1f}"
              f"{str(r.get('cool_max', '-')):>5}")
    print(f"saved {args.out}.csv/.json (medians in seconds)")


if __name__ == "__main__":
    main()
