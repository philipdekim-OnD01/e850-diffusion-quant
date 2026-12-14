"""[E850] Workload comparison for the report: each configuration measured on the board, its speed and its CPU use.

A workload is (engine, threads, CPU frequency cap, memory clock). Its runs come from results/e850/bench/<tag>.json,
or from the session logs (results/e850/logs/*.log) when the run never wrote one: stopped by the PMIC guard in
e850/run_benchmark.sh, or the board hung. A probe and the full measurement of the same configuration are merged.
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
from pathlib import Path

RUN = re.compile(r"\[(warmup|run \d+)\] step ([\d.]+)s × \d+ \| text ([\d.]+)s \| vae ([\d.]+)s \| total ([\d.]+)s")
HEAD = re.compile(r"^##### (\S+) \(taskset")
TAG = re.compile(r"e850_(?:(ncnn)_)?t(\d+)(?:_c(\d+))?(?:_m(\d+))?(_probe)?")
PMIC = re.compile(r"^\[pmic\] (\S+) cap \S+ OI \+(\d+) OCP \+(\d+)")
DONE, PMIC_STOP, HUNG, FAILED = "완료", "PMIC 경고로 중단", "보드 멈춤", "실패"


def log_runs(logs: list[Path]) -> dict[str, list[dict]]:
    """tag -> runs printed by 06_benchmark.py in the session logs; the last block of a tag wins (logs oldest first)."""
    out: dict[str, list[dict]] = {}
    for f in logs:
        tag = None
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if m := HEAD.match(line):
                tag = m.group(1)
                out[tag] = []
            elif tag and (m := RUN.search(line)):
                out[tag].append({"warmup": m.group(1) == "warmup", "unet": float(m.group(2)),
                                 "text": float(m.group(3)), "vae": float(m.group(4)), "total": float(m.group(5))})
    return out


def pmic_events(path: Path) -> dict[str, tuple[int, int]]:
    """tag -> (OI, OCP) increments that run_benchmark.sh wrote to pmic.txt after the run."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if m := PMIC.match(line):
                out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def json_runs(rec: dict) -> list[dict]:
    return [{"warmup": r["warmup"], "unet": r["unet_total"], "text": r["text_encode"], "vae": r["vae_decode"],
             "total": r["total_wo_load"]} for r in rec["runs"]]


def collect(bench_dir: Path, log_dir: Path) -> list[dict]:
    """One row per workload: thread experiments with ORT INT8 (e850_t<N>) and every NCNN tag (e850_ncnn_t<N>...)."""
    logs = log_runs(sorted(log_dir.glob("*.log"), key=lambda f: f.stat().st_mtime)) if log_dir.exists() else {}
    pmic = pmic_events(bench_dir / "pmic.txt")
    tags = {f.stem for f in bench_dir.glob("*.monitor.csv")} | set(logs)
    groups: dict[tuple, list[str]] = {}
    for t in sorted(tags):
        m = TAG.fullmatch(t)
        if m:
            key = ("NCNN FP16" if m.group(1) else "ORT INT8", int(m.group(2)), int(m.group(3) or 0), int(m.group(4) or 0))
            groups.setdefault(key, []).append(t)
    rows = []
    for (engine, threads, cap, mif), ts in groups.items():
        runs, status, oi, ocp, rec_tag = [], DONE, 0, 0, None
        for t in sorted(ts, key=lambda t: t.endswith("_probe")):  # full measurement first
            jf = bench_dir / f"{t}.json"
            if jf.exists():
                runs += json_runs(json.loads(jf.read_text(encoding="utf-8")))
                rec_tag = rec_tag or t
            else:
                runs += logs.get(t, [])
            e = pmic.get(t)
            if e:
                oi, ocp = oi + e[0], ocp + e[1]
            if not jf.exists():  # pmic.txt gets a line when the run ends; none means it never ended
                status = PMIC_STOP if e and sum(e) else FAILED if e else HUNG
        meas = [r for r in runs if not r["warmup"]]
        use = meas or runs  # a run that hung after its warmup only has the warmup
        med = (lambda k: st.median(r[k] for r in use)) if use else (lambda k: None)
        label = f"{engine} {threads}스레드 · " + (f"{cap} MHz" if cap else "상한 없음") + (f" · 메모리 {mif}" if mif else "")
        rows.append({"label": label, "engine": engine, "threads": threads, "cap": cap or None, "mif": mif or None,
                     "tags": ts, "json_tag": rec_tag, "n": len(meas), "warmup_only": not meas and bool(runs),
                     "total": med("total"), "unet": med("unet"), "vae": med("vae"), "text": med("text"),
                     "status": status, "oi": oi if any(t in pmic for t in ts) else None,
                     "ocp": ocp if any(t in pmic for t in ts) else None,
                     "pmic_partial": any(t in pmic for t in ts) and not all(t in pmic for t in ts)})
    return sorted(rows, key=lambda r: (r["engine"] != "ORT INT8", r["threads"] if r["engine"] == "ORT INT8" else 0,
                                       -(r["cap"] or 9999), r["mif"] or 0))


def cpu_window(bench_dir: Path, tag: str) -> dict | None:
    """Per-CPU utilisation in the compute part of each stage (model loading left out, like the latencies) of the
    median measured run of <tag>: {segments: [{name, dur, edges [s], util [CPU][cell] %}], total, busy_cores}.
    A monitor sample is the utilisation since the previous sample, so cell i spans (t[i-1], t[i]]."""
    rec = json.loads((bench_dir / f"{tag}.json").read_text(encoding="utf-8"))
    meas = [r for r in rec["runs"] if not r["warmup"] and "marks" in r]
    off = rec.get("perf_to_wall")
    if not meas or off is None or not (bench_dir / f"{tag}.monitor.csv").exists():
        return None
    run = sorted(meas, key=lambda r: r["total_wo_load"])[len(meas) // 2]
    mk = {k: v + off for k, v in run["marks"].items()}
    with open(bench_dir / f"{tag}.monitor.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t = [float(r["t_wall"]) for r in rows]
    cpus = sorted((k for k in rows[0] if k.startswith("util_cpu")), key=lambda k: int(k[8:])) if rows else []
    segs, busy = [], 0.0
    # each stage = load (low-mem) + compute + release; compute starts right after the load. The stage mark comes
    # after the release, which takes about 0.4 s for the NCNN UNet, so counting back from the mark would be wrong.
    ld = run.get("load", {})
    for name, s0, key, dur in (("text", mk["start"], "text_encoder", run["text_encode"]),
                               ("UNet", mk["text_end"], "unet", run["unet_total"]),
                               ("VAE", mk["unet_end"], "vae_decoder", run["vae_decode"])):
        start = s0 + ld.get(key, 0.0)
        end = start + dur
        cells = [i for i in range(1, len(t)) if t[i] > start and t[i - 1] < end]
        if not cells:
            return None
        edges = [max(t[cells[0] - 1], start) - start] + [min(t[i], end) - start for i in cells]
        util = [[float(rows[i][c]) for i in cells] for c in cpus]
        busy += sum((e1 - e0) * sum(u[k] for u in util) / 100 for k, (e0, e1) in enumerate(zip(edges, edges[1:])))
        segs.append({"name": name, "dur": dur, "edges": edges, "util": util})
    total = sum(sg["dur"] for sg in segs)
    return {"segments": segs, "total": run["total_wo_load"], "busy_cores": busy / total}


if __name__ == "__main__":  # self-check on a synthetic log and pmic file
    import tempfile

    d = Path(tempfile.mkdtemp())
    (d / "s.log").write_text("##### e850_ncnn_t8_c1586 (taskset 0-7): x\n"
                             "  [warmup] step 4.0s × 1 | text 0.4s | vae 1.2s | total 5.6s | RSS 1/1 MB 60°C\n"
                             "  [run 1] step 3.8s × 1 | text 0.4s | vae 1.2s | total 5.4s | RSS 1/1 MB 60°C\n"
                             "##### e850_ncnn_t8_c1742_probe (taskset 0-7): x\n"
                             "  [run 1] step 3.7s × 1 | text 0.4s | vae 1.1s | total 5.2s | RSS 1/1 MB 60°C\n",
                             encoding="utf-8")
    (d / "pmic.txt").write_text("[pmic] e850_ncnn_t8_c1742_probe cap 1742000 OI +3 OCP +1\n", encoding="utf-8")
    rows = {r["label"]: r for r in collect(d, d)}
    a, b = rows["NCNN FP16 8스레드 · 1586 MHz"], rows["NCNN FP16 8스레드 · 1742 MHz"]
    assert (a["status"], a["n"], a["total"], a["oi"]) == (HUNG, 1, 5.4, None), a
    assert (b["status"], b["oi"], b["ocp"], b["total"]) == (PMIC_STOP, 3, 1, 5.2), b
    print("workloads self-check ok")
