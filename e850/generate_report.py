#!/usr/bin/env python3
"""[PC] Korean HTML report from the measured results in results/e850 (one self-contained file).

    python e850/generate_report.py            # -> results/e850/charts/*.png, results/e850/report/index.html

Every number comes from a file under results/e850 (metrics/*.json|csv, bench/*.json, eval/*/*.png) or from the
original project's README (RP5_REPORTED, labelled as reported). A value that is missing prints as 미측정.
Needs matplotlib and Pillow (requirements-pc.txt).
"""
from __future__ import annotations

import base64
import csv
import glob
import html
import io
import json
import re
from pathlib import Path

from PIL import Image

import report_charts as rc
import workloads

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "e850"
M = R / "metrics"
CH = R / "charts"
OUT = R / "report" / "index.html"
MISSING = "미측정"

# Original project README (Pi 5 2 GB, 4 threads, ORT 1.32, --low-mem --no-arena, median of 3): reported, not ours.
RP5_REPORTED = {"text_s": 0.07, "unet_s": 2.27, "vae_s": 2.40, "infer_s": 4.75, "peak_rss_mb": 707,
                "unet_fp32_mb": 1265, "unet_int8_mb": 352, "clip_pc_fp32": 34.00, "clip_pc_int8": 33.97}
# Upstream 6297da9 (2026-12-14, README): the Pi's decoder comparison with the same INT8 UNet and dynamic-INT8 text
# encoder, 4 threads at 2.4 GHz, median of 3; CLIP on the x86 server with the FP32 text encoder (48 images)
RP5_DEC = {"fp32": {"vae_s": 2.29, "infer_s": 4.60, "clip": 33.97}, "fp16": {"vae_s": 2.01, "infer_s": 4.41, "clip": 33.97},
           "int8": {"vae_s": 0.59, "infer_s": 2.88, "clip": 34.01}}
RP5_LATEST = {"text_s": 0.07, "unet_s": 2.23, "vae_s": 0.59, "infer_s": 2.88, "peak_rss_mb": 713}
RP5_MHZ, CAP_MHZ = 2400, 1456


def jload(name: str):
    p = M / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def num(v, fmt="{:.2f}", unit=""):
    return MISSING if v is None else fmt.format(v) + unit


def esc(s) -> str:
    return html.escape(str(s))


# ---------------------------------------------------------------- data
bench = {r["tag"]: r for r in (jload("bench_summary.json") or [])}
scaling = []
if (M / "cpu_scaling.csv").exists():
    with open(M / "cpu_scaling.csv", encoding="utf-8") as f:
        scaling = [{k: (float(v) if v not in ("", "None") else None) for k, v in r.items()} for r in csv.DictReader(f)]
quality_main = jload("quality_main.json") or jload("quality_main_partial.json") or {}
quality_pc = jload("quality_pc_variants.json") or {}
# profiles run under a CPU/MIF cap carry a _c<MHz>[_m<MHz>] suffix
kernels = {re.sub(r"_c\d+(?:_m\d+)?$", "", t): k for t, k in (jload("kernel_check.json") or {}).items()}
sysinfo = jload("system_info.json") or {}
micro_txt = (M / "microbench.txt").read_text(encoding="utf-8") if (M / "microbench.txt").exists() else ""

thread_rows = sorted((r for t, r in bench.items() if re.fullmatch(r"e850_t\d+", t)), key=lambda r: r["threads"])
best = next((r for t, r in sorted(bench.items()) if t.startswith("e850_best_t")), None)
# E00-E09 ran under a CPU cap and a held memory clock (tag suffix _c<MHz>_m<MHz>, e850/root_session.sh)
exp = {re.sub(r"_c\d+(?:_m\d+)?$", "", t[len("e850_"):]): r for t, r in bench.items() if re.match(r"e850_E\d\d_", t)}
# NCNN FP16 with and without Winograd, same cap and memory clock as E00-E09: for the memory table and Pareto chart
exp.update({k: bench[t] for k, t in (("ncnn_t8", "e850_ncnn_t8_c1456_m1539"),
                                     ("ncnn_nowino_t8", "e850_ncnn_nowino_t8_c1456_m1539")) if t in bench})
base = bench.get("e850_int8_baseline")
work = workloads.collect(R / "bench", R / "logs") if (R / "bench").exists() else []
# E850 optimized: the fastest NCNN workload measured to the end without a PMIC event (e850/cap_sweep.sh)
_ok = [w for w in work if w["engine"] == "NCNN FP16" and w["status"] == workloads.DONE and w["json_tag"] in bench]
opt_w = min(_ok, key=lambda w: bench[w["json_tag"]]["infer_s_median"], default=None)
opt = bench[opt_w["json_tag"]] if opt_w else None
OPT_NAME = "E850 최적 (NCNN FP16 " + opt_w["label"].split(" ", 2)[2] + ")" if opt_w else ""
wk = {w["label"]: w for w in work}


def micro():
    """microbench.txt -> {threads: {copy, triad, fp32, int8}} (last run of each thread count)."""
    out = {}
    for m in re.finditer(r"threads (\d+)\s+copy ([\d.]+) GB/s\s+triad ([\d.]+)", micro_txt):
        out.setdefault(int(m[1]), {}).update(copy=float(m[2]), triad=float(m[3]))
    for m in re.finditer(r"threads (\d+)\s+fp32 fma ([\d.]+) GFLOP/s\s+int8 smull\+sadalp ([\d.]+)", micro_txt):
        ok = "peak.c warms up" in micro_txt[:m.start()]  # earlier FP32 ran before the clock rose (microbench.txt note)
        out.setdefault(int(m[1]), {}).update(fp32=float(m[2]) if ok else None, int8=float(m[3]))
    return out


MICRO = micro()


# ---------------------------------------------------------------- charts
def make_charts() -> dict[str, Path]:
    c: dict[str, Path] = {}
    if thread_rows:
        xs = [r["threads"] for r in thread_rows]
        c["lat"] = rc.line(xs, {"전체(로딩 제외)": ([r["infer_s_median"] for r in thread_rows], rc.E850),
                                "UNet": ([r["unet_s_median"] for r in thread_rows], rc.THIRD),
                                "VAE decoder": ([r["vae_s_median"] for r in thread_rows], rc.RP5)},
                           "ORT intra-op 스레드 수", "초 (중앙값)", "스레드 수와 지연 시간 (E850, 10회 중앙값)",
                           CH / "01_thread_latency.png")
        c["temp"] = rc.line(xs, {"최고 CPU 온도": ([r.get("temp_max_c") for r in thread_rows], rc.E850)},
                            "ORT intra-op 스레드 수", "°C", "스레드 수와 CPU 최고 온도 (LITTLE0/1 중 높은 값)",
                            CH / "03_thread_temperature.png", ylim0=False)
    if scaling:
        xs = [int(r["threads"]) for r in scaling]
        c["speed"] = rc.line(xs, {"전체": ([r["infer_speedup"] for r in scaling], rc.E850),
                                  "UNet": ([r["unet_speedup"] for r in scaling], rc.THIRD),
                                  "VAE": ([r["vae_speedup"] for r in scaling], rc.RP5)},
                             "ORT intra-op 스레드 수", "1스레드 대비 배수", "스레드 수와 속도 향상",
                             CH / "02_thread_speedup.png", ideal=xs)
    mem = [(lab, exp[k]["peak_rss_mb"]) for k, lab in EXP_LABELS.items() if k in exp]
    if mem:
        c["mem"] = rc.hbar([m[0] for m in mem], [m[1] for m in mem], rc.E850, "peak RSS (MB)",
                           "정밀도·설정별 최대 메모리 (E850 실측)", CH / "04_precision_memory.png", fmt="{:.0f}")
    qv = quality_pc.get("variants", {})
    qrows = [(QUALITY_LABELS[k], qv[k]["lpips"]) for k in QUALITY_LABELS if k in qv and "lpips" in qv[k]]
    for k, lab in (("e850-int8", "E850 INT8 (TE 동적 INT8)"), ("e850-int8-te32", "E850 INT8 (TE FP32)"),
                   ("e850-int8dec-te32", "E850 INT8 + INT8 Decoder"), ("e850-ncnn", "E850 NCNN FP16")):
        if "lpips" in quality_main.get("variants", {}).get(k, {}):
            qrows.append((lab, quality_main["variants"][k]["lpips"]))
    if qrows:
        c["quality"] = rc.hbar([q[0] for q in qrows], [q[1] for q in qrows], rc.E850,
                               "LPIPS (FP32 기준, 낮을수록 같음)", "정밀도별 이미지 차이 (48장 평균)",
                               CH / "05_precision_quality.png", fmt="{:.3f}",
                               highlight={l for l, _ in qrows if l.startswith("E850")})
    st = [("RP5 보고값 (4스레드)", RP5_REPORTED["text_s"], RP5_REPORTED["unet_s"], RP5_REPORTED["vae_s"])]
    for r, lab in ((base, "E850 4스레드"), (best, f"E850 최적 {best['threads']}스레드" if best else "")):
        if r:
            st.append((lab, r["text_s_median"], r["unet_s_median"], r["vae_s_median"]))
    st += [(f"E850 {r['threads']}스레드", r["text_s_median"], r["unet_s_median"], r["vae_s_median"])
           for r in thread_rows if r["threads"] == 1]
    if opt:
        st.insert(1, ("E850 최적 (NCNN FP16)", opt["text_s_median"], opt["unet_s_median"], opt["vae_s_median"]))
    if len(st) > 1:
        c["stages"] = rc.stacked_stages(st, "단계별 실행 시간", CH / "06_stage_times.png")
    e = opt or best or base
    if e:
        c["rp5"] = rc.grouped_two(["text encoder", "UNet", "VAE", "합계"],
                                  [e["text_s_median"], e["unet_s_median"], e["vae_s_median"], e["infer_s_median"]],
                                  [RP5_REPORTED[k] for k in ("text_s", "unet_s", "vae_s", "infer_s")],
                                  "E850 최적 (NCNN FP16)" if e is opt else f"E850 실측 ({e['threads']}스레드)",
                                  "RP5 보고값 (4스레드)", "초",
                                  "Raspberry Pi 5와 Exynos 850 (로딩 제외)", CH / "07_rp5_vs_e850.png")
    wl = [w for w in work if w["total"] is not None]
    if wl:
        c["work"] = rc.workload_bars(
            [{"label": w["label"], "total": w["total"], "engine": w["engine"], "done": w["status"] == workloads.DONE,
              "note": "워밍업 1회만" * w["warmup_only"] + (" · " * w["warmup_only"] if w["status"] != workloads.DONE else "")
                      + (w["status"] if w["status"] != workloads.DONE else "")} for w in wl],
            RP5_REPORTED["infer_s"], f"RP5 보고값 {RP5_REPORTED['infer_s']} s", "워크로드별 이미지 1장 시간 (E850 실측)",
            CH / "09_workload_latency.png")
    panels = []
    for w in wl:
        if w["json_tag"] and (w["engine"] == "NCNN FP16" or w["threads"] in (1, 4, 8)):
            win = workloads.cpu_window(R / "bench", w["json_tag"])
            if win:
                panels.append((f"{w['label']} · {win['total']:.2f} s · 평균 {win['busy_cores']:.1f}코어", win))
    if panels:
        c["cpu"] = rc.cpu_heatmaps(panels, "워크로드별 코어 사용률 (중앙값 실행 1회)", CH / "10_cpu_usage.png")
    pts = [(lab, exp[k]["peak_rss_mb"], exp[k]["infer_s_median"]) for k, lab in EXP_LABELS.items() if k in exp]
    if pts:
        c["pareto"] = rc.pareto(pts, "메모리와 지연 시간의 파레토 경계 (E850)", CH / "08_memory_latency_pareto.png")
    return c


EXP_LABELS = {  # bench tag (without e850_) -> chart label
    "E00_fp32": "E00 FP32 전체", "E01_mixed_xup2sc": "E01 mixed INT8 (기준)", "E02_full": "E02 full INT8",
    "E03_mixed_noexcl": "E03 mixed, 제외 없음", "E03_full_xup2sc": "E03 full + shortcut 제외",
    "E04_mixed_split": "E04 mixed + split", "E04_full_split": "E04 full + split",
    "E05_te_fp32": "E05 TE FP32", "E05_te_fp16": "E05 TE FP16", "E05_te_int4": "E05 TE INT4",
    "E05_te_int4g": "E05 TE INT4 (그룹)", "E06_vae_fp16": "E06 VAE FP16",
    "E07_vae_int8": "E07 VAE INT8", "E08_arena_on": "E08 arena 켬", "E09_lowmem_off": "E09 low-mem 끔",
    "E09_ort_default": "E09 ORT 기본값",
    "ncnn_t8": "NCNN FP16 (Winograd)", "ncnn_nowino_t8": "NCNN FP16 (Winograd 끔)"}
QUALITY_LABELS = {  # quality_pc_variants key -> label (PC, text encoder FP32 unless the name says otherwise)
    "int8-mixed-xup2sc": "PC mixed INT8 (기준)", "int8-mixed-split": "PC mixed + split",
    "int8-full-xup2sc": "PC full + shortcut 제외", "int8-full-split": "PC full + split", "int8-mixed": "PC mixed, 제외 없음",
    "int8-full": "PC full INT8", "te-dynint8": "PC TE 동적 INT8", "te-fp16": "PC TE FP16", "vae-int8": "PC VAE INT8",
    "vae-fp16": "PC VAE FP16"}


# ---------------------------------------------------------------- html pieces
def img_uri(path: Path, size: int | None = None, quality: int = 86) -> str:
    im = Image.open(path)
    if path.suffix == ".png" and size is None and "charts" in path.parts:
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    im = im.convert("RGB")
    if size:
        im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def figure(charts: dict, key: str, caption: str) -> str:
    if key not in charts:
        return f'<p class="miss">그래프 없음: {esc(caption)} ({MISSING})</p>'
    return (f'<figure class="plate"><img src="{img_uri(charts[key])}" alt="{esc(caption)}">'
            f"<figcaption>{caption}</figcaption></figure>")


def table(head: list[str], rows: list[list], cls: str = "") -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def sec(n: int, sid: str, title: str, body: str) -> str:
    return f'<section id="{sid}" class="band"><h2><span>{n}.</span> {esc(title)}</h2>{body}</section>'


def p(*paras: str) -> str:
    return "".join(f"<p>{x}</p>" for x in paras)


def ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


# ---------------------------------------------------------------- sections
def s_hw() -> str:
    cpu, cf, th, mem = sysinfo.get("cpu", {}), sysinfo.get("cpufreq", {}), sysinfo.get("thermal", {}), sysinfo.get("memory", {})
    has = cpu.get("has", {})
    probe = sysinfo.get("isa_probe", {})
    yn = lambda b: "있음" if b else "없음"  # noqa: E731
    rows = [["보드", esc(sysinfo.get("board", MISSING))],
            ["CPU", "Cortex-A55 (MIDR part 0xd05) × 8, 클러스터 2개 (CPU0-3, CPU4-7)"],
            ["주파수 (cpufreq)", "546–2002 MHz, governor schedutil, 클러스터 단위로 바뀜"],
            ["Dot Product (sdot)", f"{yn(has.get('asimddp'))} (커널 HWCAP, 실행 시험 SIGILL)"],
            ["FP16 산술 (asimdhp)", f"{yn(has.get('asimdhp'))} (fp16 fadd 실행 확인)"],
            ["I8MM / BF16 / SVE", f"{yn(has.get('i8mm'))} / {yn(has.get('bf16'))} / {yn(has.get('sve'))} (실행 시험 SIGILL)"],
            ["메모리", f"MemTotal {mem.get('mem_total_mib', MISSING)} MiB, zram swap {mem.get('swap_total_mib', MISSING)} MiB"],
            ["메모리 컨트롤러 (MIF devfreq)", "측정 중 1539 MHz 고정 (time_in_state)"],
            ["GPU", esc(sysinfo.get("gpu", {}).get("gpuinfo", MISSING)) + " (ORT용 실행 공급자 없음)"],
            ["NPU", "사용할 수 있는 장치 없음 (/dev에 NPU 노드 없음)"],
            ["온도 센서와 트립", "LITTLE0, LITTLE1, G3D. CPU 트립 76/81/86/91/96/101 °C에서 cpufreq 단계 제한, 115 °C hot"],
            ["OS / 커널", "Debian 12, vendor Linux 5.10.157 (Android 13 BSP)"],
            ["Python / ORT", f"{sysinfo.get('runtime', {}).get('python', MISSING)} / onnxruntime "
                             f"{sysinfo.get('runtime', {}).get('onnxruntime', MISSING)} (CPUExecutionProvider)"]]
    mb = ""
    if MICRO:
        mrows = [[f"{n}", num(v.get('copy'), '{:.2f}', ' GB/s'), num(v.get('triad'), '{:.2f}', ' GB/s'),
                  num(v.get('fp32'), '{:.1f}', ' GFLOP/s'), num(v.get('int8'), '{:.1f}', ' GOP/s')]
                 for n, v in sorted(MICRO.items())]
        mb = ("<h3>마이크로벤치 (E850 실측)</h3>"
              + table(["스레드", "STREAM copy", "STREAM triad", "FP32 FMA 최대", "INT8 (smull+sadalp) 최대"], mrows)
              + p("INT8 값은 Dot Product가 없는 코어에서 int8 곱셈-누적에 쓸 수 있는 명령 쌍(smull 8개 곱 + sadalp "
                  "누적)의 처리량이다. 1스레드는 CPU4, 4·8스레드는 CPU0부터 붙였다. 측정 코드: "
                  "<code>e850/microbench/</code>.",
                  "2026-12-14 이전의 FP32 값은 실제의 약 절반으로 나왔다. 측정 코드가 FP32를 맨 먼저, 새 스레드가 생긴 직후 "
                  "약 0.1 s 안에 쟀는데, 그때는 schedutil이 그 스레드의 클럭을 아직 올리지 않았다(같은 루프를 같은 프로세스에서 "
                  "다시 재면 7.9가 아니라 14.1 GFLOP/s). 1스레드는 0.5 s 예열을 넣은 코드로 다시 쟀다. 4·8스레드 FP32는 "
                  "다시 재기 전까지 미측정으로 둔다. INT8은 FP32 다음에 재므로 영향을 받지 않았다."))
    return (p("아래 값은 모두 10번 보드에서 직접 읽거나 실행해 확인했다(<code>e850/detect_hardware.py</code>, "
              "<code>results/e850/metrics/system_info.json</code>). 문서의 사양표가 아니라 실행 시험으로 명령어 "
              "확장을 확인한 이유는, 이 보드의 Cortex-A55가 Arm 문서상 가질 수 있는 Dot Product를 실제로는 "
              "쓸 수 없기 때문이다.")
            + table(["항목", "실측 내용"], rows, "stack") + mb)


def s_threads(charts) -> str:
    if not thread_rows:
        return p(f"스레드 실험 결과 {MISSING}.")
    rows = []
    sc = {int(r["threads"]): r for r in scaling}
    for r in thread_rows:
        s = sc.get(r["threads"], {})
        rows.append([r["threads"], num(r["infer_s_mean"]), num(r["infer_s_median"]), num(r["infer_s_std"], "{:.3f}"),
                     num(r["infer_s_p95"]), num(r["unet_s_median"]), num(r["vae_s_median"]), num(r["text_s_median"]),
                     num(s.get("infer_speedup")), num(s.get("infer_eff"), "{:.0%}"), num(r.get("unet_cores")),
                     r.get("unet_cpus_over50", MISSING), num(r.get("unet_freq_eff_mhz"), "{:.0f}"),
                     num(r.get("temp_max_c"), "{:.0f}"), num(r["peak_rss_mb"], "{:.0f}"), num(r["load_s"])])
    tbl = table(["스레드", "평균", "중앙값", "표준편차", "P95", "UNet", "VAE", "text", "속도 향상", "효율",
                 "UNet 중 사용 코어", "50% 넘은 CPU", "작업 MHz", "최고 °C", "peak MB", "로딩 s"], rows)
    bt = ""
    if best:
        bt = p(f"<b>최적 설정 30회 반복 (E10)</b>: {best['threads']}스레드, 로딩 제외 평균 "
               f"{num(best['infer_s_mean'])} s, 중앙값 {num(best['infer_s_median'])} s, 표준편차 "
               f"{num(best['infer_s_std'], '{:.3f}')} s, P95 {num(best['infer_s_p95'])} s, 최소–최대 "
               f"{num(best['infer_s_min'])}–{num(best['infer_s_max'])} s, 로딩 포함 {num(best['e2e_s_median'])} s, "
               f"peak RSS {num(best['peak_rss_mb'], '{:.0f}')} MB, 최고 {num(best.get('temp_max_c'), '{:.0f}')} °C.")
    return (THREADS_TEXT() + figure(charts, "lat", "그림 1. 스레드 수와 지연 시간 (10회 중앙값, 워밍업 1회 제외)")
            + figure(charts, "speed", "그림 2. 1스레드 대비 속도 향상. 회색 선은 이상적인 선형 향상")
            + tbl + bt)


def THREADS_TEXT() -> str:
    t = {r["threads"]: r for r in thread_rows}
    sc = {int(r["threads"]): r for r in scaling}
    if not (1 in t and 8 in t and 8 in sc):
        return ""
    return p(f"원본과 같은 ONNX Runtime INT8 구성(mixed INT8 UNet, 동적 INT8 text encoder)에서 스레드를 1개에서 8개로 "
             f"늘리면 이미지 1장이 {num(t[1]['infer_s_median'])} s에서 {num(t[8]['infer_s_median'])} s로 줄어든다"
             f"({num(sc[8]['infer_speedup'], '{:.2f}')}배, 효율 {num(sc[8]['infer_eff'], '{:.0%}')}). 4스레드부터 이상적인 "
             "선형 향상에서 멀어지고, 6스레드에서 8스레드로 갈 때는 거의 늘지 않는다.",
             f"원인은 세 가지가 겹친다. 첫째, 열 제한이다. UNet을 도는 동안 작업 주파수가 1스레드 "
             f"{num(t[1].get('unet_freq_eff_mhz'), '{:.0f}')} MHz에서 8스레드 {num(t[8].get('unet_freq_eff_mhz'), '{:.0f}')} MHz로 "
             f"내려가고, 최고 온도는 {num(t[8].get('temp_max_c'), '{:.0f}')} °C, 냉각 단계는 {num(t[8].get('cool_max'), '{:.0f}')}까지 "
             "올라간다. 둘째, 메모리 대역폭이다. STREAM copy는 4스레드 7.9 GB/s, 8스레드 10.4 GB/s로 코어 수만큼 늘지 "
             "않는다. 셋째, 뒤에 알게 된 CPU 전원 한계다. ORT 8스레드 측정 동안 PMIC가 CPU 전원(BUCK1)의 과전류 경고를 "
             "804회, 과전류 보호를 14회 냈다(아래 워크로드 절과 12장).")


def s_memory(charts) -> str:
    rows = []
    for k, lab in EXP_LABELS.items():
        r = exp.get(k)
        if not r:
            rows.append([esc(lab), MISSING, MISSING, MISSING, MISSING, MISSING, MISSING])
            continue
        rows.append([esc(lab), num(r["unet_mb"], "{:.0f}"), num(r["peak_rss_mb"], "{:.0f}"),
                     num(r["peak_unet_mb"], "{:.0f}"), num(r["infer_s_median"]), num(r["load_s"]),
                     num(r.get("swap_growth_mib"), "{:.0f}")])
    return (MEMORY_TEXT() + figure(charts, "mem", "그림 4. 설정별 peak RSS (E850 실측)")
            + figure(charts, "pareto", "그림 8. 메모리와 지연 시간. 파란 선이 파레토 경계(둘 다 더 나은 설정이 없는 점)")
            + table(["설정", "UNet 파일 MB", "peak RSS MB", "UNet 단계 peak MB", "로딩 제외 s (중앙값)", "로딩 s",
                     "swap 증가 MiB"], rows))


def MEMORY_TEXT() -> str:
    e1, n8, nw = exp.get("E01_mixed_xup2sc"), exp.get("ncnn_t8"), exp.get("ncnn_nowino_t8")
    dflt, arena, e2 = exp.get("E09_ort_default"), exp.get("E08_arena_on"), exp.get("E02_full")
    if not (e1 and n8 and nw):
        return ""
    mb = lambda r: num(r and r["peak_rss_mb"], "{:.0f}", " MB")
    return p(f"표의 값은 모두 E850 10번 보드에서 잰 최대 RSS(peak resident set size)다. 같은 CPU 상한(1456 MHz)과 "
             f"메모리 클럭(1539 MHz)에서 쟀다. 원본 구성(mixed INT8 UNet, 모델을 단계마다 내림, ORT arena 끔)은 "
             f"{mb(e1)}다. RP5 보고값 707 MB보다 조금 크다. UNet을 전부 INT8로 바꾸면 {mb(e2)}로 가장 작다. ORT 기본 설정"
             f"(모델 셋을 함께 올리고 arena 켬)은 {mb(dflt)}이고, arena만 켜도 {mb(arena)}가 된다.",
             f"가장 빠른 NCNN FP16은 {mb(n8)}를 쓴다. 메모리 대부분은 UNet 단계에서 쓰인다. Winograd 합성곱은 3×3 커널을 "
             f"변환해 따로 저장하는데, 이 변환 가중치가 원래 가중치의 몇 배이기 때문으로 본다(추정). Winograd를 끄면 "
             f"{mb(nw)}로 줄지만, 이미지 1장이 {num(n8['infer_s_median'])} s에서 {num(nw['infer_s_median'])} s로 늘어난다"
             f"(UNet {num(n8['unet_s_median'])} → {num(nw['unet_s_median'])} s). 가용 메모리가 약 2.9 GB인 이 보드에서는 "
             "1.8 GB를 쓸 수 있지만, 2 GB 보드에서는 Winograd를 끈 쪽을 써야 한다.",
             E00_TEXT())


def E00_TEXT() -> str:
    e0, e1 = exp.get("E00_fp32"), exp.get("E01_mixed_xup2sc")
    if not e0:
        return ("<b>FP32 전체(E00): 미측정.</b> FP32 가중치(1.76 GB)는 메모리 한도를 건 cgroup 안에서만 돌리도록 했다. "
                "그런데 root 세션 안에서는 사용자 systemd 버스가 없어 cgroup을 만들지 못하고 실행이 멈췄다"
                "(`Failed to connect to bus`).")
    return (f"<b>FP32 전체(E00)</b>는 메모리 한도(2.4 GB + swap 1 GB)를 건 cgroup 안에서 쟀다. 최대 RSS "
            f"{num(e0['peak_rss_mb'], '{:.0f}', ' MB')}, swap 증가 {num(e0.get('swap_growth_mib'), '{:.0f}', ' MiB')}, "
            f"이미지 1장 {num(e0['infer_s_median'])} s(UNet {num(e0['unet_s_median'])} s)다. 같은 조건의 원본 구성 "
            f"E01({num(e1 and e1['infer_s_median'])} s)과 비교하면 INT8 UNet의 이득은 이 CPU에서 "
            f"{num(ratio(e0['unet_s_median'], e1 and e1['unet_s_median']))}배다.")


def s_quality(charts) -> str:
    qv, qm = quality_pc.get("variants", {}), quality_main.get("variants", {})
    rows = [["PC FP32 (기준)", "-", "-", "-", num(qm.get("ref", {}).get("clip"), "{:.2f}")]]
    for k, lab in (("pc-int8", "PC mixed INT8 (TE 동적 INT8, Mac SME)"), ("pc-int8-te32", "PC mixed INT8 (TE FP32)"),
                   ("e850-int8", "E850 mixed INT8 (TE 동적 INT8)"), ("e850-int8-te32", "E850 mixed INT8 (TE FP32)"),
                   ("e850-int8dec-te32", "E850 mixed INT8 + INT8 Decoder (TE FP32)"),
                   ("pc-ncnn", "PC NCNN FP16 (Mac)"), ("e850-ncnn", "E850 NCNN FP16 (최적 설정)")):
        v = qm.get(k, {})
        rows.append([lab, num(v.get("psnr")), num(v.get("ssim"), "{:.3f}"), num(v.get("lpips"), "{:.3f}"),
                     num(v.get("clip"), "{:.2f}")])
    rows.append(["RP5 결과 (보고값)", MISSING, MISSING, MISSING,
                 f"x86 서버, TE FP32: FP32 Decoder {RP5_DEC['fp32']['clip']}, INT8 Decoder {RP5_DEC['int8']['clip']}"])
    prow = [[esc(QUALITY_LABELS[k]), num(qv[k].get("psnr")), num(qv[k].get("ssim"), "{:.3f}"),
             num(qv[k].get("lpips"), "{:.3f}"), num(qv[k].get("clip"), "{:.2f}")] for k in QUALITY_LABELS if k in qv]
    return (QUALITY_TEXT()
            + table(["결과", "PSNR dB", "SSIM", "LPIPS", "CLIP"], rows)
            + figure(charts, "quality", "그림 5. 정밀도별 LPIPS (PC FP32 이미지 기준, 24 프롬프트 × 2 seed). PC 변형은 "
                     "이름에 적은 부분만 바꾸고 나머지는 FP32다. 파란 막대가 E850에서 생성한 이미지")
            + "<h3>PC에서 바꾼 부분별 영향 (PC 생성, 참고용)</h3>"
            + table(["변형", "PSNR dB", "SSIM", "LPIPS", "CLIP"], prow) + compare_grid())


def QUALITY_TEXT() -> str:
    qm = quality_main.get("variants", {})
    n, pn, i8, it = (qm.get(k, {}) for k in ("e850-ncnn", "pc-ncnn", "e850-int8", "e850-int8-te32"))
    if "lpips" not in n:
        return ""
    return p("기준 이미지는 Mac에서 FP32로 만든 48장이다(24개 프롬프트 × seed 2개). E850에서 같은 프롬프트와 seed로 "
             "만든 이미지를 이 기준과 비교했다. PSNR·SSIM·LPIPS는 기준과 얼마나 같은지를, CLIP은 그림이 프롬프트와 "
             f"얼마나 맞는지를 잰다. 점수 계산만 Mac에서 했고, 이미지는 모두 E850에서 만들었다.",
             f"NCNN FP16이 FP32에 가장 가깝다. PSNR {num(n.get('psnr'))} dB, SSIM {num(n.get('ssim'), '{:.3f}')}, LPIPS "
             f"{num(n.get('lpips'), '{:.3f}')}이고, CLIP은 {num(n.get('clip'), '{:.2f}')}로 FP32 기준 "
             f"{num(qm.get('ref', {}).get('clip'), '{:.2f}')}와 거의 같다. Mac에서 같은 NCNN 모델로 만든 이미지(PSNR "
             f"{num(pn.get('psnr'))} dB, LPIPS {num(pn.get('lpips'), '{:.3f}')})와도 차이가 작다. 그래서 E850은 Mac과 같은 계산을 한다고 본다.",
             f"ONNX Runtime INT8은 그림의 구도부터 바뀐다. PSNR {num(i8.get('psnr'))}~{num(it.get('psnr'))} dB, LPIPS "
             f"{num(it.get('lpips'), '{:.3f}')}~{num(i8.get('lpips'), '{:.3f}')}다. text encoder를 FP32로 두면 조금 낫다. "
             f"그래도 CLIP은 {num(i8.get('clip'), '{:.2f}')}~{num(it.get('clip'), '{:.2f}')}로 크게 떨어지지 않는다. 즉 INT8 그림은 "
             "FP32와 다르지만 여전히 프롬프트에 맞는다. CLIP 점수는 구성끼리 0.4 이내라 품질 차이를 가르기에는 둔하다.",
             "E850의 동적 INT8 text encoder 결과는 PC의 같은 구성보다 기준에서 더 멀다. 두 CPU의 INT8 커널이 "
             "다르기 때문으로 보지만, 원인은 확인하지 못했다(가설). RP5 이미지는 원본 저장소에 없어 비교하지 못했다(미측정).")


def compare_grid() -> str:
    cols = [("PC FP32", R / "eval" / "fp32"), ("PC INT8", R / "eval" / "pc-int8-te32"),
            ("E850 INT8 (TE 동적)", R / "eval" / "e850-int8"), ("E850 INT8 (TE FP32)", R / "eval" / "e850-int8-te32"),
            ("E850 NCNN FP16", R / "eval" / "e850-ncnn")]
    cols = [(n, d) for n, d in cols if d.exists()]
    prompts = (ROOT / "prompts" / "eval.txt").read_text(encoding="utf-8").splitlines()
    prompts = [x for x in prompts if x.strip() and not x.startswith("#")]
    rows = []
    for i in (0, 5, 11, 17):
        cells = []
        for n, d in cols:
            f = d / f"{i:04d}_0.png"
            cells.append(f'<img src="{img_uri(f, 256, 80)}" alt="{esc(n)}">' if f.exists() else f'<div class="miss">{MISSING}</div>')
        rows.append(f'<div class="grow"><p class="pr">{esc(prompts[i] if i < len(prompts) else "")}</p>'
                    f'<div class="gcells">{"".join(cells)}</div></div>')
    head = "".join(f"<span>{esc(n)}</span>" for n, _ in cols)
    return f'<h3>같은 프롬프트, 같은 seed</h3><div class="gh">{head}</div>{"".join(rows)}'


def s_thermal(charts) -> str:
    rows = [[r["threads"], num(r.get("temp_start_c"), "{:.0f}"), num(r.get("temp_max_c"), "{:.0f}"),
             num(r.get("unet_freq_eff_mhz"), "{:.0f}"), num(r.get("unet_policy0_min_mhz"), "{:.0f}"),
             num(r.get("unet_policy4_min_mhz"), "{:.0f}"), num(r.get("cool_max"), "{:.0f}")] for r in thread_rows]
    return (THERMAL_TEXT() + figure(charts, "temp", "그림 3. 스레드 수와 CPU 최고 온도")
            + table(["스레드", "시작 °C", "최고 °C", "UNet 중 작업 MHz", "CPU0-3 최저 MHz", "CPU4-7 최저 MHz",
                     "냉각 단계 최대"], rows)
            + p("작업 MHz는 각 코어의 사용률로 가중한 클러스터 주파수다. 쉬는 클러스터는 최저 단계(546 MHz)에 머물러 "
                "단순 평균을 끌어내리므로 이렇게 계산했다. 냉각 단계는 thermal-cpufreq 장치의 상태(0 = 제한 없음)다.")
            + p("<b>소비전력: 미측정.</b> 10번 보드에는 전류·전력 센서(hwmon, 전력계 IC)가 없고, 입력 전원(12 V)에 "
                "외부 전력계를 달지 않았다. 커널 EMS의 에너지 표는 모델 추정값이라 측정값으로 쓰지 않았다. "
                "이미지 한 장당 에너지(J)는 외부 전력계로 다시 재야 한다."))


def THERMAL_TEXT() -> str:
    t = {r["threads"]: r for r in thread_rows}
    if not (4 in t and 8 in t):
        return ""
    return p(f"ORT INT8을 쉬지 않고 돌리면 4스레드에서 최고 {num(t[4].get('temp_max_c'), '{:.0f}')} °C, 8스레드에서 "
             f"{num(t[8].get('temp_max_c'), '{:.0f}')} °C까지 올라가 커널이 클럭을 낮춘다(냉각 단계 최대 "
             f"{num(t[4].get('cool_max'), '{:.0f}')}, {num(t[8].get('cool_max'), '{:.0f}')}). 트립 온도는 76, 81, 86, 91 °C다. "
             "팬이나 방열판 상태는 기록하지 않았다.",
             "NCNN FP16 8코어는 열보다 전원이 먼저 한계였다. 보드가 처음 멈추기 직전의 온도는 87/88 °C로 91 °C 트립 "
             "아래였다. 두 번째 멈춤은 70 °C 안팎에서 났다. CPU 상한 1456 MHz, 메모리 1539 MHz, 이미지 사이 20초 휴식으로 "
             "돌린 최적 설정은 49→61 °C에 머물렀다.",
             "<b>CPU 전원 레일.</b> PMIC S2MPU12의 BUCK1이 8코어 전체의 전원(`vdd_cpu`)이다. 전압은 2002 MHz 1.0875 V, "
             "1586 MHz 0.906 V, 1456 MHz 0.856 V, 1300 MHz 0.806 V였다. 전류는 직접 읽을 수 없고, PMIC의 과전류 경고(OI)와 "
             "보호(OCP) 인터럽트 횟수만 볼 수 있다. 이 횟수를 측정마다 기록해 표에 넣었다. 자세한 사건 기록은 "
             "docs/E850_SYSTEM_INFO.md 3.2절에 있다.")


def s_bottleneck() -> str:
    out = [BOTTLENECK_TEXT()]
    for tag, lab in (("e850_E01_mixed_xup2sc", "E01 mixed INT8"), ("e850_E02_full", "E02 full INT8"),
                     ("e850_E05_te_fp16", "E05 TE FP16"), ("e850_E05_te_int4", "E05 TE INT4"), ("e850_E06_vae_fp16", "E06 VAE FP16"),
                     ("e850_E07_vae_int8", "E07 VAE INT8")):
        k = kernels.get(tag)
        if not k:
            out.append(p(f"{esc(lab)}: 프로파일 {MISSING}."))
            continue
        rows = []
        for stage, s in k.items():
            sh = s["share"]
            top = ", ".join(f"{esc(o['op'])}({esc(o['dtype'])}) {o['ms']:.0f} ms" for o in s["ops"][:3])
            rows.append([esc(stage), f"{s['total_ms']:.0f}", *(f"{sh.get(c, 0):.0%}" for c in
                                                                ("int8", "int4w", "q/dq", "fp32", "fp16", "cast", "other")), top])
        out.append(f"<h3>{esc(lab)}</h3>" + table(["단계", "커널 합 ms", "INT8", "INT4 가중치", "Q/DQ", "FP32", "FP16", "Cast",
                                                   "기타", "가장 오래 걸린 연산"], rows))
    return "".join(out)


def BOTTLENECK_TEXT() -> str:
    def stage(tag, st):
        return (kernels.get(tag) or {}).get(st) or {}
    u, v = stage("e850_E01_mixed_xup2sc", "unet"), stage("e850_E01_mixed_xup2sc", "vae_decoder")
    t8, tf, t4 = (stage("e850_E01_mixed_xup2sc", "text_encoder"), stage("e850_E05_te_fp16", "text_encoder"),
                  stage("e850_E05_te_int4", "text_encoder"))
    v16, v8 = stage("e850_E06_vae_fp16", "vae_decoder"), stage("e850_E07_vae_int8", "vae_decoder")
    n8, nw = exp.get("ncnn_t8"), exp.get("ncnn_nowino_t8")
    if not (u and v and n8 and nw):
        return ""
    ms = lambda d: num(d.get("total_ms"), "{:.0f}", " ms")
    conv = next((o["ms"] for o in u["ops"] if o["op"] == "QLinearConv"), None)
    gm = lambda key, sec: num(ratio(MACS.get(key, {}).get("total_gmac"), sec), "{:.1f}")
    return p(f"ONNX Runtime의 연산자별 프로파일(--profile, 8스레드, 3회)을 보면, 원본 구성에서 시간이 가장 많이 드는 곳은 "
             f"UNet({ms(u)})이고 그다음이 VAE decoder({ms(v)})다. UNet에서는 INT8 합성곱(QLinearConv) 하나가 "
             f"{num(conv, '{:.0f}', ' ms')}로 UNet의 {num(ratio(conv, u.get('total_ms')), '{:.0%}')}를 차지한다. UNet 커널 시간의 "
             f"{num(u['share'].get('int8'), '{:.0%}')}가 INT8 커널이므로, 양자화는 의도대로 정수 커널로 돌았다. 다만 A55에는 dot "
             f"product 명령이 없어 {INT8_VS_FP32()}. 그래서 INT8 UNet이 FP32보다 빠른 것은 곱셈 명령 덕이 아니다. 데이터 양이 "
             "4분의 1로 준 덕으로 보지만 따로 재지는 않았다(가설).",
             f"VAE decoder는 FP32 그대로 {ms(v)}다. ORT FP16으로 바꾸면 {ms(v16)}, INT8로 바꾸면 {ms(v8)}로 준다. "
             f"text encoder는 동적 INT8 {ms(t8)}, INT4 가중치 {ms(t4)}, FP16 {ms(tf)} 순으로 빠르다. ORT의 FP16 "
             "행렬곱(Gemm float16)은 이 코어에서 동적 INT8보다 4배 넘게 느리다. 따라서 'FP16이면 빠르다'는 ORT에는 맞지 않는다.",
             f"NCNN FP16은 같은 UNet을 {num(n8['unet_s_median'])} s, TAESD decoder를 {num(n8['vae_s_median'])} s에 끝낸다. "
             f"Winograd를 끄면 각각 {num(nw['unet_s_median'])} s, {num(nw['vae_s_median'])} s다. FP16 산술과 Winograd 합성곱(곱셈 "
             "수를 줄이는 3×3 합성곱 알고리즘)이 함께 이득을 낸다. 직접 합성곱 기준 연산량으로 나눈 실효 처리량은 "
             f"UNet {gm('unet', n8['unet_s_median'])}, TAESD {gm('vae_decoder', n8['vae_s_median'])}, text encoder "
             f"{gm('text_encoder', n8['text_s_median'])} GMAC/s다. text encoder가 가장 비효율적이다. NCNN의 층별 시간은 "
             "재지 않았다(미측정). RP5와의 남은 차이는 거의 UNet에서 난다(4.26 s 대 2.27 s).")


def t2i_gallery() -> str:
    items = []
    for f in sorted(glob.glob(str(R / "images" / "t2i_*.png"))):
        f = Path(f)
        txt = f.with_suffix(".txt")
        meta = txt.read_text(encoding="utf-8").strip().replace("\n", " · ") if txt.exists() else ""
        log = f.with_suffix(".log")  # "[seed 0] text 0.75s | unet ... | peak RSS 1802 MB -> path"
        t = re.search(r"\] (text .*?) ->", log.read_text(encoding="utf-8")) if log.exists() else None
        meta += f" · {t.group(1)}" if t else ""
        items.append(f'<figure class="shot"><img src="{img_uri(f, 512, 88)}" alt="E850 생성 이미지">'
                     f"<figcaption>{esc(meta)}</figcaption></figure>")
    return '<div class="gallery">' + "".join(items) + "</div>" if items else p(f"생성 이미지 {MISSING}.")


T2I_NOTE = p("2026-12-13 07:10 UTC의 세 장은 CPU 1456 MHz, 메모리 1539 MHz에서 <code>run_text2image.sh</code>로 1장씩 "
             "만든 것이다(워밍업 없음). NCNN 8스레드가 8.49 s로 같은 조건의 벤치마크(5.98 s)보다 느렸다. 보드의 ssh "
             "로그인과 서비스는 systemd 설정으로 CPU 0~6에 묶여 있는데, 이 스크립트는 벤치마크와 달리 "
             "<code>taskset -c 0-7</code>을 하지 않아 8스레드가 7코어에서 돌았다. 텍스트·VAE 시간이 4스레드 벤치마크와 "
             "거의 같은 것도 이와 맞는다. 원인은 이렇게 보지만 다시 재서 확인하지는 않았다(가설). 스크립트는 그 뒤 CPU 0~7에서 "
             "돌도록 고쳤다. ORT 4스레드(23.54 s)도 같은 상한에서 1회만 잰 값이라 상한 없이 잰 기준값(19.82 s)과 바로 "
             "비교하지 않는다.")


# ---------------------------------------------------------------- narrative (numbers always read from the data)
MACS = jload("model_macs.json") or {}


def ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def summary_block(e) -> str:
    qm = quality_main.get("variants", {})
    q = qm.get("e850-ncnn") or {}
    figs = [(num(e and e["infer_s_median"], "{:.2f}", " s"),
             "E850 최적 설정 이미지 1장 (로딩 제외, 중앙값)" if e is opt else "E850 이미지 1장"),
            (num(ratio(e and e["infer_s_median"], RP5_REPORTED["infer_s"]), "{:.2f}", "배"),
             "RP5 최초 보고값 4.75 s 대비 (1보다 크면 느림)"),
            (num(e and e["peak_rss_mb"], "{:.0f}", " MB"), "최대 메모리 (peak RSS)"),
            (num(q.get("clip"), "{:.2f}"), "CLIP (E850 최적 설정, PC FP32 34.00)")]
    tiles = "".join(f'<div class="ro"><strong>{v}</strong><span>{esc(t)}</span></div>' for v, t in figs)
    return f'<div class="concl">{SUMMARY_TEXT(e)}</div><div class="readout">{tiles}</div>'


def SUMMARY_TEXT(e) -> str:
    if not e:
        return p("측정 결과 미측정.")
    t8 = best or next((r for r in thread_rows if r["threads"] == 8), None)  # the 30-run result when there is one
    q = quality_main.get("variants", {})
    n, i8 = q.get("e850-ncnn", {}), q.get("e850-int8-te32", {})
    rp = RP5_REPORTED
    if e is not opt:  # no NCNN result: the ORT-only summary
        return p(f"Exynos 850(Cortex-A55 × 8)의 CPU만으로 SDXS-512가 512×512 이미지를 만든다. 로딩을 뺀 한 장이 "
                 f"{num(e['infer_s_median'], '{:.1f}')} s로 Raspberry Pi 5 보고값(4.75 s)보다 느리다.")
    return p(f"Exynos 850(Cortex-A55 × 8)의 CPU만으로 SDXS-512가 512×512 이미지를 만든다. 가장 빠른 구성은 NCNN FP16"
             f"(Winograd 합성곱) 8스레드다. CPU 상한 1456 MHz, 메모리 클럭 1539 MHz 고정에서 로딩을 뺀 한 장이 "
             f"{num(e['infer_s_median'])} s다(text {num(e['text_s_median'])} + UNet {num(e['unet_s_median'])} + VAE "
             f"{num(e['vae_s_median'])} s). Raspberry Pi 5 최초 보고값(FP32 Decoder) {num(rp['infer_s'])} s보다 "
             f"{num(ratio(e['infer_s_median'], rp['infer_s']), '{:.2f}')}배 느리다. 단계별로 보면 VAE는 E850이 더 빠르고"
             f"({num(e['vae_s_median'])} 대 {num(rp['vae_s'])} s), 차이는 UNet({num(e['unet_s_median'])} 대 {num(rp['unet_s'])} s)에서 난다.",
             f"원본과 같은 ONNX Runtime INT8 구성은 8스레드에서 {num(t8 and t8['infer_s_median'])} s였다. A55에는 dot product "
             f"명령이 없어 {INT8_VS_FP32()}. 그래서 정수 양자화보다 FP16 산술과 Winograd를 쓰는 "
             f"NCNN이 {num(ratio(t8 and t8['infer_s_median'], e['infer_s_median']), '{:.1f}')}배 빨랐다. 품질도 NCNN FP16이 FP32에 "
             f"가장 가깝다(LPIPS {num(n.get('lpips'), '{:.3f}')}, ORT INT8은 {num(i8.get('lpips'), '{:.3f}')}). 대가는 메모리다. "
             f"peak가 {num(e['peak_rss_mb'], '{:.0f}')} MB로 RP5의 707 MB보다 크다.",
             "클럭을 더 올리면 8코어 SIMD 부하에서 CPU 전원 레일(PMIC BUCK1)의 과전류 보호가 걸려 보드가 두 번 멈췄다. "
             "그래서 이 보드의 성능 상한은 열이 아니라 전원이 정한다.",
             f"RP5는 2026-12-14에 Decoder를 INT8로 바꿔 {RP5_LATEST['infer_s']} s를 보고했다(Decoder "
             f"{RP5_DEC['fp32']['vae_s']} → {RP5_DEC['int8']['vae_s']} s). E850 최적은 이보다 "
             f"{num(ratio(e['infer_s_median'], RP5_LATEST['infer_s']))}배 느리다. 같은 INT8 Decoder가 E850 4스레드에서는 "
             f"FP32보다 {num(_dec_gain())}배만 빨라졌다. A76에는 있고 A55에는 없는 INT8 내적 명령(sdot) 때문으로 본다(14장).")


def _dec_gain():
    a, b = bench.get("e850_dec_fp32_t4_c1456_m1539"), bench.get("e850_dec_int8_t4_c1456_m1539")
    return ratio(a and a["vae_s_median"], b and b["vae_s_median"])


def s_purpose(_c) -> str:
    return (p("이 연구는 2020년대 보급형 스마트폰용 SoC인 Samsung Exynos 850에서 text-to-image 확산 모델을 "
              "GPU나 NPU 없이 CPU만으로 실행하고, 그 성능을 실측으로 정리한다. 출발점은 Raspberry Pi 5(2 GB)에서 "
              "SDXS-512를 INT8로 양자화해 돌린 원본 프로젝트(ehky123/rp5-diffusion-quant)이며, 같은 코드와 같은 모델 "
              "구성을 WinLink E850-96 보드(10번 보드)로 옮겼다.")
            + "<h3>연구 질문</h3>"
            + ul(["E850에서 SDXS-512가 실제로 이미지를 만드는가, 한 장에 몇 초와 몇 MB가 드는가",
                  "순차 실행(in-order) 코어 8개, 클러스터 2개 구조에서 스레드 수에 따라 속도가 어떻게 늘어나는가",
                  "UNet·text encoder·VAE 각각의 정밀도(FP32, FP16, INT8)와 ORT 메모리 설정이 속도, 메모리, 품질에 주는 영향",
                  "같은 모델이 Raspberry Pi 5보다 느린 원인이 무엇이며, AI 반도체 설계에 어떤 시사점이 있는가"])
            + p("측정은 모두 10번 보드에서 했고, 측정하지 않은 값은 <b>미측정</b>으로 적었다. Raspberry Pi 5 값은 원본 "
                "프로젝트의 보고값이며 이 연구에서 재현하지 않았다."))


def s_prior(_c) -> str:
    rows = [["ehky123/rp5-diffusion-quant (원본)", "SDXS-512, ORT CPU, mixed INT8 UNet + 동적 INT8 text encoder",
             "Pi 5 2 GB, 4스레드: 4.75 s, peak 707 MB (보고값). FP32는 메모리 부족으로 실행 불가",
             "이 연구의 기준. 같은 모델 파일 구성을 E850에서 실측했다"],
            ["SDXS (Song et al., 2024, arXiv:2403.16627)", "지식 증류로 줄인 UNet + Tiny AutoEncoder, 1-step 생성",
             "GPU 기준 실시간 생성 보고", "모델 구조의 출처 (5장)"],
            ["Veizik edge (veizik.com/edge)", "SDXS-512 등 경량 모델의 엣지 기기 실행 소개",
             "Pi 5 8 GB에서 2.28 s(2.4 GHz)·2.9 s(1.8 GHz), peak 1.14 GB (업체 자체 보고, 미리보기 단계)",
             "보드·메모리·런타임 조건이 달라 같은 기준으로 비교하지 않는다"],
            ["OnnxStream (vitoplantamura)", "C++ 추론 엔진, 가중치를 흘려 읽어 메모리를 크게 줄임(XNNPACK)",
             "ORT보다 메모리 최대 55배 적음, 지연은 50–200% 늘어남(저자 보고). SD 1.5를 Pi Zero 2에서 약 1.5시간",
             "메모리가 극히 작은 기기의 대안. E850에서는 실행하지 않았다(미측정)"],
            ["Q-Diffusion (Li et al., ICCV 2023)", "확산 모델 후처리 양자화: timestep 인지 calibration, shortcut 분할",
             "W4A8 등 저비트 품질 보고 (시뮬레이션 양자화)",
             "원본의 split shortcut 문제와 해법이 같다. 원본의 INT4도 시뮬레이션이다"]]
    return (table(["연구", "방법", "보고된 결과", "이 연구와의 관계"], rows, "stack")
            + p("선행연구의 수치는 기기, 메모리, 클럭, 런타임, 측정 방식이 서로 다르다. 이 보고서는 그 값을 참고로만 "
                "적고 E850 실측값과 같은 기준으로 단정하지 않는다. 출처 목록은 <code>docs/REFERENCES.md</code>에 있다."))


def s_rp5(c) -> str:
    rows = [["CPU 코어", "Cortex-A76 × 4, 비순차(out-of-order) 실행 (공개 사양)",
             "Cortex-A55 × 8, 순차(in-order) 실행, 클러스터 2개 (실측: MIDR 0xd05)"],
            ["최대 클럭", "2.4 GHz (공개 사양)", "2.002 GHz (cpufreq 실측)"],
            ["INT8 내적 명령 (sdot/udot)", "있음 (Arm A76 문서, Pi에서 확인 안 함)", "없음 (실행 시험 SIGILL)"],
            ["FP16 산술", "있음 (A76 문서)", "있음 (실행 확인)"],
            ["캐시", "코어당 L2 512 KB, 공유 L3 2 MB (공개 사양)", MISSING + " (sysfs에 캐시 정보 없음)"],
            ["메모리", "2 GB LPDDR4X-4267 (원본 보드, 공개 사양)", "3.5 GiB (MemTotal 3559 MiB 실측), MIF 1539 MHz"],
            ["가용 메모리 / swap", "원본 README: FP32 실행 시 약 1.7 GB 여유", "측정 전 MemAvailable 약 2.9 GB, zram 1.7 GiB"],
            ["열 설계", "원본 README: 칩이 80 °C를 넘어 값이 잠정적", "4스레드 연속 부하에서 85–88 °C, 클럭 제한 (12장)"]]
    e = opt or best or base
    gap = ""
    if e:
        r = [ratio(e[f"{k}_median"], RP5_REPORTED[k]) for k in ("text_s", "unet_s", "vae_s", "infer_s")]
        gap = p(f"{OPT_NAME if e is opt else 'E850'}은 RP5 보고값보다 text encoder {num(r[0], '{:.1f}')}배, UNet "
                f"{num(r[1], '{:.1f}')}배, VAE {num(r[2], '{:.1f}')}배, 합계 {num(r[3], '{:.1f}')}배 느리다. "
                + RP5_GAP_TEXT())
    return (table(["항목", "Raspberry Pi 5 (원본 보고 환경)", "Exynos 850 (10번 보드)"], rows, "stack")
            + figure(c, "rp5", "그림 7. RP5 보고값과 E850 실측값 (서로 다른 사람이 다른 날 잰 값)") + gap)


def RP5_GAP_TEXT() -> str:
    if not opt:
        return ""
    return (f"VAE decoder는 RP5 최초 보고값(FP32 Decoder {RP5_REPORTED['vae_s']} s)보다 E850이 빠르다. 64채널 3×3 합성곱이 "
            "대부분이라 NCNN의 FP16 Winograd 합성곱이 잘 맞는다. 다만 RP5가 2026-12-14에 보고한 INT8 Decoder"
            f"({RP5_LATEST['vae_s']} s)보다는 느리다(14장). "
            "차이는 대부분 UNet에서 온다. RP5의 Cortex-A76은 비순차 실행 코어이고, INT8 내적 명령으로 INT8 UNet을 "
            "돌린다. E850은 순차 실행 A55 코어를 전원 한계 때문에 1456 MHz로 묶어 FP16으로 돌린다. text encoder는 "
            "작아서(6.65 GMAC) 8스레드로 나눠도 이득이 적다.")


def s_model(_c) -> str:
    mc = MACS
    g = lambda k, f: num(mc.get(k, {}).get(f), "{:.1f}")  # noqa: E731
    rows = [["text encoder", "CLIP ViT-L/14 텍스트 부분, 12층 Transformer, 77토큰 × 768", g("text_encoder", "params_m") + " M",
             g("text_encoder", "total_gmac"), "1회"],
            ["UNet", "SD 1.5 계열 UNet을 증류·축소 (SDXS-512), 입력 잠재 4×64×64", g("unet", "params_m") + " M",
             g("unet", "total_gmac"), "1회 (1 step, guidance 0)"],
            ["VAE decoder", "Tiny AutoEncoder(TAESD) decoder, 잠재 → 512×512×3", g("vae_decoder", "params_m") + " M",
             g("vae_decoder", "total_gmac"), "1회"]]
    return (p("SDXS-512-DreamShaper(IDKiro, OpenRAIL++)는 프롬프트를 text encoder로 바꾸고, UNet이 노이즈를 한 번에 "
              "잠재 이미지로 바꾸며, 작은 VAE decoder가 512×512 RGB로 펼친다. 반복이 1회이고 classifier-free guidance를 "
              "쓰지 않으므로 UNet은 한 번만 실행된다.")
            + table(["구성", "구조", "파라미터", "연산량 (GMAC)", "실행 횟수"], rows)
            + p("파라미터와 연산량은 ONNX 그래프에서 직접 셌다(<code>e850/model_macs.py</code>, Conv·MatMul·Gemm만 "
                f"포함). UNet 연산 중 가중치가 없는 attention 행렬곱은 {num(mc.get('unet', {}).get('matmul_weightfree_gmac'), '{:.1f}')} "
                "GMAC이다. VAE decoder는 파라미터가 1.2 M뿐이지만 512×512 해상도에서 합성곱을 하므로 연산량이 "
                f"{num(mc.get('vae_decoder', {}).get('total_gmac'), '{:.0f}')} GMAC으로 크다. 그래서 VAE가 전체 시간의 큰 몫을 차지한다."))


def s_convert(_c) -> str:
    rows = [["UNet FP32", "model.onnx", "1264.6", "ea35f6b3…7875", "원본 보고 1,265 MB와 같음"],
            ["UNet mixed INT8 (기준)", "model.int8-mixed-xup2sc.onnx", "351.6", "7e60c74d…3e5d",
             "정적 QDQ s8s8, 채널별 가중치. 139층 중 39층(연산의 3.9%)과 up_blocks.2 shortcut 2개는 FP32"],
            ["UNet full INT8", "model.int8-full.onnx", "318.2", "", "모든 Conv/MatMul INT8"],
            ["UNet split", "model.int8-*-split.onnx", "318.2 / 350.1", "", "shortcut을 두 입력으로 나눠 각자 scale"],
            ["text encoder FP32", "model.onnx", "493.6", "f19a2c72…c509", ""],
            ["text encoder 동적 INT8", "model.dyn-int8.onnx", "237.9", "4717c1a1…de13", "활성값은 실행 중 u8, 가중치 s8"],
            ["text encoder FP16", "model.fp16.onnx", "247", "", "입출력은 FP32로 유지(keep_io_types)"],
            ["VAE decoder FP32", "model.onnx", "5.1", "c4c5ae6b…585c", "Tiny AutoEncoder"],
            ["VAE decoder FP16 / INT8", "model.fp16.onnx / model.int8-full.onnx", "2.6 / 1.3", "",
             "INT8은 VAE 입력 잠재 24개로 따로 calibration (MinMax)"]]
    return (p("변환과 양자화는 Mac(Apple M6, ORT 1.32.0, torch 2.15)에서 원본 스크립트 그대로 했다. "
              "<code>01_export_onnx.py</code>로 ONNX를 만들고, <code>02_collect_calib.py</code>가 32개 프롬프트로 "
              "calibration 입력을 모으며, <code>03_quantize.py</code>가 정적 QDQ(UNet, VAE) 또는 동적(text encoder) "
              "양자화를 한다. FP16 판은 <code>e850/make_fp16.py</code>(onnxconverter-common)로 만들었다.")
            + table(["모델", "파일", "MB", "SHA256", "비고"], rows)
            + p("<b>INT4</b>: 원본의 <code>--weight-bits 4</code>는 가중치를 4비트 격자에 맞춘 뒤 INT8로 저장·실행하는 "
                "시뮬레이션이다. 파일 크기와 속도는 INT8과 같고 품질 영향만 본다. ORT CPU에는 합성곱용 INT4 커널이 없어 "
                "<b>실제 INT4 연산은 E850에서 실행하지 않았다(미측정)</b>. <b>FP16</b>은 저장 형식과 실제 연산을 구분해 "
                "13장의 커널 프로파일로 확인했다.")
            + p("모델 파일은 GitHub에 올리지 않았다. 해시 전체는 <code>results/e850/metrics/model_sha256_mac.txt</code>에 "
                "있고, 보드에 보낸 파일의 sha256sum이 모두 같았다."))


def s_port(_c) -> str:
    steps = [("Fork와 코드 분석", "원본을 philipdekim-OnD01/e850-diffusion-quant로 fork(기준 커밋 e5ff209). 원본 저장소에는 "
              "push하지 않는다(upstream push URL을 막아 둠). 원본에 LICENSE가 없어 재배포 조건은 원작자 확인이 필요하다"),
             ("하드웨어 확인", "CPU, 명령어 확장, 메모리, 온도, GPU/NPU를 실측해 <code>docs/E850_SYSTEM_INFO.md</code>에 기록"),
             ("실행 환경", "보드 사용자 홈의 venv(~/venvs/e850-sdxs)에 onnxruntime 1.32.0 등 설치. 시스템 패키지, 커널, "
              "부트로더, Device Tree, DVS 카메라 드라이버는 바꾸지 않았다"),
             ("모델 배포", "<code>e850/deploy.sh</code>가 코드와 필요한 모델만 ssh+tar로 보낸다(크기가 같으면 건너뜀)"),
             ("첫 이미지", "4스레드에서 21.2 s(카메라 미리보기가 돌던 상태). 이미지가 Mac 결과와 달라 모듈별 비교로 원인을 찾았다(13장)")]
    changes = [["rp5diff/sysmon.py (원본 수정)", "온도를 thermal zone 중 CPU 센서 최댓값으로, Pi의 vcgencmd 대신 "
                "thermal-cpufreq 냉각 장치 상태로 스로틀링을 판정"],
               ["06_benchmark.py (원본 수정, 2줄)", "회차별 단계 경계 시각(marks)과 wall-clock 기준점을 저장해 모니터 기록과 맞춤"],
               ["e850/ (새 코드)", "setup, deploy, 실행·측정 스크립트, 모니터, 분석, 커널 검사, 보고서 생성"],
               ["docs/E850_*.md, RP5_VS_E850.md, REFERENCES.md (새 문서)", "포팅 가이드, 시스템 정보, 벤치마크, 최적화, 비교"]]
    return ("<ol class='steps'>" + "".join(f"<li><b>{esc(a)}</b> {b}</li>" for a, b in steps) + "</ol>"
            + "<h3>E850에서 생성한 이미지</h3>" + t2i_gallery() + T2I_NOTE
            + table(["파일", "바꾼 내용"], changes, "stack")
            + p("<b>측정 중 발견한 보드 설정</b>: 10번 보드에는 입력이 10분 없으면 CPU 최대 클럭을 546 MHz로 묶는 절전 "
                "서비스(e850-sleep)가 동작하고 있었다. 첫 측정 세션이 이 상태에서 시작돼 UNet 워밍업이 35 s 걸렸고, 그 "
                "결과는 모두 버렸다. 사용자가 서비스를 멈춘 뒤 다시 쟀고, 측정 스크립트는 클럭 상한이 최대치가 아니면 "
                "멈추도록 고쳤다. 5MP 카메라 미리보기 서비스는 사용자 승인을 받아 측정 동안만 멈췄다가 다시 켰다.")
            + "<h3>재현</h3><pre><code>bash e850/setup.sh\n"
              "bash e850/run_text2image.sh \"A futuristic semiconductor fabrication factory in Seoul\"\n"
              "bash e850/run_benchmark.sh</code></pre>"
            + p("초보자용 설명은 <code>e850/README.md</code>, 코드 작성에 쓴 AI 도구(Claude Code, Claude Opus 5.5)와 "
                "원본·수정·신규 파일 구분은 <code>docs/E850_PORTING_GUIDE.md</code> 6장에 있다."))


def s_design(_c) -> str:
    rows = [["기준 설정", "UNet mixed INT8(xup2sc) + text encoder 동적 INT8 + VAE FP32, <code>--low-mem --no-arena</code>, "
             "seed 0, 프롬프트 고정, 512×512, 1 step"],
            ["스레드 실험", "ORT intra-op 스레드 1/2/4/6/8, 워밍업 1회 + 10회. <code>taskset -c 0-7</code>로 8코어 모두 허용"],
            ["최적 설정 (E10)", "스레드 실험에서 로딩 제외 중앙값이 가장 짧은 스레드 수로 30회"],
            ["양자화·메모리 (E00–E09)", "최적 스레드 수로 워밍업 1회 + 3회. FP32 전체(E00)는 메모리 상한(2.4 GB + swap 1 GB)을 건 "
             "systemd scope 안에서만 실행"],
            ["열 조건", "설정마다 CPU 온도가 62 °C 아래로 내려갈 때까지(최대 10분) 기다린 뒤 시작. 실내 온도는 미측정"],
            ["배경 부하", "카메라 미리보기와 절전 서비스 정지. 설정마다 상위 프로세스 목록을 저장(<code>*.background.txt</code>)"],
            ["품질", "원본의 평가 프롬프트 24개 × seed 2 = 48장. 기준은 PC FP32. PSNR, SSIM, LPIPS(AlexNet), "
             "CLIP 점수(openai/clip-vit-base-patch16). E850 이미지는 보드에서 만들어 Mac으로 가져와 채점"]]
    defs = [["로딩 제외 시간 (infer)", "text encoder + UNet + VAE 실행 시간의 합. 모델 로딩은 따로 잼"],
            ["로딩 포함 시간 (e2e)", "세션 생성(모델 로딩)부터 이미지까지"],
            ["peak RSS", "프로세스 상주 메모리의 최댓값(psutil)"],
            ["스레드와 사용 코어", "스레드는 ORT에 준 설정값. 사용 코어는 UNet 구간에서 (프로세스 CPU 시간 ÷ 경과 시간)의 평균, "
             "‘50% 넘은 CPU’는 그 구간에 사용률이 50%를 넘은 코어 수"],
            ["주파수, 온도, 스로틀링", "0.5 s마다 cpufreq, thermal zone, thermal-cpufreq 냉각 단계(0이면 제한 없음)를 기록"],
            ["통계", "평균, 중앙값, 표본 표준편차, P95(최근접 순위), 최소·최대. 워밍업 회차는 제외"]]
    return table(["항목", "내용"], rows, "stack") + "<h3>지표 정의</h3>" + table(["지표", "정의"], defs, "stack")


def s_perf(c) -> str:
    return (s_threads(c) + figure(c, "stages", "그림 6. text encoder / UNet / VAE decoder 단계별 시간 (중앙값). "
                                  "막대 끝 숫자는 세 단계의 합이다(RP5 보고 합계는 4.75 s)") + s_workloads(c))


def s_workloads(c) -> str:
    if not work:
        return ""
    rows = []
    for w in work:
        b = bench.get(w["json_tag"] or "", {})
        n = f"{w['n']}" if w["n"] else ("워밍업 1회" if w["warmup_only"] else "0")
        rows.append([esc(w["label"]), n, num(w["total"]), num(w["unet"]), num(w["vae"]), num(w["text"]),
                     num(b.get("unet_cores"), "{:.1f}"), num(b.get("unet_freq_eff_mhz"), "{:.0f}"),
                     num(b.get("temp_max_c"), "{:.0f}"),
                     MISSING if w["oi"] is None else f"{w['oi']} / {w['ocp']}" + (" (멈춘 실행은 미기록)" if w["pmic_partial"] else ""),
                     esc(w["status"])])
    return ("<h3>워크로드별 성능과 CPU 사용률</h3>" + WORKLOAD_TEXT()
            + figure(c, "work", "그림 9. 워크로드별 이미지 1장 시간 (로딩 제외 중앙값, 로그 눈금). 빗금 막대는 끝까지 "
                     "재지 못한 측정으로, 멈추거나 중단되기 전까지의 값이다. 주황 선은 RP5 보고값(4스레드)")
            + table(["워크로드", "측정 횟수", "합계 s", "UNet s", "VAE s", "text s", "UNet 중 사용 코어",
                     "UNet 중 작업 MHz", "최고 °C", "PMIC 경고/보호", "상태"], rows)
            + p("PMIC 경고/보호는 측정마다 `/proc/interrupts`의 `BUCK_OI_IRQ`/`BUCK_OCP_IRQ` 증가분이다. 이 기록을 "
                "시작하기 전의 측정(ORT 스레드 실험, NCNN 첫 측정)은 미측정으로 둔다. ORT 8스레드 동안의 값은 커널 "
                "로그에서 따로 셌다(3.2절이 아니라 docs/E850_SYSTEM_INFO.md 3.2절: OI 804, OCP 14).")
            + figure(c, "cpu", "그림 10. 코어별 CPU 사용률. 각 워크로드의 중앙값 실행 1회에서 text encoder, UNet, "
                     "VAE decoder의 계산 구간만 이어 붙였다(--low-mem의 모델 로딩은 뺐다, 지연 시간과 같은 기준). "
                     "모니터 표본 간격이 약 0.25 s라 짧은 단계는 칸이 거칠다. 평균 코어 수는 계산 구간의 시간 가중 "
                     "평균이고, 패널마다 시간 축이 다르다"))


def WORKLOAD_TEXT() -> str:
    o8 = next((r for r in thread_rows if r["threads"] == 8), None)
    if not (opt and o8):
        return ""
    w1742, w1586 = wk.get("NCNN FP16 8스레드 · 1742 MHz"), wk.get("NCNN FP16 8스레드 · 1586 MHz")
    a, b = wk.get("NCNN FP16 8스레드 · 1456 MHz"), opt_w
    return p(f"같은 8스레드라도 계산 방식에 따라 시간이 크게 다르다. ORT INT8은 {num(o8['infer_s_median'])} s, "
             f"NCNN FP16은 {num(opt['infer_s_median'])} s다(그림 9). 그림 10을 보면 ORT 8스레드가 코어를 더 꽉 쓴다"
             f"(UNet 중 {num(o8.get('unet_cores'), '{:.1f}')}코어, NCNN {num(opt.get('unet_cores'), '{:.1f}')}코어). "
             "그래도 NCNN이 빠른 것은 코어 하나가 하는 일이 다르기 때문이다. 이 A55에는 INT8 내적 명령이 없어서 "
             f"{INT8_VS_FP32()}. 반면 FP16 산술은 한 명령에 8개를 계산한다(FP32는 4개).",
             "8코어 FP16을 최고 클럭(2.0 GHz)으로 돌리면 보드가 버티지 못했다. 상한 없이는 PMIC가 CPU 전원 과전류 보호를 "
             "22초에 64회 내고 보드가 멈췄다. 1742 MHz 상한에서는 "
             + (f"{num(w1742['total'])} s까지 나왔지만 " if w1742 else "") + "과전류 보호가 1회 걸려 측정을 끊었다. "
             "1586 MHz에서는 경고 없이 "
             + (f"{num(w1586['total'])} s였지만 " if w1586 else "") + "쉬지 않고 4분을 돌린 뒤 보드가 멈췄다. 두 번 다 "
             "워치독이 리셋하지 못해 전원을 다시 넣어야 했다. 그래서 이후 측정은 첫 PMIC 경고에서 멈추고, 이미지 사이에 "
             "20초를 쉬고, CPU 상한을 낮은 쪽부터 올렸다.",
             "CPU 상한을 낮추면 메모리 컨트롤러 클럭도 함께 내려간다(1300 MHz 상한에서 1014 MHz, 상한 없이는 1539 MHz). "
             "그래서 1456 MHz 상한만 걸면 " + (f"{num(a['total'])} s" if a else "느리다")
             + "였다. 메모리 클럭은 CPU 전원과 다른 레일이라, 1539 MHz로 고정해도 CPU 전원 전류는 늘지 않는다. 고정하자 "
             f"{num(b['total'])} s가 되었고, PMIC 경고는 0회, 온도는 61 °C 이하였다. 이것이 이 보드에서 끝까지 안전하게 잰 "
             f"가장 빠른 설정이다. RP5 보고값 4.75 s보다 {num(ratio(opt['infer_s_median'], RP5_REPORTED['infer_s']), '{:.2f}')}배 "
             "느리다.")


def s_implications(_c) -> str:
    x = DECODER_XCMP()
    return (x + "<h3>설계에 주는 시사점</h3>" if x else "") + IMPLICATIONS_TEXT()


def peak_1t() -> dict:
    """Last 1-thread NEON peak line after the warm-up fix (microbench.txt), as MAC per cycle at 2002 MHz."""
    part = micro_txt.split("peak.c warms up")[-1] if "peak.c warms up" in micro_txt else ""
    m = re.findall(r"threads 1\s+fp32 fma ([\d.]+) GFLOP/s\s+int8 smull\+sadalp ([\d.]+) GOP/s\s+fp16 fma ([\d.]+)", part)
    if not m:
        return {}
    f32, i8, f16 = map(float, m[-1])
    return {"fp32": (f32, f32 / 2 / 2.002), "int8": (i8, i8 / 2 / 2.002), "fp16": (f16, f16 / 2 / 2.002)}


def INT8_VS_FP32() -> str:
    """The A55 has no dot product: its INT8 multiply-accumulate is slower than FP32 (1-thread microbench)."""
    pk = peak_1t()
    if not pk:
        return "INT8 곱셈-누산 명령이 FP32보다 빠르지 않다(마이크로벤치)"
    return (f"INT8 곱셈-누산 명령이 FP32보다 오히려 느리다(마이크로벤치, 코어 하나가 클럭당 {pk['int8'][1]:.1f}개 대 "
            f"{pk['fp32'][1]:.1f}개)")


def DECODER_XCMP() -> str:
    """RP5 (A76, sdot) vs E850 (A55, no sdot): the Pi's three ORT decoders on the E850, NCNN FP16, NEON peak rates."""
    g = MACS.get("vae_decoder", {}).get("total_gmac")
    t4 = {k: bench.get(f"e850_dec_{k}_t4_c1456_m1539") for k in RP5_DEC}
    t8 = {"fp32": exp.get("E01_mixed_xup2sc"), "fp16": exp.get("E06_vae_fp16"), "int8": exp.get("E07_vae_int8")}
    n4, n8 = bench.get("e850_ncnn_t4_c1456_m1539"), exp.get("ncnn_t8")
    if not (g and all(t4.values()) and all(t8.values()) and n4 and n8):
        return ""
    v = lambda r: r["vae_s_median"]
    mac = lambda sec, mhz: g / sec / (4 * mhz / 1000)  # MAC per core-cycle, 4 threads on both boards
    labels = {"fp32": "ORT FP32", "fp16": "ORT FP16", "int8": "ORT INT8 (김태경 최신)"}
    rows = [[labels[k], f"{num(RP5_DEC[k]['vae_s'])} s ({num(RP5_DEC['fp32']['vae_s'] / RP5_DEC[k]['vae_s'])}배)",
             num(RP5_DEC[k]["infer_s"]), f"{num(v(t4[k]))} s ({num(v(t4['fp32']) / v(t4[k]))}배)",
             num(t4[k]["infer_s_median"]), f"{num(v(t8[k]))} s ({num(v(t8['fp32']) / v(t8[k]))}배)",
             num(t8[k]["infer_s_median"])] for k in RP5_DEC]
    rows.append(["NCNN FP16 (Winograd)", MISSING, MISSING, f"{num(v(n4))} s", num(n4["infer_s_median"]),
                 f"{num(v(n8))} s", num(n8["infer_s_median"])])
    cyc = [[labels[k], num(mac(RP5_DEC[k]["vae_s"], RP5_MHZ), "{:.1f}"), num(mac(v(t4[k]), CAP_MHZ), "{:.1f}"),
            num(mac(RP5_DEC[k]["vae_s"], RP5_MHZ) / mac(v(t4[k]), CAP_MHZ), "{:.1f}", "배")] for k in RP5_DEC]
    cyc.append(["NCNN FP16 (Winograd, 유효값)", MISSING, num(mac(v(n4), CAP_MHZ), "{:.1f}"), MISSING])
    pk = peak_1t()
    prow = [[lab, num(pk[k][0], "{:.1f}"), num(pk[k][1], "{:.1f}"), MISSING] for k, lab in
            (("fp32", "FP32 fmla (.4s, 4개)"), ("int8", "INT8 smull + sadalp (8개, dot product 없이)"),
             ("fp16", "FP16 fmla (.8h, 8개)"))] if pk else []
    q, qd = quality_main.get("variants", {}), (jload("quality_dec_only.json") or {}).get("variants", {})
    qa, qb, qx = q.get("e850-int8-te32", {}), q.get("e850-int8dec-te32", {}), qd.get("e850-int8dec-te32", {})
    i4, f4 = v(t4["int8"]), v(t4["fp32"])
    return ("<h3>Decoder 정밀도 교차 비교: RP5(Cortex-A76)와 E850(Cortex-A55)</h3>"
            + p(f"김태경 학생은 2026-12-14에 RP5에서 Decoder만 바꿔 FP32 {RP5_DEC['fp32']['vae_s']} s, FP16 "
                f"{RP5_DEC['fp16']['vae_s']} s, INT8 {RP5_DEC['int8']['vae_s']} s를 보고했다(4스레드, 2.4 GHz, 원본 저장소 "
                "커밋 6297da9). 이미지 1장은 2.88 s가 되었다. INT8 Decoder는 이 연구의 E07과 같은 명령"
                "(<code>03_quantize.py --component vae_decoder --preset full</code>)으로 만든 파일이다. E850에서 같은 세 "
                "Decoder를 같은 UNet·텍스트 인코더와 같은 4스레드로 쟀다(CPU 1456 MHz, 메모리 1539 MHz, 워밍업 1회 + 3회 "
                "중앙값). 8스레드 값은 E01, E06, E07이다.")
            + table(["Decoder", "RP5 Decoder (배율)", "RP5 1장 s", "E850 4스레드 Decoder (배율)", "E850 4스레드 1장 s",
                     "E850 8스레드 Decoder (배율)", "E850 8스레드 1장 s"], rows)
            + p(f"RP5에서는 INT8 Decoder가 FP32보다 {num(RP5_DEC['fp32']['vae_s'] / RP5_DEC['int8']['vae_s'])}배, FP16보다 "
                f"{num(RP5_DEC['fp16']['vae_s'] / RP5_DEC['int8']['vae_s'])}배 빠르다. E850 4스레드에서는 INT8이 FP32보다 "
                f"{num(f4 / i4)}배, FP16보다 {num(v(t4['fp16']) / i4)}배 빠를 뿐이다. 같은 ONNX Runtime 안에서는 E850에서도 "
                "INT8이 가장 빠르지만, INT8과 FP16의 차이가 거의 없다. 이 보드에서 가장 빠른 Decoder는 다른 엔진의 FP16"
                f"(NCNN, Winograd)이다. 4스레드 {num(v(n4))} s로 ORT INT8보다 {num(i4 / v(n4))}배 빠르다.",
                "같은 4스레드에서 코어 하나가 한 클럭에 처리한 곱셈-누산 수로 바꾸면 아래와 같다(계산값: TAESD Decoder "
                f"{num(g, '{:.1f}')} GMAC ÷ 시간 ÷ 4코어 ÷ 클럭. 클럭은 RP5 2.4 GHz, E850 상한 1456 MHz로 놓았다).")
            + table(["Decoder", "RP5 A76", "E850 A55", "A76 ÷ A55"], cyc)
            + p(f"A76은 A55보다 FP32에서 {num(mac(RP5_DEC['fp32']['vae_s'], RP5_MHZ) / mac(f4, CAP_MHZ), '{:.1f}')}배, "
                f"INT8에서 {num(mac(RP5_DEC['int8']['vae_s'], RP5_MHZ) / mac(i4, CAP_MHZ), '{:.1f}')}배 많이 처리한다. "
                "FP32 차이는 A76의 비순차 실행과 더 넓은 SIMD 파이프(공개 사양) 때문으로 본다. INT8에서 격차가 더 벌어지는 것은 A76의 "
                "sdot(한 명령에 곱셈-누산 16개)과 맞는다. 보드10의 A55는 sdot이 없어(실행 시험 SIGILL, 3장) smull과 "
                "sadalp 두 명령으로 8개를 처리한다. 이 해석은 아래 명령 처리량과 맞지만, RP5에서 같은 측정을 하지 않아 확정하지 "
                "않았다(가설). E850 클럭은 상한값으로 놓았으므로 실제 클럭이 더 낮았다면 A55 값은 조금 더 커진다.")
            + ((p("명령 단위로 재면 다음과 같다(<code>e850/microbench/peak</code>, 1스레드, CPU4, 2.0 GHz, 0.5 s 예열 뒤 세 번 같은 값. "
                  "순서를 고정한 어셈블리 시험 <code>ilp</code>도 같은 값을 냈다: <code>results/e850/metrics/ilp.txt</code>). "
                  "A55 코어 하나가 한 클럭에 하는 곱셈-누산 수다.")
                + table(["명령 (한 명령에 처리하는 수)", "E850 GOP/s", "E850 클럭당 곱셈-누산", "RP5 A76"], prow)
                + p(f"dot product가 없는 INT8 경로는 FP32의 {num(pk['int8'][1] / pk['fp32'][1])}배로 오히려 느리고, FP16은 INT8의 "
                    f"{num(pk['fp16'][1] / pk['int8'][1], '{:.1f}')}배다. 그래서 A55에서는 FP16 산술을 잘 쓰는 엔진이 INT8보다 "
                    "빠르다. ORT의 FP16 Decoder가 이 이득을 거의 얻지 못하는 것은 ORT의 FP16 합성곱 커널 때문으로 본다"
                    "(가설). NCNN은 같은 FP16 명령에 Winograd로 곱셈 수까지 줄인다."))
               if prow else "")
            + p(f"품질은 E850에서 만든 48장으로 확인했다(FP32 텍스트 인코더, RP5 CLIP과 같은 조건). FP32 기준 CLIP은 FP32 "
                f"Decoder {num(qa.get('clip'))}, INT8 Decoder {num(qb.get('clip'))}이고, LPIPS는 {num(qa.get('lpips'), '{:.3f}')} "
                f"과 {num(qb.get('lpips'), '{:.3f}')}이다. 두 Decoder의 이미지를 직접 비교하면 PSNR "
                f"{num(qx.get('psnr'), '{:.1f}')} dB, LPIPS {num(qx.get('lpips'), '{:.3f}')}이다. INT8 Decoder는 품질을 거의 "
                "바꾸지 않는다는 RP5 보고와 같은 결론이다.",
                f"정리하면 RP5 최신 구성({RP5_LATEST['infer_s']} s)은 E850 최적(NCNN FP16, {num(opt and opt['infer_s_median'])} s)"
                f"보다 {num(ratio(opt and opt['infer_s_median'], RP5_LATEST['infer_s']))}배 빠르다. E850 최적 구성에 ORT INT8 "
                f"Decoder를 붙이면 Decoder가 {num(v(n8))} s에서 {num(v(t8['int8']))} s(8스레드)로 느려지므로 붙이지 않는다. "
                "같은 모델이라도 sdot이 있는 A76에서는 INT8이, sdot이 없는 A55에서는 FP16(NCNN)이 가장 빠른 정밀도였다. 반대 방향의 교차 "
                "실험(RP5에서 NCNN FP16, RP5에서 같은 명령 측정)은 하지 않았다(미측정)."))


def IMPLICATIONS_TEXT() -> str:
    return ul([
        "<b>코어 수보다 명령어가 먼저다.</b> 8코어 A55는 INT8 내적 명령이 없어 INT8 양자화의 이득이 작다(같은 INT8 "
        "Decoder가 RP5에서 3.88배, E850 4스레드에서 1.69배). "
        "같은 코어의 FP16 SIMD 경로로 바꾸자 2.4배 빨라졌다. 엣지 AI용 CPU라면 sdot/i8mm 같은 내적 명령이 코어를 "
        "늘리는 것보다 효과가 크다.",
        "<b>전원 설계가 다중 코어 성능의 상한을 정한다.</b> 이 보드는 열 트립보다 먼저 CPU 전원(BUCK1)의 과전류 "
        "보호에 걸렸다. 8코어가 함께 SIMD를 돌릴 때의 최대 전류에 맞춘 전원 레일이 필요하다. 그게 어렵다면 전류 "
        "경고를 DVFS가 직접 받아 클럭을 낮추는 하드웨어 경로가 있어야 한다. 이 보드에서는 사용자 공간에서 상한을 "
        "고정하는 수밖에 없었다.",
        "<b>낮은 전압으로 코어를 많이 쓰는 것이 전류당 성능이 높다.</b> 전류는 대략 주파수 × 전압에 비례한다. 8코어 × "
        "1456 MHz × 0.856 V가 6코어 × 2002 MHz × 1.0875 V보다 전류는 적고 계산량은 비슷하다(계산값, 직접 비교 측정은 "
        "안 함).",
        "<b>CPU와 메모리의 DVFS를 따로 다뤄야 한다.</b> 이 SoC는 CPU 클럭을 낮추면 메모리 클럭도 따라 내린다. 전원 "
        "한계 때문에 CPU를 묶은 상황에서는 그 연동이 18 % 손해였다. 메모리 클럭을 따로 고정하면 CPU 전원 전류를 "
        "늘리지 않고 되찾는다.",
        "<b>별도 전원의 가속기가 다음 단계다.</b> GPU(Mali-G52)는 CPU와 다른 레일(BUCK2)에 있지만 이번에는 쓰지 "
        "않았다. CPU 전원 한계를 넘으려면 일부 연산을 GPU나 NPU처럼 다른 레일의 장치로 옮겨야 한다."])


def s_limits(_c) -> str:
    return LIMITS_TEXT()


def LIMITS_TEXT() -> str:
    return ul([
        "<b>소비전력 미측정.</b> 전력 센서가 없고 외부 전력계를 달지 않았다. 이미지 1장당 에너지는 비교하지 못했다.",
        "<b>RP5 값은 보고값이다.</b> 원본 저장소 README의 값(최초 4.75 s, 2026-12-14 커밋 6297da9의 INT8 Decoder "
        "2.88 s)이고 같은 조건에서 다시 재지 않았다. 측정자, 날짜, 환경이 다르다. RP5의 클럭당 수치는 보고된 시간과 "
        "2.4 GHz로 계산한 값이다.",
        "<b>보드 1대.</b> 10번 보드에서만 쟀다. 전원 한계(과전류 보호가 걸리는 클럭)는 보드와 어댑터마다 다를 수 있다.",
        "<b>두 번째 멈춤의 원인을 확정하지 못했다.</b> 기록이 디스크에 쓰이기 전에 멈췄다. 이후 2초마다 상태를 "
        "쓰고 sync하도록 바꿨다.",
        "<b>측정 조건이 둘이다.</b> 스레드 실험은 상한 없이, NCNN 최적 설정과 E00~E09는 CPU 1456 MHz와 메모리 "
        "1539 MHz에서 쟀다. 두 조건의 수치는 직접 비교하지 않는다.",
        "<b>NCNN 변환은 원본과 비트 단위로 같지 않다.</b> pnnx 변환과 FP16 계산 때문에 FP32 결과와 PSNR 약 25 dB 차이가 "
        "난다(11장).",
        "<b>향후 연구.</b> (1) 단계별 클럭 조절(text·VAE는 높게, UNet은 낮게). (2) PMIC 경고를 센서로 쓰는 클럭 제어. "
        "(3) GPU와 CPU의 분담. (4) 외부 전력계로 이미지당 에너지 측정."])


SECTIONS = [("purpose", "연구 목적", s_purpose), ("prior", "선행연구", s_prior),
            ("arch", "Exynos 850 시스템 아키텍처", lambda c: s_hw()),
            ("rp5", "Raspberry Pi 5와의 구조적 차이", s_rp5), ("model", "SDXS-512 모델 구조", s_model),
            ("convert", "ONNX 변환과 양자화 과정", s_convert), ("port", "E850 포팅 과정", s_port),
            ("design", "실험 설계", s_design), ("threads", "CPU Thread별 성능 비교", s_perf),
            ("memory", "모델별 메모리 사용량", s_memory), ("quality", "이미지 품질 비교", s_quality),
            ("thermal", "발열 및 소비전력", s_thermal), ("bottleneck", "병목 연산 분석", lambda c: s_bottleneck()),
            ("implications", "AI 반도체 설계에 대한 시사점", s_implications),
            ("limits", "연구 한계 및 향후 연구", s_limits)]


def hero_scale() -> str:
    """Log-scale latency ruler: RP5 reported, E850 best, E850 4 threads, E850 1 thread."""
    import math
    marks = [("RP5 보고값", RP5_REPORTED["infer_s"], "rp5"), ("RP5 최신 (INT8 Decoder)", RP5_LATEST["infer_s"], "rp5")]
    if opt:
        marks.append(("E850 최적 (NCNN FP16)", opt["infer_s_median"], "e850"))
    if best:
        marks.append((f"E850 ORT INT8 {best['threads']}스레드", best["infer_s_median"], "slow"))
    t1 = next((r for r in thread_rows if r["threads"] == 1), None)
    if t1:
        marks.append(("E850 1스레드", t1["infer_s_median"], "slow"))
    lo, hi = math.log10(2), math.log10(100)
    ticks = "".join(f'<i style="left:{(math.log10(v) - lo) / (hi - lo) * 100:.2f}%"><b>{v} s</b></i>'
                    for v in (2, 5, 10, 20, 50, 100))
    pins = "".join(f'<div class="pin {cls}" style="left:{(math.log10(v) - lo) / (hi - lo) * 100:.2f}%">'
                   f"<span>{esc(lab)}<strong>{v:.2f} s</strong></span></div>" for lab, v, cls in marks)
    return f'<div class="scale" role="img" aria-label="이미지 한 장 생성 시간 비교 (로그 눈금)">{ticks}{pins}</div>'


def build() -> str:
    charts = make_charts()
    e = opt or best or base
    shots = sorted(glob.glob(str(R / "images" / "t2i_*.png")), reverse=True)  # newest first
    ncnn = [f for f in shots if "engine ncnn" in (Path(f).with_suffix(".txt").read_text(encoding="utf-8")
                                                  if Path(f).with_suffix(".txt").exists() else "")]
    first = next(iter(ncnn or shots), None)  # the hero shows the fastest, most faithful path when there is one
    hero_img = f'<img class="heroimg" src="{img_uri(Path(first), 640, 88)}" alt="E850에서 생성한 이미지">' if first else ""
    body = "".join(sec(i + 1, sid, title, fn(charts)) for i, (sid, title, fn) in enumerate(SECTIONS))
    nav = "".join(f'<a href="#{sid}">{i + 1}. {esc(t)}</a>' for i, (sid, t, _) in enumerate(SECTIONS))
    summary = summary_block(e)
    return TEMPLATE.format(nav=nav, body=body, summary=summary, scale=hero_scale(), hero_img=hero_img,
                           css=CSS, date=esc(DATE))


DATE = "2026년 12월"
CSS = (Path(__file__).with_name("report.css")).read_text(encoding="utf-8")
TEMPLATE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Exynos 850 diffusion report</title>
<meta name="claude:search" content="Samsung Exynos 850 보드에서 SDXS-512 확산 모델을 ONNX Runtime CPU로 실행하고 Raspberry Pi 5 보고값과 비교한 한국어 연구 보고서. 스레드 수, 양자화, 메모리, 이미지 품질, 온도 실험의 그래프와 표, 실제 생성 이미지를 담았다. On-device generative AI benchmark report.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Noto+Sans+KR:wght@400;500;700&display=swap" rel="stylesheet">
<style>{css}</style>
<script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script>
</head><body>
<header class="band hero">
 <div class="hgrid">
  <div class="htext">
   <p class="kicker">연구 보고서 · {date}</p>
   <h1>Samsung Exynos 850 기반 On-Device Generative AI 구현 및 성능 최적화 연구</h1>
   <p class="sub">Raspberry Pi 5와 Exynos 850의 경량 Diffusion Model 추론 성능 비교</p>
   <p class="by">연세대학교 김임환 교수</p>
   {summary}
  </div>
  <div class="hpic">{hero_img}</div>
 </div>
 {scale}
</header>
<nav class="scroll toc">{nav}</nav>
<main>{body}</main>
<footer class="band"><p>생성: <code>python e850/generate_report.py</code>. 모든 수치의 원자료는 저장소의 <code>results/e850/</code>에 있다. RP5 값은 원본 프로젝트의 보고값이며 이 연구에서 재현하지 않았다. 미측정은 측정하지 않은 값이다.</p></footer>
</body></html>
"""

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), charts in {CH}")
