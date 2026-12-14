"""Charts for the E850 report (matplotlib, PNG). Data come from results/e850/metrics; missing data -> no chart.

Palette: categorical slots 1-3 of the dataviz reference palette (validated: CVD ΔE 12.6, normal 28.1, light mode);
orange and aqua are below 3:1 on white, so every chart is direct-labelled and the report shows its table.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

E850, RP5, THIRD = "#257de0", "#f47230", "#00b894"
GRID, TEXT, TEXT2 = "#e6e6e6", "#191919", "#666666"
for f in ("/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})


def _fig(w=6.0, h=3.4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def line(xs, series: dict[str, tuple[list, str]], xlabel, ylabel, title, out: Path, ideal=None, ylim0=True) -> Path:
    """series: name -> (ys, color). Direct labels at the line ends."""
    fig, ax = _fig()
    if ideal is not None:
        ax.plot(xs, ideal, color="#b3b3b3", lw=1.2, zorder=1)
        ax.annotate("이상적 선형", (xs[-1], ideal[-1]), xytext=(4, 0), textcoords="offset points", color=TEXT2,
                    va="center", fontsize=9)
    for name, (ys, color) in series.items():
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        ax.annotate(name, pts[-1], xytext=(6, 0), textcoords="offset points", color=TEXT, va="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    if ylim0:
        ax.set_ylim(bottom=0)
    ax.margins(x=0.12)
    return _save(fig, out)


def hbar(labels, values, color, xlabel, title, out: Path, fmt="{:.1f}", highlight=None) -> Path:
    """Horizontal bars, one series; values printed at the bar ends; highlight = labels drawn in color, rest gray."""
    fig, ax = _fig(6.4, 0.42 * len(labels) + 1.0)
    cols = [color if (highlight is None or l in highlight) else "#b8c7d9" for l in labels]
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=cols, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.annotate(fmt.format(v), (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9,
                    color=TEXT)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.margins(x=0.15)
    return _save(fig, out)


def stacked_stages(rows: list[tuple[str, float, float, float]], title, out: Path) -> Path:
    """rows: (label, text_s, unet_s, vae_s) -> horizontal stacked bars with 2 px gaps and a legend."""
    fig, ax = _fig(6.4, 0.55 * len(rows) + 1.3)
    y = list(range(len(rows)))[::-1]
    left = [0.0] * len(rows)
    for k, (name, color) in enumerate((("text encoder", THIRD), ("UNet", E850), ("VAE decoder", RP5))):
        vals = [r[1 + k] for r in rows]
        ax.barh(y, vals, left=left, color=color, height=0.6, edgecolor="white", linewidth=2, label=name)
        left = [a + b for a, b in zip(left, vals)]
    for yi, tot in zip(y, left):
        ax.annotate(f"{tot:.2f} s", (tot, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("초 (로딩 제외, 중앙값)")
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=3, bbox_to_anchor=(1, 1.0))
    ax.margins(x=0.12)
    return _save(fig, out)


def grouped_two(labels, a, b, name_a, name_b, ylabel, title, out: Path, fmt="{:.2f}") -> Path:
    """Two series side by side (E850 vs RP5) with values on top; legend + direct values."""
    fig, ax = _fig()
    x = range(len(labels))
    w = 0.38
    for off, vals, color, name in ((-w / 2, a, E850, name_a), (w / 2, b, RP5, name_b)):
        xs = [i + off for i in x]
        ax.bar(xs, [v or 0 for v in vals], width=w, color=color, edgecolor="white", linewidth=2, label=name)
        for xi, v in zip(xs, vals):
            ax.annotate("미측정" if v is None else fmt.format(v), (xi, v or 0), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, out)


def pareto(points: list[tuple[str, float, float]], title, out: Path) -> Path:
    """points: (label, peak MB, latency s). Frontier = not dominated in (memory, latency); frontier points labelled."""
    fig, ax = _fig(6.4, 4.0)
    front = [p for p in points if not any(q[1] <= p[1] and q[2] <= p[2] and q != p for q in points)]
    front.sort(key=lambda p: p[1])
    others = [p for p in points if p not in front]
    ax.scatter([p[1] for p in others], [p[2] for p in others], s=40, color="#b8c7d9", edgecolor="white",
               linewidth=1.5, zorder=2)
    ax.plot([p[1] for p in front], [p[2] for p in front], color=E850, lw=2, zorder=3)
    ax.scatter([p[1] for p in front], [p[2] for p in front], s=56, color=E850, edgecolor="white", linewidth=2,
               zorder=4)
    for p in front:
        ax.annotate(p[0], (p[1], p[2]), xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=TEXT)
    ax.set_xlabel("peak RSS (MB)")
    ax.set_ylabel("추론 시간 (s, 중앙값)")
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    return _save(fig, out)


def workload_bars(rows: list[dict], ref: float, ref_label: str, title, out: Path) -> Path:
    """rows: {label, total, engine, done, note}. One bar per workload, colour = engine, hatched = not completed;
    value and note at the bar end; a vertical reference line (RP5)."""
    colors = {"ORT INT8": E850, "NCNN FP16": THIRD}
    fig, ax = _fig(7.2, 0.42 * len(rows) + 1.4)
    y = list(range(len(rows)))[::-1]
    for yi, r in zip(y, rows):
        ax.barh(yi, r["total"], color=colors[r["engine"]], height=0.62, edgecolor="white", linewidth=2,
                hatch=None if r["done"] else "////", alpha=1 if r["done"] else 0.55)
        ax.annotate(f"{r['total']:.2f} s" + (f" · {r['note']}" if r["note"] else ""), (r["total"], yi),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.axvline(ref, color=RP5, lw=1.6, zorder=4)
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.annotate(ref_label, (ref, len(rows) - 0.35), xytext=(4, 0), textcoords="offset points", fontsize=8.5,
                color=TEXT, va="center")
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50])
    ax.set_xticklabels(["2", "5", "10", "20", "50"])
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("이미지 1장 시간 (s, 로딩 제외, 중앙값, 로그 눈금)")
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in colors.items()]
              + [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=TEXT2, hatch="////", label="끝까지 못 잰 측정")],
              loc="upper left", frameon=False, fontsize=8.5, ncol=3, bbox_to_anchor=(0, -0.13))
    ax.margins(x=0.25)
    return _save(fig, out)


def cpu_heatmaps(panels: list[tuple[str, dict]], title, out: Path) -> Path:
    """panels: (title, workloads.cpu_window()). Per-CPU utilisation (one hue, light -> dark) in the compute part of
    text encoder | UNet | VAE, side by side with a small gap; each panel keeps its own time axis (runs differ 10x)."""
    import math

    ncol = 2
    nrow = math.ceil(len(panels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 1.9 * nrow + 0.8), squeeze=False)
    mesh = None
    for ax, (name, w) in zip(axes.flat, panels):
        ncpu = len(w["segments"][0]["util"])
        gap, x0 = 0.02 * sum(sg["dur"] for sg in w["segments"]), 0.0
        for sg in w["segments"]:
            mesh = ax.pcolormesh([x0 + e for e in sg["edges"]], [i - 0.5 for i in range(ncpu + 1)], sg["util"],
                                 cmap="Blues", vmin=0, vmax=100, shading="flat")
            ax.annotate(sg["name"], (x0 + sg["dur"] / 2, -0.5), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color=TEXT2, annotation_clip=False)
            x0 += sg["dur"] + gap
        ax.set_xlim(0, x0 - gap)
        ax.set_ylim(ncpu - 0.5, -0.5)
        ax.set_yticks(range(ncpu))
        ax.set_yticklabels([f"CPU{i}" for i in range(ncpu)], fontsize=7)
        ax.set_title(name, loc="left", color=TEXT, fontsize=9, pad=12)
        ax.grid(False)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_xlabel("계산 시간 (s, 로딩 제외)", fontsize=8)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.93, 0.97))
    cax = fig.add_axes((0.945, 0.12, 0.012, 0.76))
    fig.colorbar(mesh, cax=cax).set_label("CPU 사용률 (%)", fontsize=8)
    return _save(fig, out)
