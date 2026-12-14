#!/usr/bin/env python3
"""Which kernels really ran: integer (INT8) kernels, FP32 fallback, FP16 compute or FP16 storage only.

Reads the raw ONNX Runtime profiles that `06_benchmark.py --profile` leaves in <bench>/profile_<tag>/ and sums
kernel time per category, using the op name ORT actually ran (after its graph fusions) and the element type of the
op's first input:

    int8      QLinearConv, QGemm, QLinearMatMul, MatMulInteger(ToFloat), DynamicQuantizeMatMul, ConvInteger, ...
    int4w     MatMulNBits, GatherBlockQuantized (4-bit weights; the arithmetic inside depends on the CPU)
    q/dq      QuantizeLinear, DequantizeLinear, DynamicQuantizeLinear (conversion cost around int8 islands)
    fp32      Conv / MatMul / Gemm family with float inputs (an INT8 model that falls back shows up here)
    fp16      Conv / MatMul / Gemm family with float16 inputs (real FP16 arithmetic)
    cast      Cast nodes (ORT inserts them when an FP16 node has no FP16 CPU kernel)
    other     everything else (norms, activations, reshapes)

    python e850/kernel_check.py --dir results/e850/bench --out results/e850/metrics/kernel_check.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

INT8 = {"QLinearConv", "QGemm", "QLinearMatMul", "MatMulInteger", "MatMulIntegerToFloat", "DynamicQuantizeMatMul",
        "ConvInteger", "QLinearAdd", "QLinearMul", "QLinearConcat", "QLinearSigmoid", "QLinearLeakyRelu",
        "QLinearSoftmax", "QLinearGlobalAveragePool", "QLinearAveragePool", "QAttention", "DynamicQuantizeLSTM"}
INT4W = {"MatMulNBits", "GatherBlockQuantized"}
QDQ = {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"}
DENSE = {"Conv", "FusedConv", "NhwcFusedConv", "NhwcConv", "MatMul", "FusedMatMul", "Gemm", "FusedGemm",
         "ConvTranspose"}


def category(op: str, dtype: str) -> str:
    if op in INT8:
        return "int8"
    if op in INT4W:
        return "int4w"
    if op in QDQ:
        return "q/dq"
    if op == "Cast":
        return "cast"
    if op in DENSE:
        return "fp16" if dtype == "float16" else "fp32"
    return "other"


def first_dtype(args: dict) -> str:
    shapes = args.get("input_type_shape") or [{}]
    return next(iter(shapes[0]), "?")


def summarize(profile: Path) -> dict:
    """One ORT profile JSON -> {cat: ms, ...} plus per-(op, dtype) detail, slowest first."""
    cats: dict[str, float] = defaultdict(float)
    ops: dict[tuple, list] = defaultdict(lambda: [0.0, set()])
    for e in json.loads(profile.read_text(encoding="utf-8")):
        if e.get("cat") != "Node" or not e.get("name", "").endswith("_kernel_time"):
            continue
        a = e.get("args", {})
        op, dt = a.get("op_name", "?"), first_dtype(a)
        ms = int(e.get("dur", 0)) / 1000.0
        cats[category(op, dt)] += ms
        ops[(op, dt)][0] += ms
        ops[(op, dt)][1].add(e["name"])
    total = sum(cats.values()) or 1e-9
    return {"total_ms": round(total, 2),
            "share": {k: round(v / total, 4) for k, v in sorted(cats.items(), key=lambda x: -x[1])},
            "ms": {k: round(v, 2) for k, v in cats.items()},
            "ops": [{"op": op, "dtype": dt, "ms": round(v[0], 2), "nodes": len(v[1]), "cat": category(op, dt)}
                    for (op, dt), v in sorted(ops.items(), key=lambda x: -x[1][0])]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/e850/bench")
    ap.add_argument("--out", default="results/e850/metrics/kernel_check.json")
    args = ap.parse_args()
    out = {}
    for pdir in sorted(Path(args.dir).glob("profile_*")):
        tag = pdir.name[len("profile_"):]
        for f in sorted(pdir.glob("ort_*.json")):
            stage = f.name[4:].rsplit("_", 3)[0]  # ort_<stage>_<date>_<time>_<ms>.json
            out.setdefault(tag, {})[stage] = s = summarize(f)
            top = ", ".join(f"{o['op']}({o['dtype']}) {o['ms']:.0f}ms" for o in s["ops"][:3])
            shares = " ".join(f"{k} {v:.0%}" for k, v in s["share"].items())
            print(f"{tag:<22}{stage:<14}{s['total_ms']:>9.1f} ms  {shares}  | {top}")
    if not out:
        raise SystemExit(f"no profile_* folders in {args.dir}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


assert category("QLinearConv", "uint8") == "int8" and category("NhwcFusedConv", "float16") == "fp16"
assert category("FusedConv", "float") == "fp32" and category("DequantizeLinear", "int8") == "q/dq"
assert category("MatMulNBits", "float") == "int4w"

if __name__ == "__main__":
    main()
