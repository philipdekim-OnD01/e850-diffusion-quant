#!/usr/bin/env python3
"""[PC] Parameters and multiply-accumulates (MACs) of Conv / MatMul / Gemm per component, by ONNX shape inference.

    python e850/model_macs.py --model-dir models/sdxs --out results/e850/metrics/model_macs.json

MACs count only Conv/ConvTranspose/MatMul/Gemm (norms, activations, softmax are left out), batch 1, 512x512.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference


def dims(vi) -> list[int]:
    return [d.dim_value for d in vi.type.tensor_type.shape.dim]


def macs_of(path: Path) -> dict:
    m = shape_inference.infer_shapes(onnx.load(str(path)))
    shape = {vi.name: dims(vi) for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    init = {t.name: list(t.dims) for t in m.graph.initializer}
    shape.update(init)
    out = {"params_m": sum(int(np.prod(d)) if d else 1 for d in init.values()) / 1e6, "conv_gmac": 0.0,
           "matmul_gmac": 0.0, "matmul_weightfree_gmac": 0.0, "unknown_nodes": 0}
    for n in m.graph.node:
        if n.op_type in ("Conv", "ConvTranspose"):
            w, y = shape.get(n.input[1]), shape.get(n.output[0])
            if not w or not y or 0 in y:
                out["unknown_nodes"] += 1
                continue
            # Conv: each output element needs Cin/groups * kh * kw MACs; weight is [Cout, Cin/g, kh, kw]
            out["conv_gmac"] += np.prod(y) * np.prod(w[1:]) / 1e9
        elif n.op_type in ("MatMul", "Gemm"):
            a, b = shape.get(n.input[0]), shape.get(n.input[1])
            if not a or not b or 0 in a or 0 in b:
                out["unknown_nodes"] += 1
                continue
            g = np.prod(a) * b[-1] / 1e9  # (..., M, K) x (K, N): M*K*N per batch
            out["matmul_gmac"] += g
            if n.input[1] not in init:
                out["matmul_weightfree_gmac"] += g  # attention QK^T and AV
    out["total_gmac"] = out["conv_gmac"] + out["matmul_gmac"]
    return {k: round(float(v), 3) if isinstance(v, float) else v for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="models/sdxs")
    ap.add_argument("--out", default="results/e850/metrics/model_macs.json")
    a = ap.parse_args()
    res = {c: macs_of(Path(a.model_dir) / c / "model.onnx") for c in ("text_encoder", "unet", "vae_decoder")}
    for c, r in res.items():
        print(c, r)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
