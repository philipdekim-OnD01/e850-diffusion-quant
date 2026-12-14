#!/usr/bin/env python3
"""[PC] Real 4-bit weight copy of a transformer component with ONNX Runtime's MatMulNBits (weight-only INT4).

    python e850/make_int4.py models/sdxs/text_encoder/model.onnx models/sdxs/text_encoder/model.int4.onnx
    python e850/make_int4.py --gather ...model.int4g.onnx      # also the token-embedding table (GatherBlockQuantized)

Weights are stored as 4-bit blocks (32 values, symmetric, one FP scale each). Unlike the original project's
--weight-bits 4 (a simulation stored and run as INT8), the file really is smaller. What the CPU computes with
(INT8 dot products with accuracy_level 4, or FP32 after unpacking) depends on the CPU and the ORT build; the
board run (06_benchmark.py --profile, e850/kernel_check.py) shows the time, e850/te_cos.py the accuracy.
Only MatMul/Gather are covered: ORT has no 4-bit convolution, so the UNet's convolutions cannot use this.
"""
import argparse

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--gather", action="store_true")
a = ap.parse_args()
ops = ("MatMul", "Gather") if a.gather else ("MatMul",)
q = MatMulNBitsQuantizer(onnx.load(a.src), block_size=32, is_symmetric=True, accuracy_level=4,
                         op_types_to_quantize=ops, quant_axes=(("MatMul", 0), ("Gather", 1)))
q.process()
onnx.save_model(q.model.model, a.dst)
print(f"{a.src} -> {a.dst}")
