#!/usr/bin/env python3
"""[PC] FP16 copy of an ONNX component (weights and activations in FP16, inputs/outputs kept FP32).

    python e850/make_fp16.py models/sdxs/vae_decoder/model.onnx models/sdxs/vae_decoder/model.fp16.onnx

Whether ONNX Runtime then *computes* in FP16 on a given CPU, or inserts Casts and runs FP32 kernels,
is checked separately with 06_benchmark.py --profile (op types per node).
"""
import sys

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

src, dst = sys.argv[1], sys.argv[2]
m = convert_float_to_float16(onnx.load(src), keep_io_types=True)
onnx.save(m, dst)
print(f"{src} -> {dst}")
