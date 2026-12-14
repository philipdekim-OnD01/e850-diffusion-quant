"""NCNN models behind the small part of the ONNX Runtime session interface that rp5diff/pipeline.py uses.

`enable()` makes rp5diff.pipeline.make_session open any `*.ncnn.param` path with NCNN, so 05_generate.py and
06_benchmark.py run NCNN components unchanged (same tokenizer, noise, scheduler, timing and memory records):

    python e850/ncnn/run.py 06_benchmark.py --unet ncnn/unet.ncnn.param --vae-decoder ncnn/vae.ncnn.param ...

Env: NCNN_FP16=0 computes in FP32 (default 1: FP16 storage and arithmetic where the CPU has it, e.g. asimdhp);
NCNN_WINOGRAD=0 turns Winograd convolution off (less memory, slower).
"""
from __future__ import annotations

import os
from collections import namedtuple
from pathlib import Path

import numpy as np

_In = namedtuple("_In", "name type shape")
# Fixed shapes of e850/ncnn/export_ncnn.py (512x512); NCNN inputs are in0, in1, ... in this order, output out0.
IO = {"unet": [_In("sample", "tensor(float)", [1, 4, 64, 64]), _In("timestep", "tensor(float)", [1]),
               _In("encoder_hidden_states", "tensor(float)", [1, 77, 768])],
      "vae": [_In("latent_sample", "tensor(float)", [1, 4, 64, 64])],
      "text": [_In("input_ids", "tensor(int32)", [1, 77])]}


class NcnnSession:
    def __init__(self, param: Path, threads: int | None = None):
        import ncnn

        self.ncnn = ncnn
        self.inputs = IO[param.name.split(".")[0]]
        self.net = ncnn.Net()
        fp16 = os.environ.get("NCNN_FP16", "1") == "1"
        self.net.opt.num_threads = int(threads or 1)
        self.net.opt.use_fp16_storage = self.net.opt.use_fp16_packed = self.net.opt.use_fp16_arithmetic = fp16
        # Winograd 3x3 convolutions: about 2.6x faster, about 650 MB more for the UNet (transformed kernels)
        self.net.opt.use_winograd_convolution = os.environ.get("NCNN_WINOGRAD", "1") == "1"
        if self.net.load_param(str(param)) or self.net.load_model(str(param.with_suffix(".bin"))):
            raise RuntimeError(f"NCNN could not load {param}")

    def get_inputs(self):
        return self.inputs

    def run(self, _output_names, feed: dict) -> list[np.ndarray]:
        ex = self.net.create_extractor()
        for i, inp in enumerate(self.inputs):
            a = np.ascontiguousarray(feed[inp.name])
            # batch 1 is implicit in NCNN (pnnx: batch_index=0); the timestep has no batch axis
            ex.input(f"in{i}", self.ncnn.Mat(a[0] if len(inp.shape) > 1 else a).clone())
        ret, out = ex.extract("out0")
        if ret:
            raise RuntimeError(f"NCNN extract failed ({ret})")
        return [np.array(out, dtype=np.float32)[None]]

    def end_profiling(self):
        return None


def model_bytes(path) -> int:
    """Size on disk: .ncnn.param + .ncnn.bin, or .onnx + .onnx.data."""
    p = Path(path)
    extra = p.with_suffix(".bin") if p.name.endswith(".ncnn.param") else p.with_name(p.name + ".data")
    return p.stat().st_size + (extra.stat().st_size if extra.exists() else 0)


def enable() -> None:
    import rp5diff.pipeline as P

    if getattr(P.make_session, "_ncnn", False):
        return
    orig = P.make_session

    def make_session(path, threads=None, *a, **k):
        if str(path).endswith(".ncnn.param"):
            return NcnnSession(Path(path), threads)
        return orig(path, threads, *a, **k)

    make_session._ncnn = True
    P.make_session = make_session
