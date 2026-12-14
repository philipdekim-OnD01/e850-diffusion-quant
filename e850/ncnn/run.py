#!/usr/bin/env python3
"""Run 05_generate.py or 06_benchmark.py with NCNN components allowed (*.ncnn.param paths).

    python e850/ncnn/run.py 06_benchmark.py --model-dir models/sdxs --threads 8 --low-mem --no-arena \
        --unet ncnn/unet.ncnn.param --vae-decoder ncnn/vae.ncnn.param --text-encoder text_encoder/model.onnx ...

The original scripts are loaded unmodified; only make_session (and 06_benchmark's file-size helper) are wrapped.
E850_LOW_MEM=1 makes every pipeline release each model after its stage (for 07_evaluate.py, which has no flag).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import backend  # noqa: E402

backend.enable()
if os.environ.get("E850_LOW_MEM") == "1":  # 07_evaluate.py keeps every model loaded; the NCNN UNet alone is 1.8 GB
    import rp5diff.pipeline as P

    _init = P.OnnxTxt2Img.__init__
    P.OnnxTxt2Img.__init__ = lambda self, *a, **k: _init(self, *a, **{**k, "low_mem": True})
script = ROOT / sys.argv[1]
sys.argv = [str(script)] + sys.argv[2:]
g = {"__name__": "ncnn_run", "__file__": str(script)}  # not "__main__": the script's main() waits for us
exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), g)
if "onnx_total_size" in g:
    g["onnx_total_size"] = backend.model_bytes
g["main"]()
