#!/usr/bin/env python3
"""Text-encoder variants vs the FP32 text encoder on THIS machine: cosine of the [1, 77, 768] output.

    python e850/te_cos.py model.dyn-int8.onnx model.int4.onnx model.fp16.onnx     # files in models/sdxs/text_encoder
    python e850/te_cos.py ncnn/text.ncnn.param                                     # NCNN (e850/ncnn), models/sdxs/ncnn

Run it on the board and on the PC: the same file can give different numbers because ORT picks different kernels
per CPU (docs/E850_PORTING_GUIDE.md 5). Prompts: the first 8 of prompts/eval.txt, tokenized as the pipeline does.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rp5diff.pipeline import load_meta, load_tokenizer, tokenize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "sdxs"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    tok = load_tokenizer(a.model_dir, load_meta(a.model_dir))
    prompts = [x.strip() for x in (ROOT / "prompts" / "eval.txt").read_text(encoding="utf-8").splitlines()
               if x.strip() and not x.startswith("#")][:8]
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads

    def run(f):
        path = Path(a.model_dir) / ("" if f.startswith("ncnn/") else "text_encoder") / f
        if f.endswith(".ncnn.param"):  # e850/ncnn: same interface as an ORT session
            sys.path.insert(0, str(ROOT / "e850" / "ncnn"))
            from backend import NcnnSession
            s, dt = NcnnSession(path, a.threads), np.int32
        else:
            s, dt = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"]), np.int64
        n = s.get_inputs()[0].name
        return [s.run(None, {n: tokenize(tok, p).astype(dt)})[0][0].astype(np.float32) for p in prompts]

    ref = run("model.onnx")
    for f in a.files:
        out = run(f)
        cos = [float((x * y).sum() / np.linalg.norm(x) / np.linalg.norm(y)) for x, y in zip(ref, out)]
        tok_cos = [(x * y).sum(-1) / np.linalg.norm(x, axis=-1) / np.linalg.norm(y, axis=-1) for x, y in zip(ref, out)]
        print(f"{f:28s} cos mean {np.mean(cos):.5f}  min {min(cos):.5f}  worst token {min(t.min() for t in tok_cos):.3f}")


if __name__ == "__main__":
    main()
