#!/usr/bin/env python3
"""[PC] SDXS-512 UNet / VAE decoder / text encoder -> NCNN (pnnx), for FP16 arithmetic on the E850's Cortex-A55.

    python e850/ncnn/export_ncnn.py --components vae unet text --out models/sdxs/ncnn

Why: the E850's A55 has no INT8 dot product (sdot) but does have FP16 arithmetic (asimdhp, 8 lanes per 128-bit
instruction). ONNX Runtime's CPU provider computes FP16 models in FP32; NCNN computes in FP16 on ARMv8.2 cores.
Same weights as models/sdxs (IDKiro/sdxs-512-dreamshaper from the Hugging Face cache), same wrappers as
01_export_onnx.py, fixed shapes for 512x512. pnnx writes <name>.ncnn.param/.bin (weights stored FP16).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ex", ROOT / "01_export_onnx.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="IDKiro/sdxs-512-dreamshaper")
    ap.add_argument("--components", nargs="+", default=["vae", "unet", "text"], choices=["vae", "unet", "text"])
    ap.add_argument("--out", default=str(ROOT / "models" / "sdxs" / "ncnn"))
    a = ap.parse_args()
    import pnnx
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(a.repo, torch_dtype=torch.float32, safety_checker=None)
    # CLIP's causal SDPA has no NCNN layer; eager attention traces to MatMul + mask + Softmax, which pnnx converts
    pipe.text_encoder.config._attn_implementation = "eager"
    TextW, UNetW, _, VaeW = ex.build_wrappers()

    class UNetF(torch.nn.Module):  # float timestep input (NCNN blobs are float)
        def __init__(self, m):
            super().__init__()
            self.m = UNetW(m)

        def forward(self, sample, timestep, encoder_hidden_states):
            return self.m(sample, timestep, encoder_hidden_states)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)  # pnnx writes next to the .pt path
    jobs = {"vae": (VaeW(pipe.vae.eval()), (torch.randn(1, 4, 64, 64),)),
            "unet": (UNetF(pipe.unet.eval()), (torch.randn(1, 4, 64, 64), torch.tensor([999.0]),
                                                torch.randn(1, 77, 768))),
            "text": (TextW(pipe.text_encoder.eval()), (torch.randint(0, 49407, (1, 77)),))}
    for name in a.components:
        model, inputs = jobs[name]
        with torch.no_grad():
            pnnx.export(model, f"{name}.pt", inputs)
        print(f"{name}: {sorted(p.name for p in out.glob(name + '.ncnn.*'))}")


if __name__ == "__main__":
    main()
