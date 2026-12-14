#!/usr/bin/env python3
"""[PC] PSNR, SSIM, LPIPS (vs a reference folder) and CLIP score for image folders made by 07_evaluate.py.

    python e850/quality_metrics.py --ref results/e850/eval/fp32 \
        --variants pc-int8=results/e850/eval/pc-int8 e850-int8=results/e850/eval/e850-int8 \
        --out results/e850/metrics/quality.json

Folders hold NNNN_S.png (prompt index, seed) for prompts/eval.txt; images are compared by file name, so images
generated on the board are scored here exactly as they came back (no regeneration on the PC).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ev", ROOT / "07_evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--variants", nargs="+", required=True, help="name=folder")
    ap.add_argument("--prompts", default=str(ROOT / "prompts" / "eval.txt"))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="results/e850/metrics/quality.json")
    ap.add_argument("--no-clip", action="store_true")
    args = ap.parse_args()

    import lpips
    import torch
    from skimage.metrics import structural_similarity

    prompts = ev.read_prompts(args.prompts)
    jobs = [(i, s) for i in range(len(prompts)) for s in range(args.seeds)]
    names = [f"{i:04d}_{s}.png" for i, s in jobs]
    load = lambda d, n: np.asarray(Image.open(Path(d) / n).convert("RGB"))
    ref = [load(args.ref, n) for n in names]
    net = lpips.LPIPS(net="alex", verbose=False)
    to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float() / 127.5 - 1.0
    out = {"reference": args.ref, "images": len(jobs), "variants": {}}
    for spec in [f"ref={args.ref}"] + args.variants:
        name, _, d = spec.partition("=")
        missing = [n for n in names if not (Path(d) / n).exists()]
        if missing:
            print(f"[{name}] skipped: {len(missing)} of {len(names)} images missing in {d}")
            continue
        m = {"dir": d}
        if name != "ref":
            imgs = [load(d, n) for n in names]
            m["psnr"] = float(np.mean([ev.psnr(a, b) for a, b in zip(ref, imgs)]))
            m["ssim"] = float(np.mean([structural_similarity(a, b, channel_axis=2) for a, b in zip(ref, imgs)]))
            with torch.no_grad():
                m["lpips"] = float(np.mean([net(to_t(a), to_t(b)).item() for a, b in zip(ref, imgs)]))
        if not args.no_clip:
            m["clip"] = float(np.mean(ev.clip_scores([Path(d) / n for n in names], [prompts[i] for i, _ in jobs],
                                                     "openai/clip-vit-base-patch16")))
        out["variants"][name] = m
        print(f"{name:<22}" + "  ".join(f"{k} {v:.4f}" for k, v in m.items() if k != "dir"), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
