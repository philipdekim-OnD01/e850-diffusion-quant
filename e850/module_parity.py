#!/usr/bin/env python3
"""Run each module on fixed inputs and save every input/output, to find where two platforms diverge.

    python e850/module_parity.py --out ref_mac.npz                         # reference platform
    python e850/module_parity.py --ref ref_mac.npz --out e850.npz          # other platform, fed the reference inputs
    python e850/module_parity.py --compare ref_mac.npz e850.npz

With --ref, every module gets the reference platform's inputs (not its own upstream outputs), so a difference in a
module's output comes from that module alone. Components default to the final E850 configuration.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def compare(a_path: str, b_path: str) -> None:
    a, b = np.load(a_path), np.load(b_path)
    print(f"{'array':<16}{'shape':<20}{'max|a-b|':>12}{'rel L2':>12}{'cos':>10}  identical")
    for k in a.files:
        if k not in b.files:
            continue
        x, y = a[k].astype(np.float64), b[k].astype(np.float64)
        d = np.abs(x - y).max()
        rel = np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-12)
        cos = float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        print(f"{k:<16}{str(a[k].shape):<20}{d:>12.4g}{rel:>12.4g}{cos:>10.5f}  {bool(np.array_equal(a[k], b[k]))}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default="models/sdxs")
    p.add_argument("--unet", default="unet/model.int8-mixed-xup2sc.onnx")
    p.add_argument("--text-encoder", default="text_encoder/model.dyn-int8.onnx")
    p.add_argument("--vae-decoder", default=None)
    p.add_argument("--prompt", default="a photo of an astronaut riding a horse on mars")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ref", help="npz from the reference platform: use its inputs for every module")
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = p.parse_args()
    if args.compare:
        return compare(*args.compare)

    from rp5diff.pipeline import OnnxTxt2Img, tokenize

    pipe = OnnxTxt2Img(args.model_dir, unet=args.unet, text_encoder=args.text_encoder, vae_decoder=args.vae_decoder,
                       threads=args.threads, low_mem=True, arena=False)
    feeds: list[dict] = []
    pipe.on_unet_input = lambda f: feeds.append({k: v.copy() for k, v in f.items()})
    res = pipe(args.prompt, seed=args.seed)  # this platform's own end-to-end run
    own = feeds[0]
    rec = {"tokens": tokenize(pipe.tokenizer, args.prompt), "noise": np.random.default_rng([args.seed, 0])
           .standard_normal(own["sample"].shape, dtype=np.float32), "e2e_unet_in": own["sample"],
           "e2e_emb": own["encoder_hidden_states"], "e2e_latents": res.latents, "e2e_image": res.image}
    ref = np.load(args.ref) if args.ref else None
    src = ref if ref is not None else rec

    # each module alone, on the reference inputs
    rec["emb"] = pipe.encode_prompt(args.prompt)
    pipe.release()
    t = int(own["timestep"].reshape(-1)[0])
    rec["timestep"] = np.array([t])
    rec["unet_out"] = pipe.unet_forward(src["e2e_unet_in"], t, src["e2e_emb"])
    pipe.release()
    rec["image"] = pipe.decode(src["e2e_latents"])
    pipe.release()
    np.savez(args.out, **rec)
    print(f"saved {args.out}" + (f" (module inputs from {args.ref})" if args.ref else ""))
    if ref is not None:
        compare(args.ref, args.out)


if __name__ == "__main__":
    main()
