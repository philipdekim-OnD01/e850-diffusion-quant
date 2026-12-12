#!/usr/bin/env python3
"""[E850] Check the inference runtime: versions, providers, CPU features ORT will see; optional one-shot model run."""
import platform
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import PIL
import tokenizers

print(f"python {platform.python_version()} {platform.machine()} | onnxruntime {ort.__version__} | numpy {np.__version__}"
      f" | tokenizers {tokenizers.__version__} | pillow {PIL.__version__}")
print("providers:", ort.get_available_providers())
try:
    feats = next(l for l in open("/proc/cpuinfo") if l.startswith("Features")).split(":", 1)[1].split()
    print("cpu features:", " ".join(f for f in feats if f in ("asimd", "asimddp", "fphp", "asimdhp", "i8mm", "bf16", "sve")))
except (OSError, StopIteration):
    pass
assert "CPUExecutionProvider" in ort.get_available_providers()

te = Path(sys.argv[1] if len(sys.argv) > 1 else "models/sdxs/text_encoder/model.dyn-int8.onnx")
if te.exists():
    s = ort.InferenceSession(str(te), providers=["CPUExecutionProvider"])
    out = s.run(None, {s.get_inputs()[0].name: np.zeros((1, 77), np.int64)})[0]
    assert np.isfinite(out).all(), "text encoder output has NaN/Inf"
    print(f"text encoder {te.name}: output {out.shape}, finite, std {out.std():.3f}")
print("runtime OK")
