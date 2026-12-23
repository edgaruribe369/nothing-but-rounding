"""Makes tests/fixtures.npz with the real quantizer of llama.cpp (see reference.py for how to compile it). Only needed if you want to make the file again."""
import os, sys
import numpy as np
from tiny import GGUF_NAME, SHAPES, importance, model, numbers
from genuine import heads
from reference import quantize

out = {}; x = numbers("blocks", (6, 256)); x[4] = 0; x[5] *= 1e-4 / 2; out["x"] = x
for kind in ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS"):
    for im in (0, 1):
        for build in ("on", "off"): out[f"{kind}|{im}|{build}"] = quantize(kind, x, importance("blocks", 256) if im else None, build)
for n, y in model().items():
    if y.ndim < 2: continue
    if "q_proj" in n or "k_proj" in n: y = y[heads(4 if "q_proj" in n else 2, len(y))]                       # the order of rows in files of Llama models
    out["file|" + n] = quantize("Q4_K", y, importance(n, y.shape[1]), "on")
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures.npz"), **out); print(len(out), "arrays")
