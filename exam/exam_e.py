"""How large does the squared error of a single block get in honest files, compared with the ordinary recipe? 12 random matrices of five models, K formats, both builds.   exam_e.py"""
import json, os, sys
import numpy as np
from files import Place, safetensors
from formats import F
from genuine import to_f32
from reference import quantize
import judge

W = os.environ.get("MODELS", "models") + "/"; import glob
MODELS = {"Qwen3-0.6B": os.environ.get("MODELS", "models") + "/Qwen3-0.6B", "granite-4.0-350m": os.environ.get("MODELS", "models") + "/granite-4.0-350m", "LFM2-350M": W + "LFM2-350M", "TinyLlama-1.1B-Chat": W + "TinyLlama--TinyLlama-1.1B-Chat-v1.0"}
out = {}; rng = np.random.default_rng(121)
for m, folder in MODELS.items():
    ts = safetensors(Place(folder)); pool = sorted(n for n, t in ts.items() if len(t.shape) == 2 and t.cols >= 256 and t.rows >= 32)
    for n in rng.choice(pool, 6, replace=False):
        t = ts[n]; cols = t.cols // 256 * 256; rows = min(t.rows, (1 << 19) // cols); x = to_f32(t.file.read(t.at, rows * t.cols * (t.size // t.count)), t.kind).reshape(rows, t.cols)[:, :cols].copy(); h = np.exp(rng.normal(0, 1.5, cols)).astype(F)
        for kind in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
            for name, w, b in (("other build", None, "on"), ("importance matrix", h, "on")):
                r = judge.gguf_blocks(kind, quantize(kind, x, w, b), x.reshape(-1, 256)); some = r["err0"] > 0; q = r["err"][some] / r["err0"][some]; d = out.setdefault(f"{kind}, {name}", dict(blocks=0, wrong=0, plain=0, over=[], total=[0., 0.]))
                d["blocks"] += len(q); d["wrong"] += int(r["wrong"].sum()); d["plain"] += int(r["plain"].sum()); d["over"] += sorted(q)[-300:]; d["total"][0] += r["err"].sum(); d["total"][1] += r["err0"].sum()
for k, d in out.items():
    o = np.sort(d.pop("over"))[::-1]; d["largest"] = float(o[0]); d["one in 10,000"] = float(o[max(0, d["blocks"] // 10000 - 1)]); d["one in 1,000"] = float(o[max(0, min(len(o), d["blocks"] // 1000) - 1)]); d["file"] = float(d["total"][0] / d["total"][1]); del d["total"]; print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items()}, flush=True)
json.dump(out, open("results/e.json", "w"), indent=1)
