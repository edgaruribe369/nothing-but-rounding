"""Part A: honest files. For 12 random matrices of a model: every GGUF format, with and without importance weights, two builds of the real quantizer.
Counts the integers that the check would (wrongly) report, and how often making the file again gives the same bytes.   exam_a.py FOLDER NAME"""
import json, sys, time
import numpy as np
from files import Place, safetensors
from formats import F, GGUF, FINAL, CELL, PLAIN
from genuine import to_f32
from reference import quantize
import judge

folder, name = sys.argv[1:3]; ts = safetensors(Place(folder)); rng = np.random.default_rng(120); t0 = time.time()
pool = sorted(n for n, t in ts.items() if len(t.shape) == 2 and t.cols >= 256 and t.rows >= 32); names = [pool[i] for i in sorted(rng.choice(len(pool), min(12, len(pool)), replace=False))]
out = {"model": name, "matrices": names, "rows": []}
sets = []
for n in names:
    t = ts[n]; cols = t.cols // 256 * 256; rows = min(t.rows, (1 << 21) // cols); x = to_f32(t.file.read(t.at, rows * t.cols * (t.size // t.count)), t.kind).reshape(rows, t.cols)[:, :cols].copy()
    sets.append((x, np.exp(rng.normal(0, 1.5, cols)).astype(F)))
for kind in ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS"):
    for weighted in (False, True):
        c = dict(kind=kind, weighted=weighted, integers=0, blocks=0, wrong=0, odd=0, tie=0, stored_wrong=0, plain=0, same_bytes=0, same_bytes_without_weights=0, same_tensor=0)
        for x, w in sets:
            made = {b: quantize(kind, x, w if weighted else None, b) for b in ("on", "off")}; X = x.reshape(-1, GGUF[kind][1])
            for raw in made.values():
                r = judge.gguf_blocks(kind, raw, X, kind not in CELL); c["integers"] += X.size; c["blocks"] += len(raw)
                for k in ("wrong", "odd", "tie", "plain"): c[k] += int(r[k].sum())
                q, d, m = judge.unpack(kind, raw); o, _ = judge.outside(kind, x.reshape(q.shape), q, d, m); c["stored_wrong"] += int((o > 0).sum())     # the simple rule "nearest for the stored scale"
            c["same_bytes"] += int((made["on"] == made["off"]).all(1).sum()); c["same_tensor"] += int((made["on"] == made["off"]).all())
            if weighted: c["same_bytes_without_weights"] += int((made["on"] == quantize(kind, x, None, "on")).all(1).sum())
        out["rows"].append(c); print(name, kind, "weights" if weighted else "plain", {k: v for k, v in c.items() if k not in ("kind", "weighted")}, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(out, open(f"results/a_{name}.json", "w"), indent=1)
