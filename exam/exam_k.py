"""Extra count (no mark): how many integers of honest files does the plain comparison "more than half a step from the official weight" flag, in exact arithmetic, although the quantizer of
llama.cpp made them? In the formats that round their scale after the integers, also with the width that the tool Assay documents (version 0.2.5; our own implementation of its description). The same matrices, builds and importance weights as in part A. The rule of this project (the quantizer's own arithmetic) flags none of them (part A).   exam_k.py NAME FOLDER [NAME FOLDER ...]"""
import json, sys, time
import numpy as np
from files import Place, safetensors
from formats import F, GGUF
from genuine import to_f32
from reference import quantize
import judge

t0 = time.time()
for name, folder in zip(sys.argv[1::2], sys.argv[2::2]):
    out = {}; ts = safetensors(Place(folder)); rng = np.random.default_rng(120)
    pool = sorted(n for n, t in ts.items() if len(t.shape) == 2 and t.cols >= 256 and t.rows >= 32); names = [pool[i] for i in sorted(rng.choice(len(pool), min(12, len(pool)), replace=False))]
    for n in names:
        t = ts[n]; cols = t.cols // 256 * 256; rows = min(t.rows, (1 << 21) // cols); x = to_f32(t.file.read(t.at, rows * t.cols * (t.size // t.count)), t.kind).reshape(rows, t.cols)[:, :cols].copy(); w = np.exp(rng.normal(0, 1.5, cols)).astype(F)
        for kind in ("Q8_0", "Q4_0", "Q5_0", "Q4_1", "Q5_1"):
            for weighted in (False, True):
                for b in ("on", "off"):
                    raw = quantize(kind, x, w if weighted else None, b); q, d, m = judge.unpack(kind, raw); X = x.reshape(q.shape).astype(np.float64); d = d.astype(np.float64)[..., None]; m = 0. if m is None else m.astype(np.float64)[..., None]; v = q.astype(np.float64) - {"Q8_0": 0 if q.dtype.kind == "i" else 128, "Q4_0": 8, "Q5_0": 16, "Q4_1": 0, "Q5_1": 0}[kind]
                    lo, hi = {"Q8_0": (-128, 127), "Q4_0": (-8, 7), "Q5_0": (-16, 15), "Q4_1": (0, 15), "Q5_1": (0, 31)}[kind]; e = d * v - m - X; live = np.broadcast_to(d != 0, e.shape); cut = ((v == lo) & (e * np.sign(d) > 0)) | ((v == hi) & (e * np.sign(d) < 0))
                    width = 2. ** -11 * (np.abs(X + m) + np.abs(m)) + (np.abs(d) < 2. ** -14) * 2. ** -25 * (np.abs(v) + 1)      # the documented width of Assay 0.2.5: 2^-11 (|ideal level| step + |offset|), and an absolute part for tiny scales
                    k = kind + (", importance weights" if weighted else ""); c = out.setdefault(k, dict(integers=0, over_half_a_step=0, beyond_the_width=0, largest_error_in_steps=0., blocks=0, rule_of_this_project=0)); over = (np.abs(e) > np.abs(d) / 2) & live & ~cut; bad = over & (np.abs(e) > np.abs(d) / 2 + width)
                    c["integers"] += X.size; c["blocks"] += len(raw); c["over_half_a_step"] += int(over.sum()); c["beyond_the_width"] += int(bad.sum()); r = judge.gguf_blocks(kind, raw, x.reshape(-1, GGUF[kind][1]), True); c["rule_of_this_project"] += int(r["wrong"].sum() + r["odd"].sum())
                    if over.any(): c["largest_error_in_steps"] = max(c["largest_error_in_steps"], float((np.abs(e) / np.abs(np.where(d == 0, 1, d)))[over].max()))
        for kind in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
            for weighted in (False, True):
                for b in ("on", "off"):
                    raw = quantize(kind, x, w if weighted else None, b); q, d, m = judge.unpack(kind, raw); X = x.reshape(q.shape).astype(np.float64); d = d.astype(np.float64)[..., None]; m = 0. if m is None else m.astype(np.float64)[..., None]; v = q.astype(np.float64) if kind in ("Q2_K", "Q4_K", "Q5_K") else q.astype(np.float64) - {"Q3_K": 4, "Q6_K": 32}[kind]
                    lo, hi = {"Q2_K": (0, 3), "Q3_K": (-4, 3), "Q4_K": (0, 15), "Q5_K": (0, 31), "Q6_K": (-32, 31)}[kind]; e = d * v - m - X; over = 2 * np.abs(e) > np.abs(d); live = np.broadcast_to(d != 0, over.shape)
                    cut = ((v == lo) & (e * np.sign(d) > 0)) | ((v == hi) & (e * np.sign(d) < 0))      # the integer is at the end of the range and the weight lies beyond it
                    k = kind + (", importance weights" if weighted else ""); c = out.setdefault(k, dict(integers=0, over_half_a_step=0, largest_excess=0., blocks=0, rule_of_this_project=0)); bad = over & live & ~cut; c["integers"] += X.size; c["blocks"] += len(raw); c["over_half_a_step"] += int(bad.sum())
                    if bad.any(): c["largest_excess"] = max(c["largest_excess"], float((np.abs(e) / np.abs(np.where(d == 0, 1, d)) - .5)[bad].max()))
                    c["rule_of_this_project"] += int(judge.gguf_blocks(kind, raw, x.reshape(-1, 256), False)["wrong"].sum())
    print(name, f"{time.time() - t0:.0f}s", {k: (c["over_half_a_step"], c.get("beyond_the_width"), c["rule_of_this_project"]) for k, c in out.items()}, flush=True); json.dump({name: out}, open(f"results/k_{name}.json", "w"), indent=1)
