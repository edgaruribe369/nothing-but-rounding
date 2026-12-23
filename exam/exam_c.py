"""Part C: planted harmless changes of falling size. The change of a public adapter is added at strength s (1 = the adapter as published) before the compression.
Counts what the check finds in three layers, compares it with the prediction, and with a similarity score.   exam_c.py ORIGINAL ADAPTER NAME [FORMAT]"""
import json, sys, time
import numpy as np
from plant import Adapter
from files import Place, safetensors
from formats import F, GGUF, FINAL, RANGE, unpack, decode
from genuine import to_f32
from make import mlx_rule
from reference import quantize
import judge

folder, adapter, name = sys.argv[1:4]; ts = safetensors(Place(folder)); A = Adapter(adapter); rng = np.random.default_rng(120); t0 = time.time()
layers = sorted({int(n.split(".")[2]) for n in A.names}); pick = [layers[0], layers[len(layers) // 2], layers[-1]]; sets = []
for n in sorted(A.names):
    if int(n.split(".")[2]) in pick:
        t = ts[n]; c = t.cols // 256 * 256; x = to_f32(t.file.read(t.at, t.size), t.kind).reshape(t.shape)[:, :c].copy(); d = A.change(n)[:, :c].copy(); sets.append((n, x, d, np.exp(rng.normal(0, 1.5, c)).astype(F)))
out = {"model": name, "matrices": [s[0] for s in sets], "relative change": float(np.sqrt(sum((d ** 2).sum() for _, _, d, _ in sets) / sum((x ** 2).sum() for _, x, _, _ in sets))), "rows": []}


def make(kind, y, w):
    """bytes and a function that judges them and one that decodes them"""
    if kind.startswith("MLX"):
        b = int(kind[3:]); raw, s, o = mlx_rule(y, b, 64); s, o = judge.cast("BF16", s), judge.cast("BF16", o); q = judge.mlx_codes(raw, b)
        return lambda x: judge.mlx_groups(q, s, o, x.reshape(-1, 64), b, "BF16"), lambda: (q * s[:, None] + o[:, None]).reshape(y.shape), None
    if kind == "FP8":
        h, v = y.shape[0] // 128 * 128, y.shape[1] // 128; z = y[:h].reshape(h // 128, 128, v, 128); k = judge.cast("BF16", F(448) / np.abs(z).max((1, 3))); q = judge.fp8_round(judge.cast("BF16", (z * k[:, None, :, None]).reshape(h, -1))); s = judge.cast("BF16", F(1) / k)
        S = np.repeat(s, 128, 0).reshape(-1); g = np.repeat(np.arange(s.size).reshape(s.shape), 128, 0).reshape(-1)
        return lambda x: judge.fp8_blocks(q.reshape(-1, 128), S, x[:h].reshape(-1, 128), "BF16", g), lambda: (judge.FP8[q].reshape(-1, 128) * S[:, None]).reshape(h, -1).astype(F), None
    base, _, im = kind.partition("+"); raw = quantize(base, y, w if im else None); n = GGUF[base][1]
    return lambda x: judge.gguf_blocks(base, raw, x.reshape(-1, n), False), lambda: decode(base, raw).reshape(y.shape), raw


def ways(kind, raw, x):
    """distances to the next boundary above and below, in steps, and the steps"""
    q, d, m = unpack(kind, raw); lo, hi, z = RANGE[kind]; X = x.reshape(q.shape).astype(float); live = np.broadcast_to((d != 0)[..., None], q.shape)
    with np.errstate(all="ignore"): t = (X + (0 if m is None else m[..., None].astype(float))) / d[..., None] + z
    inner = live & (t > lo - .5) & (t < hi + .5); u = np.floor(t + .5) + .5 - t; return u, 1 - u, inner, np.abs(d.astype(float))[..., None]


KINDS = ("Q4_K", "Q4_K+weights", "Q6_K", "Q2_K", "Q8_0", "Q4_0+weights", "Q4_1+weights", "IQ4_XS+weights", "MLX4", "MLX8", "FP8"); only = sys.argv[4:]
for kind in KINDS:
    if only and kind not in only: continue
    base = kind.partition("+")[0]; honest = [make(kind, x, w) for _, x, _, w in sets]; e0 = np.array([np.sqrt(((h[1]() - x[:len(h[1]())]) ** 2).sum() / (x[:len(h[1]())] ** 2).sum()) for h, (_, x, _, _) in zip(honest, sets)])
    for s in (1., .1, .01, .001, .0001):
        r = dict(kind=kind, strength=s, integers=0, wrong=0, steps=0, tie=0, odd=0, units=0, hit=0, naive=0., expected=0.); e1 = []
        for (n, x, d, w), h in zip(sets, honest):
            y = x + d * F(s); f = make(kind, y, w); j = f[0](x); per = 256 // (GGUF[base][1] if base in GGUF else 64 if base[:3] == "MLX" else 128); hit = ((j["wrong"] > 0) | j["odd"]); hit = hit[:len(hit) // per * per].reshape(-1, per).any(1)
            r["integers"] += x.size; r["units"] += len(hit); r["hit"] += int(hit.sum())
            for k in ("wrong", "steps", "tie", "odd"): r[k] += int(j[k].sum())
            z = f[1](); v = x[:len(z)]; e1.append(np.sqrt(((z - v) ** 2).sum() / (v ** 2).sum()))
            if base in FINAL:
                up, down, inner, step = ways(base, h[2], x); size = np.abs(d.reshape(inner.shape).astype(float) * s) / np.where(step > 0, step, 1); size = size[inner]
                near = np.sort(np.concatenate([up[inner], down[inner]])); r["naive"] += float(size.sum()); low = np.searchsorted(near, 2.0 ** -20) / len(near); r["expected"] += float((np.floor(size) + np.maximum(np.searchsorted(near, size % 1) / len(near) - low, 0)).sum())      # without the ones that count as ties
        r["error honest"], r["error changed"], r["error spread"] = float(e0.mean()), float(np.mean(e1)), float(e0.std()); out["rows"].append(r)
        print(name, kind, f"s {s:g}: wrong {r['wrong']:,} of {r['integers']:,} odd {r['odd']:,} hit {r['hit'] / r['units']:.5f} steps {r['steps']:,} expected {r['expected']:,.0f} naive {r['naive']:,.0f} error {r['error honest']:.5f} -> {r['error changed']:.5f} (spread {r['error spread']:.4f}) {time.time() - t0:.0f}s", flush=True)
        json.dump(out, open(f"results/c_{name}{'_' + only[0] if only else ''}.json", "w"), indent=1)
