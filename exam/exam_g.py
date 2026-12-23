"""Mark G6: small local changes in whole files. granite-4.0-350m, Q4_K with importance weights: honest, one matrix times 1.001, one row of the word table moved by 1% toward its neighbor.   exam_g.py"""
import json, os, sys, time, zlib
import numpy as np
from formats import F
from genuine import check
from make import gguf_copy

S = os.environ.get("MODELS", "models") + "/granite-4.0-350m"; t0 = time.time(); out = json.load(open("results/g.json")) if os.path.exists("results/g.json") else {}
weights = lambda n, c: np.exp(np.random.default_rng([120, zlib.crc32(n.encode())]).normal(0, 1.5, c)).astype(F)
matrix, table, row = "model.layers.9.shared_mlp.output_linear.weight", "model.embed_tokens.weight", 5000


def scaled(n, x): return x * F(1.001) if n == matrix else x
def moved(n, x):
    if n != table: return x
    y = x.copy(); y[row] += F(.01) * (x[row + 1] - x[row]); return y


for name, change in (("honest", None), ("one matrix times 1.001", scaled), ("one row of the table moved by 1%", moved)):
    if len(sys.argv) > 1 and sys.argv[1] not in name: continue
    f = f"work/g_{sys.argv[1] if len(sys.argv) > 1 else 'x'}.gguf"; gguf_copy(S, f, "Q4_K", weights, change); r = check(S, f, 0, 0, False); s = [check(S, f, 3000, k, False) for k in range(5)]
    out[name] = dict(integers=r["integers"], wrong=r["wrong"], checked=r["checked"], odd=r["odd"], where={k: t["wrong"] for k, t in r["tensors"].items() if t["wrong"] or t["odd"]}, small=r["small"], seconds=r["seconds"], found_by_3000_pieces=[x["wrong"] for x in s])
    print(name, out[name], f"{time.time() - t0:.0f}s", flush=True); json.dump(out, open("results/g.json", "w"), indent=1); os.remove(f)
