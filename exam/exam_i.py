"""Extra test (no mark): does the maker's importance matrix explain the scales? Qwen3-0.6B, Q4_K, importance matrix measured on 4,096 words of a book (part D), real quantizer, both builds."""
import glob, json, os, sys
import numpy as np
from formats import F
from genuine import check
from make import gguf_copy, gguf_name, write_gguf

S = os.environ.get("MODELS", "models") + "/Qwen3-0.6B"; I = np.load("work/importance.npz"); w = {k.replace("/", ".") + ".weight": v for k, v in ((k, I[k]) for k in I.files)}
get = lambda n, c: w.get(n, np.ones(c, F)); out = {}
write_gguf("work/imatrix.gguf", {"general.type": "imatrix"}, [t for n, h in w.items() for t in ((gguf_name(n) + ".in_sum2", (1, len(h)), "F32", (h * F(16)).tobytes()), (gguf_name(n) + ".counts", (1, 1), "F32", F(16).tobytes()))])
for build in ("on", "off"):
    f = f"work/im_{build}.gguf"; gguf_copy(S, f, "Q4_K", get, None, build)
    for name, m in (("without the matrix", None), ("with the matrix", "work/imatrix.gguf")):
        r = check(S, f, 3000, 120, imatrix=m); t = [x for k, x in r["tensors"].items() if x["kind"] == "Q4_K" and "blk" in k]; out[f"{build}, {name}"] = dict(integers=r["integers"], wrong=r["wrong"], explained=sum(x["plain"] for x in t) / sum(x["units"] for x in t), blocks=sum(x["units"] for x in t)); print(build, name, out[f"{build}, {name}"], flush=True)
    os.remove(f)
json.dump(out, open("results/i.json", "w"), indent=1)
