"""Time of the complete check of a whole file, without and with the comparison of the scales. granite-4.0-350m in Q4_K, ordinary recipe, build with fused arithmetic.   exam_t.py"""
import json, os
from genuine import check
from make import gguf_copy
S = os.environ.get("MODELS", "models") + "/granite-4.0-350m"; f = "work/t.gguf"; gguf_copy(S, f, "Q4_K", None, None); out = {}
for name, scales in (("integers only", False), ("integers and scales", True)):
    r = check(S, f, 0, 0, scales); out[name] = {k: r[k] for k in ("integers", "wrong", "checked", "scales explained", "largest block error", "ordinary", "seconds")}; print(name, out[name], flush=True)
os.remove(f); json.dump(out, open("results/t.json", "w"), indent=1)
