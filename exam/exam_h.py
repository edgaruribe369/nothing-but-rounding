"""The program as it is published, once more on files of the makers, with new random pieces (seed 121, 1,000 pieces). No mark.   exam_h.py"""
import glob, json, os
from genuine import check, show

Q = os.environ.get("MODELS", "models") + "/Qwen3-0.6B"; O = os.environ.get("MODELS", "models") + "/"
LIST = [(Q, "Qwen/Qwen3-0.6B-MLX-8bit"), (O + "granite-4.0-350m", "ibm-granite/granite-4.0-350m-GGUF/granite-4.0-350m-Q4_K_M.gguf"), (O + "LFM2-350M", "LiquidAI/LFM2-350M-GGUF/LFM2-350M-Q4_K_M.gguf"),
        (O + "SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/smollm2-360m-instruct-q8_0.gguf"), ("allenai/OLMo-2-0425-1B-Instruct", "allenai/OLMo-2-0425-1B-Instruct-GGUF/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf"),
        ("tiiuae/Falcon3-1B-Instruct", "tiiuae/Falcon3-1B-Instruct-GGUF/Falcon3-1B-Instruct-q5_0.gguf"), ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q6_K.gguf"),
        ("microsoft/Phi-3-mini-4k-instruct@ff07dc01615f8113924aed013115ab2abd32115b", "microsoft/Phi-3-mini-4k-instruct-gguf/Phi-3-mini-4k-instruct-q4.gguf")]
out = json.load(open("results/h.json")) if os.path.exists("results/h.json") else {}
for a, b in LIST:
    n = b.split("/")[-1]
    if n in out: continue
    try: r = check(a, b, 1000, 121)
    except Exception as e: print(n, "FAILED", type(e).__name__, str(e)[:200], flush=True); continue
    out[n] = {k: r[k] for k in ("integers", "wrong", "checked", "odd", "scales explained", "largest block error", "ordinary", "places", "more rows", "not in the copy", "small", "read", "seconds")}; json.dump(out, open("results/h.json", "w"), indent=1)
    print(f"{n:42s} {r['integers']:21s} {r['wrong']:>7,} of {r['checked']:,} explained {r['scales explained']} worst {r['largest block error']:.3f} places {len(r['places'])} rows {len(r['more rows'])} left {len(r['not in the copy'])} MB {sum(r['read']) / 1e6:.1f} s {r['seconds']} | {r['small'].get('not compared', '')[:160]}", flush=True)
