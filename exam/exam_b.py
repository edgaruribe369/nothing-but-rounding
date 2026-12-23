"""Part B: compressed files that the maker of the original published. 3,000 random pieces of each, read over the internet.   exam_b.py [part of a name]"""
import json, os, sys, time
from genuine import check, show

LOCAL = os.environ.get("MODELS", "models") + "/"
G = lambda repo, stem, kinds: [f"{repo}/{stem}{k}.gguf" for k in kinds.split()]
LIST = [("Qwen/Qwen3-0.6B", G("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-", "Q8_0") + ["Qwen/Qwen3-0.6B-MLX-4bit", "Qwen/Qwen3-0.6B-MLX-6bit", "Qwen/Qwen3-0.6B-MLX-8bit", "Qwen/Qwen3-0.6B-FP8"]),
        ("ibm-granite/granite-4.0-350m", G("ibm-granite/granite-4.0-350m-GGUF", "granite-4.0-350m-", "bf16 Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_0 Q4_1 Q4_K_S Q4_K_M Q5_0 Q5_1 Q5_K_S Q5_K_M Q6_K Q8_0")),
        ("LiquidAI/LFM2-350M", G("LiquidAI/LFM2-350M-GGUF", "LFM2-350M-", "F16 Q4_0 Q4_K_M Q5_K_M Q6_K Q8_0")),
        ("HuggingFaceTB/SmolLM2-360M-Instruct", G("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF", "smollm2-360m-instruct-", "q8_0")),
        ("allenai/OLMo-2-0425-1B-Instruct", G("allenai/OLMo-2-0425-1B-Instruct-GGUF", "OLMo-2-0425-1B-Instruct-", "F16 Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_0 Q4_K_S Q4_K_M Q5_0 Q5_K_S Q5_K_M Q6_K Q8_0")),
        ("tiiuae/Falcon3-1B-Instruct", G("tiiuae/Falcon3-1B-Instruct-GGUF", "Falcon3-1B-Instruct-", "f16 q2_k q3_k_m q4_0 q4_k_m q5_0 q5_k_m q6_k q8_0")),
        ("Qwen/Qwen3-4B", G("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-", "Q4_K_M Q5_0 Q5_K_M Q6_K Q8_0")), ("Qwen/Qwen3-8B", G("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-", "Q4_K_M")),
        ("microsoft/Phi-3-mini-4k-instruct", G("microsoft/Phi-3-mini-4k-instruct-gguf", "Phi-3-mini-4k-instruct-", "q4"))]
OUT = os.environ.get("OUT", "results/b"); os.makedirs(OUT, exist_ok=True)
for original, copies in LIST:
    for c in copies:
        if len(sys.argv) > 1 and sys.argv[1] not in c: continue
        f = f"{OUT}/{c.split('/')[-1]}.json"
        if os.path.exists(f): continue
        try: r = check(original, c, 3000, 120)
        except Exception as e: print(c, "FAILED", type(e).__name__, str(e)[:150], flush=True); continue
        json.dump(r, open(f, "w"), indent=1); kinds = {}
        for t in r["tensors"].values():
            if t["checked"] and t["kind"] != "F32": k = kinds.setdefault(t["kind"], [0] * 6); k[0] += t["checked"]; k[1] += t["wrong"]; k[2] += t["odd"]; k[3] += t["units"]; k[4] += t["plain"]; k[5] += t["tie"]
        print(f"{c.split('/')[-1]:42s} {r['verdict']:21s} wrong {r['wrong']:,} of {r['checked']:,} odd {r['odd']} open {len(r['open'])} source {r['source'][:14]} | " + " ".join(f"{k}: {v[1]}/{v[0]} plain {v[4] / v[3]:.3f} ties {v[5]}" for k, v in kinds.items()) + f" | {'; '.join(k + ' ' + v[:60] for k, v in r['small'].items() if not v.startswith('same'))} | {sum(r['read']) / 1e6:.0f} MB {r['seconds']:.0f}s", flush=True)
