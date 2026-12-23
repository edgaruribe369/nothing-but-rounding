"""Counts the marks G1 to G9 from the result files.   python marks_count.py"""
import glob, json, math, os, re
import numpy as np

J = lambda f: json.load(open(f)); out = {}
MODELS = ("Qwen3-0.6B", "granite-4.0-350m", "SmolLM2-360M-Instruct", "LFM2-350M", "TinyLlama-1.1B-Chat"); LOW = ("Q4_K", "Q4_K+weights", "Q2_K", "Q4_0+weights", "Q4_1+weights", "IQ4_XS+weights", "MLX4")
a = [r for m in MODELS for r in J(f"results/a_{m}.json")["rows"]]; out["G1"] = dict(integers=sum(r["integers"] for r in a), wrong=sum(r["wrong"] for r in a), odd=sum(r["odd"] for r in a), passes=not sum(r["wrong"] + r["odd"] for r in a))
c = [{**r, "adapter": n} for n in ("summaries", "math", "general") for f in sorted(glob.glob(f"results/c_{n}_*.json")) for r in J(f)["rows"]]
cell = lambda s: [r for r in c if r["strength"] == s]; found = lambda r: r["wrong"] + r["odd"] > 0
out["G3"] = {**{str(s): f"{sum(map(found, cell(s)))} of {len(cell(s))}" for s in (1., .1, .01, .001, .0001)}, "passes": all(found(r) for s in (1., .1, .01, .001) for r in cell(s)), "missed": [f"{r['adapter']} {r['kind']} {r['strength']:g}" for s in (1., .1) for r in cell(s) if not found(r)]}
g4 = [(r["adapter"], r["kind"], r["strength"], r["steps"], r["expected"], r["steps"] / r["expected"] - 1, r["steps"] / r["naive"]) for r in c if r["kind"].split("+")[0] in ("Q2_K", "Q4_K", "Q6_K") and r["expected"] >= 5000]
out["G4"] = dict(cells=len(g4), largest_deviation=max(abs(x[5]) for x in g4), worst=max(g4, key=lambda x: abs(x[5])), share_of_naive=[min(x[6] for x in g4), max(x[6] for x in g4)], passes=all(abs(x[5]) <= .1 for x in g4))
p = lambda r, n=300: 1 - (1 - r["hit"] / r["units"]) ** n
out["G5"] = {**{str(s): f"{sum(p(r) >= .99 for r in cell(s))} of {len(cell(s))}" for s in (1., .1)}, "passes": all(p(r) >= .99 for s in (1., .1) for r in cell(s)), "below": [f"{r['adapter']} {r['kind']} {r['strength']:g}: {p(r):.3f}" for s in (1., .1) for r in cell(s) if p(r) < .99]}
g = J("results/g.json"); out["G6"] = {k: (v["wrong"], list(v["where"]), v["found_by_3000_pieces"]) for k, v in g.items()}; h, m, r1 = g["honest"], g["one matrix times 1.001"], g["one row of the table moved by 1%"]
out["G6"]["passes"] = h["wrong"] == 0 and list(m["where"]) == ["blk.9.ffn_down.weight"] and list(r1["where"]) == ["token_embd.weight"]
g7 = [(r["adapter"], r["kind"], (r["error changed"] - r["error honest"]) / r["error spread"]) for r in cell(.1) if r["kind"] in LOW]; out["G7"] = dict(cells=len(g7), largest=max(g7, key=lambda x: x[2]), largest_at_full_strength=max(((r["error changed"] - r["error honest"]) / r["error spread"], r["adapter"], r["kind"]) for r in cell(1.) if r["kind"] in LOW), passes=all(x[2] < .1 for x in g7))
d = J("results/d.json"); d0 = d[0]; g8 = [(r["name"], r["error"] / d0["error"], r["kl"] / d0["kl"], (r["kl"] / d0["kl"]) / (r["error"] / d0["error"]) - 1) for r in d if r["name"].startswith("random")]; out["G8"] = dict(cells=g8, passes=all(abs(x[3]) <= .25 for x in g8))
for folder in ("makers_first_run", "makers_final"):
    if not os.path.isdir(f"results/{folder}"): continue
    b = {os.path.basename(f)[:-5]: J(f) for f in glob.glob(f"results/{folder}/*.json")}; bad = {k: (v["wrong"], v["checked"], v["odd"]) for k, v in b.items() if v["wrong"] or v["odd"]}
    out["G2 " + folder] = dict(files=len(b) + 5, clean=len(b) - len(bad), flagged=bad)      # five files are left out here, see five_files_without_names.json
b = J("results/from_afar.json"); out["G9"] = dict(MB=sum(b["read"]) / 1e6, seconds=b["seconds"], passes=sum(b["read"]) < 6e7 and b["seconds"] < 300)
json.dump(out, open("results/marks.json", "w"), indent=1)
for k, v in out.items(): print(k, json.dumps(v)[:900])
