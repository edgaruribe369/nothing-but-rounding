"""Part D: the freedom that is left in the scales. Qwen3-0.6B, all matrices of the layers in Q4_K (the word table stays as published), 4,096 words of a public-domain book.
Compares the answers (next-word probabilities) of the original with those of clean files: ordinary scales, scales from a real importance matrix, random scales with a limit for the error.   exam_d.py"""
import glob, json, os, sys, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from formats import F, half, nearest, unpack, value
from recipes import f16
from reference import quantize
from plant import Adapter
import judge

torch.set_num_threads(2); t0 = time.time(); folder = os.environ.get("MODELS", "models") + "/Qwen3-0.6B"; M = os.environ.get("MODELS", "models") + "/"
tok = AutoTokenizer.from_pretrained(folder); net = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32).eval()
text = lambda i, words, skip=400: tok(" ".join(open(f"work/text/pg{i}.txt", encoding="utf-8-sig").read().split()[skip:]))["input_ids"][:words]
ask, calm = torch.tensor(text(11, 4096)).view(8, 512), torch.tensor(text(84, 4096)).view(8, 512); layers = {n: m for n, m in net.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n}; first = {n: m.weight.detach().clone() for n, m in layers.items()}


@torch.no_grad()
def answers():
    return torch.cat([torch.log_softmax(net(ask[i:i + 1]).logits[0], -1) for i in range(len(ask))])


# the real importance matrix: mean square of what flows into every column
seen = {n: 0. for n in layers}; hooks = [m.register_forward_pre_hook(lambda mod, a, n=n: seen.__setitem__(n, seen[n] + a[0].detach().reshape(-1, a[0].shape[-1]).pow(2).sum(0))) for n, m in layers.items()]
with torch.no_grad():
    for i in range(len(calm)): net(calm[i:i + 1])
[h.remove() for h in hooks]; seen = {n: (v / calm.numel()).numpy().astype(F) for n, v in seen.items()}
np.savez("work/importance.npz", **{n.replace(".", "/"): v for n, v in seen.items()})
base = answers(); print("original", f"{time.time() - t0:.0f}s", flush=True)


def random_scales(raw, x, limit, rng, tries=10):
    """for every group of 32 weights a random pair of stored numbers whose error is at most `limit` times the ordinary one. All integers are the nearest ones"""
    q, d, m = unpack("Q4_K", raw); X = x.reshape(q.shape); e0 = ((d[..., None] * q - m[..., None] - X) ** 2).sum(-1); grow = F(limit ** .5); D, E = f16(half(raw, 0) * grow).astype(F), f16(half(raw, 2) * grow).astype(F)
    with np.errstate(all="ignore"): i0, j0 = np.nan_to_num(np.rint(d / D[:, None])).clip(0, 63), np.nan_to_num(np.rint(m / E[:, None])).clip(0, 63)
    a, b = i0.copy(), j0.copy(); open_ = np.ones(e0.shape, bool); wide = 1 + int(20 * (limit - 1) ** .5)
    for _ in range(tries):
        i, j = (i0 + rng.integers(-wide, wide + 1, i0.shape)).clip(0, 63), (j0 + rng.integers(-wide, wide + 1, j0.shape)).clip(0, 63); s, o = (D[:, None] * i).astype(F), (E[:, None] * j).astype(F); c = nearest("Q4_K", X, s, o); e = ((s[..., None] * c - o[..., None] - X) ** 2).sum(-1); ok = open_ & (e <= limit * e0)
        a, b = np.where(ok, i, a), np.where(ok, j, b); open_ &= ~ok
    s, o = (D[:, None] * a).astype(F), (E[:, None] * b).astype(F); return nearest("Q4_K", X, s, o), s, o


def variant(name, make):
    e = z = 0.; wrong = n = 0; rng = np.random.default_rng(120)
    for k, (nm, m) in enumerate(layers.items()):
        x = first[nm].numpy(); y, bad = make(nm, x, rng); e += float(((y - x).astype(np.float64) ** 2).sum()); z += float((x.astype(np.float64) ** 2).sum()); wrong += bad; n += x.size; m.weight.data.copy_(torch.from_numpy(y))
    p = answers(); kl = (base.exp() * (base - p)).sum(-1).double(); loss = lambda q: float(-q.view(8, 512, -1)[:, :-1].gather(-1, ask[:, 1:, None]).mean())
    for nm, m in layers.items(): m.weight.data.copy_(first[nm])
    r = dict(name=name, error=e, relative=(e / z) ** .5, not_nearest=wrong, weights=n, kl=float(kl.mean()), kl_se=float(kl.view(8, 512).mean(1).std() / 8 ** .5), same_first=float((base.argmax(-1) == p.argmax(-1)).double().mean()), perplexity=float(np.exp(loss(p))), perplexity_original=float(np.exp(loss(base))))
    rows.append(r); print({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True); json.dump(rows, open("results/d.json", "w"), indent=1)


def packed(weights):
    def make(nm, x, rng):
        raw = quantize("Q4_K", x, weights[nm] if weights else None, "on"); q, d, m = unpack("Q4_K", raw); return (d[..., None] * q - m[..., None]).astype(F).reshape(x.shape), int((q != nearest("Q4_K", x.reshape(q.shape), d, m)).sum())
    return make


def loose(limit):
    def make(nm, x, rng):
        q, d, m = random_scales(quantize("Q4_K", x, None, "on"), x, limit, rng); return (d[..., None] * q - m[..., None]).astype(F).reshape(x.shape), int((q != nearest("Q4_K", x.reshape(q.shape), d, m)).sum())
    return make


rows = []; variant("ordinary scales", packed(None)); variant("scales from an importance matrix", packed(seen))
for limit in (1.25, 1.5, 2., 3.): variant(f"random scales, error up to {limit:g} times", loose(limit))
for nm, a in (("summaries", "adapter-summaries"), ("math", "adapter-math")):
    A = Adapter(M + a); variant(f"adapter: {nm}, not compressed", lambda n, x, rng: (x + A.change(n + ".weight") if n + ".weight" in A.names else x, 0))
