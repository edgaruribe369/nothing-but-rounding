#!/usr/bin/env python3
"""genuine.py: does a compressed model file hold nothing but rounding of the official weights?

    python genuine.py ORIGINAL COPY                   check every integer (files on the disk)
    python genuine.py ORIGINAL COPY --blocks 3000     check random pieces; ORIGINAL and COPY may stay on the internet

ORIGINAL  folder with safetensors files, or a Hugging Face repository: owner/name or owner/name@revision
COPY      a .gguf file, a folder in MLX or FP8 format, or a repository: owner/name/file.gguf or owner/name

Needs Python 3.9 and numpy. Neither the recipe nor the calibration file of the maker is needed.
Exit code 0: nothing but rounding, and the scales are the ordinary ones too. 3: nothing but rounding, but the scales are the maker's choice
(for example with an importance matrix; see --imatrix). 1: something else is in the file. 2: a part could not be checked.
"""
import argparse, json, math, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from files import Place, Tensor, gguf, safetensors, WIDTH
from formats import CELL, F, FINAL, GGUF, bf16_to_f32, decode, f32_to_bf16
import judge
import small

PIECE = 256                                                       # weights in one random piece


def to_f32(raw, kind):
    if kind == "BF16": return bf16_to_f32(raw.reshape(-1).copy().view("<u2"))
    return raw.reshape(-1).copy().view({"F16": "<f2", "F32": "<f4", "F64": "<f8"}[kind]).astype(F)


class Partner:
    """which rows of the original belong to the rows of a tensor in the copy"""
    def __init__(self, parts, how="", perm=None): self.parts, self.how, self.perm = parts, how, perm      # parts: (tensor, first row, number of rows)

    @property
    def name(self): return self.parts[0][0].name + (f" and {len(self.parts) - 1} more" if len(self.parts) > 1 else "") + (f" ({self.how})" if self.how else "")

    @property
    def rows(self): return sum(p[2] for p in self.parts)

    def where(self, row):
        for t, first, n in self.parts:
            if row < n: return t, first + (int(self.perm[row]) if self.perm is not None else row)
            row -= n
        raise IndexError

    def read(self, places):
        """weights at (row, column, length); neighbors are read together"""
        jobs = {}
        for i, (row, col, n) in enumerate(places):
            t, r = self.where(row); w = WIDTH[t.kind]; jobs.setdefault(id(t.file), (t.file, []))[1].append((i, t.at + (r * t.cols + col) * w, n * w, t.kind))
        out = [None] * len(places)
        for f, js in jobs.values():
            for (i, _, _, kind), b in zip(js, f.many([(a, n) for _, a, n, _ in js])): out[i] = to_f32(b, kind)
        return out

    def rows_of(self, a, b, cols):
        """all weights of the rows a..b"""
        if self.perm is None:
            out, at = [], 0
            for t, first, n in self.parts:
                lo, hi = max(a - at, 0), min(b - at, n); at += n
                if lo < hi: w = WIDTH[t.kind]; out.append(to_f32(t.file.read(t.at + (first + lo) * t.cols * w, (hi - lo) * t.cols * w), t.kind).reshape(hi - lo, t.cols))
            return np.concatenate(out)[:, :cols]
        return np.stack(self.read([(r, 0, cols) for r in range(a, b)]))


def layer(name):
    m = re.search(r"(?:^|\.)(\d+)\.", name); return int(m[1]) if m else None


def heads(n, rows):
    """order of the rows in which converters of Llama models store queries and keys"""
    return np.arange(rows).reshape(n, 2, rows // n // 2).swapaxes(1, 2).reshape(-1)


def by_source(judge_blocks, x, fixes):
    """one result per source of the numbers (see SOURCES). A stop at 16 bits changes only a few very small weights, so only their blocks are judged again. x: (blocks, weights)"""
    first = judge_blocks(np.arange(len(x)), x); out = [first]
    for f in fixes[1:]:
        y = f(x); at = np.flatnonzero((y != x).any(1))
        if not len(at): out.append(first); continue
        again = judge_blocks(at, y[at]); r = {k: v.copy() for k, v in first.items()}
        for k in r: r[k][at] = again[k]
        out.append(r)
    return out


class Copy:
    """one tensor of the copy: how many weights share a scale, and how to read pieces of it"""
    weights = None                                                                                    # importance of the columns, if the user gives the maker's importance matrix
    def __init__(self, t): self.t, self.kind, self.shape, self.rows, self.cols, self.name = t, t.kind, t.shape, t.rows, t.cols, t.name
    unit = property(lambda s: GGUF[s.kind][1])
    known = property(lambda s: s.kind in GGUF and s.kind[:3] not in ("IQ1", "IQ2", "IQ3"))

    def pieces(self): return self.rows * -(-self.cols // PIECE)

    def place(self, i):
        per = -(-self.cols // PIECE); r, c = divmod(int(i), per); return r, c * PIECE, min(PIECE, self.cols - c * PIECE)

    def raw(self, places):
        _, n, size = GGUF[self.kind]
        return [b.reshape(-1, size) for b in self.t.file.many([(self.t.at + (r * self.cols + c) // n * size, k // n * size) for r, c, k in places])]

    def values(self, places): return [decode(self.kind, b).reshape(-1) for b in self.raw(places)]

    def band(self, a, b):
        """all weights of the rows a..b"""
        _, n, size = GGUF[self.kind]; w = self.cols // n * size; return decode(self.kind, np.array(self.t.file.read(self.t.at + a * w, (b - a) * w)).reshape(-1, size)).reshape(b - a, -1)

    def judge(self, places, xs, scales):
        """verdicts for random pieces, one line per piece"""
        raws = self.raw(places); n = GGUF[self.kind][1]; count = [len(b) for b in raws]
        if scales and self.weights is not None: scales = np.stack([self.weights[c:c + k] for _, c, k in places])
        r = judge.gguf_blocks(self.kind, np.concatenate(raws), np.concatenate(xs).reshape(-1, n), scales); at = np.concatenate([[0], np.cumsum(count)[:-1]])
        return {k: (np.logical_or if k == "odd" else np.logical_and if v.dtype == bool else np.add).reduceat(v, at) for k, v in r.items()}

    def all(self, partner, scales, rows, fixes):
        """goes through all rows, a few million weights at a time"""
        _, n, size = GGUF[self.kind]; step = max(1, (1 << 22) // self.cols); w = self.cols // n * size
        for a in range(0, rows, step):
            b = min(a + step, rows); raw = np.array(self.t.file.read(self.t.at + a * w, (b - a) * w)).reshape(-1, size); x = partner.rows_of(a, b, self.cols)
            h = np.tile(self.weights.reshape(-1, n), (b - a, 1)) if scales and self.weights is not None else None
            yield by_source(lambda at, y: judge.gguf_blocks(self.kind, raw[at], y, scales if h is None else h[at]), x.reshape(-1, n), fixes), x.size


class Mlx(Copy):
    """weights in the format of MLX: integers in one tensor, scales and offsets in two others"""
    unit, known = property(lambda s: s.group), True

    def __init__(self, t, s, b, group, bits):
        super().__init__(t); self.s, self.b, self.group, self.bits, self.kind = s, b, group, bits, f"MLX{bits}"; self.cols = t.cols * 32 // bits; self.shape = (*t.shape[:-1], self.cols)

    def pieces(self): return self.rows * (self.cols // self.group)
    def place(self, i): r, c = divmod(int(i), self.cols // self.group); return r, c * self.group, self.group

    def get(self, places):
        per, w = self.cols // self.group, WIDTH[self.s.kind]; at = [r * per + c // self.group for r, c, _ in places]; n = self.group * self.bits // 8
        q = self.t.file.many([(self.t.at + i * n, n) for i in at]); s = self.s.file.many([(self.s.at + i * w, w) for i in at]); b = self.b.file.many([(self.b.at + i * w, w) for i in at])
        return judge.mlx_codes(np.stack(q), self.bits), to_f32(np.stack(s), self.s.kind), to_f32(np.stack(b), self.b.kind)

    def values(self, places): q, s, b = self.get(places); return list(q.astype(F) * s[:, None] + b[:, None])

    def band(self, a, b):
        per, w, n = self.cols // self.group, WIDTH[self.s.kind], self.group * self.bits // 8; m = (b - a) * per; s, o = (to_f32(t.file.read(t.at + a * per * w, m * w), t.kind) for t in (self.s, self.b))
        q = judge.mlx_codes(np.array(self.t.file.read(self.t.at + a * per * n, m * n)).reshape(m, n), self.bits); return (q.astype(F) * s[:, None] + o[:, None]).reshape(b - a, -1)

    def judge(self, places, xs, scales):
        q, s, b = self.get(places); x = np.stack(xs); return judge.mlx_groups(q, s, b, x, self.bits, self.s.kind)

    def all(self, partner, scales, rows, fixes):
        per, w = self.cols // self.group, WIDTH[self.s.kind]; n = self.group * self.bits // 8; step = max(1, (1 << 22) // self.cols)
        for a in range(0, rows, step):
            k = min(a + step, rows) - a; m = k * per; raw = np.array(self.t.file.read(self.t.at + a * per * n, m * n)).reshape(m, n)
            s, b = (to_f32(t.file.read(t.at + a * per * w, m * w), t.kind) for t in (self.s, self.b)); x = partner.rows_of(a, a + k, self.cols); q = judge.mlx_codes(raw, self.bits)
            yield by_source(lambda at, y: judge.mlx_groups(q[at], s[at], b[at], y, self.bits, self.s.kind), x.reshape(m, -1), fixes), x.size


class Fp8(Copy):
    """FP8 numbers with one scale per rectangle"""
    known = True

    def __init__(self, t, s):
        super().__init__(t); self.s = s; g = s.shape + (1,) * (2 - len(s.shape)) if s else (1, 1); self.high, self.wide = -(-self.rows // g[0]), -(-self.cols // g[1]); self.across = g[1]; self.kind = "FP8"
    unit = property(lambda s: s.high * s.wide)

    def scale(self): return to_f32(self.s.file.read(self.s.at, self.s.size), self.s.kind).reshape(-1, self.across) if self.s else np.ones((1, 1), F)
    def pieces(self): return self.rows * -(-self.cols // min(self.wide, PIECE))
    def place(self, i): n = min(self.wide, PIECE); r, c = divmod(int(i), -(-self.cols // n)); return r, c * n, min(n, self.cols - c * n)
    def raw(self, places): return self.t.file.many([(self.t.at + r * self.cols + c, n) for r, c, n in places])
    def values(self, places): s = self.scale(); return [(judge.FP8[b] * s[r // self.high, c // self.wide]).astype(F) for b, (r, c, _) in zip(self.raw(places), places)]

    def judge(self, places, xs, scales):
        s = self.scale(); kind = self.s.kind if self.s else "F32"; out = [judge.fp8_blocks(b[None], s[[r // self.high], [c // self.wide]], x[None], kind) for b, x, (r, c, _) in zip(self.raw(places), xs, places)]
        return {k: np.concatenate([o[k] for o in out]) for k in out[0]}

    def all(self, partner, scales, rows, fixes):
        s = self.scale()
        for a in range(0, rows, self.high):
            b = min(a + self.high, rows); raw = np.array(self.t.file.read(self.t.at + a * self.cols, (b - a) * self.cols)).reshape(b - a, self.cols); x = partner.rows_of(a, b, self.cols)
            r = judge.fp8_blocks(raw.reshape(-1, self.wide), np.tile(s[a // self.high], b - a), x.reshape(-1, self.wide), self.s.kind if self.s else "F32", np.tile(np.arange(s.shape[1]), b - a))
            if scales: r["plain"] = np.tile(fp8_plain(raw, x, s[a // self.high], self.wide, self.s.kind if self.s else "F32"), (b - a))
            yield [r] * len(fixes), x.size


class Gptq:
    """GPTQ rounds one column after the other and pushes every error on to the columns that follow, through one matrix that nobody publishes. So its integers are NOT the nearest ones,
    and the only things to say are: how many are, how far away the others lie, and how the total error compares with the smallest possible one"""
    known, kind = True, "GPTQ"

    def __init__(self, base, parts, bits):
        self.q, self.s, self.z, self.g = parts; self.name, self.bits = base + ".weight", bits; self.shape = self.rows, self.cols = self.q.cols, self.q.shape[0] * 32 // bits

    def unpack(self, t):
        """32-bit words that hold whole numbers of `bits` bits, lowest first, along the first (axis 0) or the last direction"""
        w = np.array(t.file.read(t.at, t.size)).view(np.uint32).reshape(t.shape); return np.stack([(w >> (self.bits * k)) & (2 ** self.bits - 1) for k in range(32 // self.bits)], -1).astype(np.int32)

    def judge(self, original):
        q = self.unpack(self.q).transpose(0, 2, 1).reshape(self.cols, self.rows); z = self.unpack(self.z).reshape(self.s.shape[0], -1)[:, :self.rows] + 1; at = np.array(self.g.file.read(self.g.at, self.g.size)).view(np.int32)
        s = to_f32(self.s.file.read(self.s.at, self.s.size), self.s.kind).reshape(self.s.shape)[at]; z = z[at]; x = to_f32(original.file.read(original.at, original.size), original.kind).reshape(original.shape).T
        with np.errstate(all="ignore"): best = np.clip(np.rint(np.nan_to_num(x / s)) + z, 0, 2 ** self.bits - 1)
        far = np.abs(q - best); e = [float(((s * (c - z) - x).astype(np.float64) ** 2).sum()) for c in (q, best)]; return dict(checked=int(x.size), nearest=float((far == 0).mean()), farthest=int(far.max()), beyond_one=int((far > 1).sum()), err=e[0], err0=e[1])


def fp8_plain(raw, x, s, wide, kind):
    """the ordinary recipe: the largest weight of the rectangle becomes 448, in 16-bit arithmetic, in one of the two usual ways (see judge.fp8_blocks). One answer per rectangle of a band of rows"""
    T = (lambda v: judge.cast(kind, np.asarray(v, F))) if kind in ("BF16", "F16") else (lambda v: np.asarray(v, F)); out = []
    for j in range(len(s)):
        y, q = x[:, j * wide:(j + 1) * wide], raw[:, j * wide:(j + 1) * wide]; big = np.abs(y).max()
        if big == 0: out.append(False); continue
        k = T(F(448) / big); out.append(any(way == s[j] and (judge.fp8_round(T(z).reshape(q.shape)) == q).all() for way, z in ((T(F(1) / k), (y * k).reshape(-1)), (T(big / F(448)), (y / s[j]).reshape(-1)))))
    return np.array(out)


def load_copy(place):
    """all tensors of the copy as Copy objects, its settings, and names of tensors that nobody can judge"""
    if place.only and place.only.endswith(".gguf") or (not place.only and not any(f.endswith(".safetensors") for f in place.files) and sum(f.endswith(".gguf") for f in place.files) == 1):
        name = place.only or next(f for f in place.files if f.endswith(".gguf")); m = re.search(r"-(\d+)-of-(\d+)\.gguf$", name); keys, ts = gguf(place.get(name))
        for k in range(1, int(m[2]) + 1) if m else ():                                                # a file in several parts: the settings are in the first one
            other = f"{name[:m.start()]}-{k:0{len(m[1])}d}-of-{m[2]}.gguf"
            if other != name: more, t = gguf(place.get(other)); ts.update(t); keys = more if k == 1 else keys
        return keys, [Copy(t) for t in ts.values()]
    ts = safetensors(place); conf = json.loads(place.small("config.json") or b"{}"); q = conf.get("quantization") or conf.get("quantization_config") or {}; out, used = [], set()
    for n, t in ts.items():
        base = n[:-len(".weight")] if n.endswith(".weight") else n
        if n.endswith(".qweight") and q.get("quant_method") == "gptq":
            b = n[:-len(".qweight")]; own = [ts.get(b + e) for e in (".qweight", ".scales", ".qzeros", ".g_idx")]
            if all(own): out.append(Gptq(b, own, q["bits"])); used |= {o.name for o in own}
            continue
        if t.kind == "U32" and base + ".scales" in ts:
            own = q.get(base) if isinstance(q.get(base), dict) else q; s, b = ts[base + ".scales"], ts.get(base + ".biases")
            if b is None: continue
            cols = s.shape[-1] * own["group_size"]; bits = t.cols * 32 // cols; out.append(Mlx(t, s, b, own["group_size"], bits)); used |= {n, s.name, b.name}
        elif t.kind == "F8_E4M3":
            s = next((ts[base + e] for e in (".weight_scale_inv", ".weight_scale", ".scale_weight") if base + e in ts), None); out.append(Fp8(t, s)); used |= {n} | ({s.name} if s else set())
    return conf, out + [Copy(t) for n, t in ts.items() if n not in used]


# usual names, GGUF -> Hugging Face. They only save time and make reports readable; the numbers decide
HINT = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "q_proj", "attn_k": "k_proj", "attn_v": "v_proj", "attn_output": "o_proj", "attn_q_norm": "q_norm", "attn_k_norm": "k_norm",
        "ffn_gate": "gate_proj", "ffn_up": "up_proj", "ffn_down": "down_proj", "token_embd": "embed_tokens", "output": "lm_head", "output_norm": "norm", "post_attention_norm": "post_attention_layernorm", "post_ffw_norm": "post_feedforward_layernorm"}


def likely(c):
    """the candidate with the usual name is tried first. This only saves time: the numbers decide"""
    p = c.name.split("."); w = HINT.get(p[-2] if len(p) > 1 else "", "?"); return lambda t: (t.name != c.name, t.name.split(".")[-2:] != [w, p[-1]], t.name)


def named(c, originals):
    """the original tensor whose numbers this name promises, if there is one with the usual name"""
    here = [t for t in originals.get(layer(c.name), []) if len(t.shape) == len(c.shape)]; same = [t.name for t in here if t.name == c.name]; p = c.name.split(".")
    if same or len(p) < 2 or (p[-2] == "ffn_norm" and any("pre_feedforward" in t.name for t in here)): return same[0] if same else None
    return next((t.name for t in here if t.name.split(".")[-2:] == [HINT.get(p[-2], "?"), p[-1]]), None)


def places(out):
    """Do the numbers stand where their names say? Three rules: the usual name, if there is one; one role has the same partner in all layers; one original tensor serves only one tensor of a layer"""
    role = lambda n: re.sub(r"(^|\.)\d+(?=\.)", r"\1N", n); partner, used, bad = {}, {}, {}
    for k, t in out["tensors"].items():
        if t["original"]: d = partner.setdefault(role(k), {}); d[role(t["original"])] = d.get(role(t["original"]), 0) + 1; used.setdefault(t["original"], []).append(k)
    for k, t in out["tensors"].items():
        if not t["original"]: continue
        d = partner[role(k)]; usual = t.get("by its name")
        if (usual and t["original"].split(" ")[0] != usual) or d[role(t["original"])] < max(d.values()) or (layer(k) is not None and len(used[t["original"]]) > 1): bad[k] = t["original"]
    return bad


def match(c, originals, conf, rng, gguf_file):
    """finds the original of a tensor by its content: the partner is the one whose numbers fit best. Names are not trusted"""
    if not c.known or c.count_ == 0: return None, 0.
    here = [t for t in originals.get(layer(c.name), []) if t.kind in ("BF16", "F16", "F32", "F64")]
    if len(c.shape) < 2:
        same = sorted((t for t in here if t.count == c.count_), key=likely(c)); best = (None, -1.); y = c.values([(0, 0, c.cols)])[0]
        for t in same:
            x = to_f32(t.file.read(t.at, t.size), t.kind); f = fit(y, x)
            if f > best[1]: best = (Partner([(t, 0, 1)]), f)
            if f > .9999: break
        return best if best[1] > .99 else usual([t for t in same], c, best)
    n = min(4, c.pieces()); picks = [c.place(i) for i in rng.choice(c.pieces(), n, replace=False)]; ys = c.values(picks); y = np.concatenate(ys); best = (None, -1.)
    for t in sorted(here, key=likely(c)):
        if t.cols != c.cols: continue
        if t.rows == c.rows: tries = [Partner([(t, 0, t.rows)])]
        elif t.rows > c.rows and t.rows % c.rows == 0: tries = [Partner([(t, k * c.rows, c.rows)], f"part {k + 1} of {t.rows // c.rows}") for k in range(min(t.rows // c.rows, 64))]
        elif min(t.rows, c.rows) > .9 * max(t.rows, c.rows) and layer(c.name) is None: tries = [Partner([(t, 0, min(t.rows, c.rows))], "table with another number of rows")]
        else: continue
        if gguf_file and layer(c.name) is not None and t.rows == c.rows:
            for h in {conf.get("num_attention_heads"), conf.get("num_key_value_heads")} - {None, 0}:
                if t.rows % (2 * h) == 0 and h > 1: tries.append(Partner([(t, 0, t.rows)], f"rows in the order of {h} heads", heads(h, t.rows)))
        def tell(p, picks, ys): ok = [i for i, (r, _, _) in enumerate(picks) if r < p.rows]; return fit(np.concatenate([ys[i] for i in ok]), np.concatenate(p.read([picks[i] for i in ok]))) if ok else 0.
        found = [(tell(p, picks, ys), -i, p) for i, p in enumerate(tries)]; top = max(f for f, _, _ in found); close = [x for x in found if x[0] > top - .01]
        if len(close) > 1 and top > .5:                                                              # several orders of the rows fit these few pieces: ask more
            more = [c.place(i) for i in rng.integers(0, c.pieces(), 24)]; yy = c.values(more); close = [(tell(p, more, yy), i, p) for _, i, p in close]
        f, _, p = max(close, key=lambda x: x[:2])
        if f > best[1] + 1e-9: best = (p, f)
        if best[1] > .97: break
    return best if best[1] > .9 else usual([t for t in here if t.shape == c.shape], c, best)


def usual(candidates, c, best):
    """nothing fits well: compare with the tensor that has the usual name, so that the report can say what has changed"""
    t = next((t for t in candidates if t.name == c.name or not likely(c)(t)[1]), None)
    return (Partner([(t, 0, t.rows)], "by its name"), best[1]) if t else best if best[1] > .5 else (None, best[1])


def fit(y, x):
    """1 = the same numbers, 0 = nothing in common"""
    y, x = y.astype(np.float64), x.astype(np.float64); s = (x * x).sum(); return 1. if s == 0 and (y == 0).all() else float(1 - ((y - x) ** 2).sum() / max(s, 1e-300)) ** .5 if s and ((y - x) ** 2).sum() < s else 0.


SOURCES = {"as published": None, "through half precision (f16)": lambda x: x.astype(np.float16).astype(F), "through bf16": lambda x: bf16_to_f32(f32_to_bf16(x)).reshape(x.shape)}


SUMS = ("checked", "units", "bad_units", "wrong", "tie", "steps", "plain", "odd", "err", "err0", "worst")


def importance(path):
    """an importance matrix of llama.cpp: tensor -> mean square of what flows into every column. Reads the GGUF form and the older one"""
    place = Place(path)
    if path.endswith(".gguf"):
        _, ts = gguf(place.get(place.only)); num = lambda t: to_f32(t.file.read(t.at, t.size), t.kind); out = {}
        for n, t in ts.items():
            if n.endswith(".in_sum2") and t.rows == 1: k = num(ts[n[:-7] + "counts"])[0]; out[n[:-8]] = num(t) / k if k > 0 else np.ones(t.cols, F)
        return out
    f = place.get(place.only); at, out = 4, {}; num = lambda at, code, n=1: np.array(f.read(at, 4 * n)).view(code)
    for _ in range(int(num(0, "<i4")[0])):
        k = int(num(at, "<i4")[0]); name = bytes(f.read(at + 4, k)).decode(); calls, n = num(at + 4 + k, "<i4", 2); out[name] = num(at + 12 + k, "<f4", int(n)) / F(max(int(calls), 1)); at += 12 + k + 4 * int(n)
    return out


def check(original, copy, blocks=0, seed=0, scales=True, full=(), threads=32, imatrix=None):
    """the whole examination. blocks: number of random pieces (0 = every integer), full: patterns of tensors that are read completely in any case, imatrix: the maker's importance matrix"""
    t0 = time.time(); A, B = Place(original), Place(copy); conf = json.loads(A.small("config.json") or b"{}"); conf = {**conf, **conf.get("text_config", {})}
    originals = {}; every = safetensors(A)
    for t in every.values(): originals.setdefault(layer(t.name), []).append(t)
    settings, parts = load_copy(B); is_gguf = "general.architecture" in settings; pool = ThreadPoolExecutor(threads if "web" in (A.kind, B.kind) else 1)
    each = lambda job, things: list(pool.map(job, things, range(len(things))))                                # every tensor has its own random numbers, so the result doesn't depend on the order
    out = {"compared scales": bool(scales), "importance matrix": imatrix, "original": f"{A.root}@{A.rev}" if A.kind == "web" else original, "copy": f"{B.root}@{B.rev}/{B.only or ''}" if B.kind == "web" else copy, "blocks": blocks, "seed": seed, "tensors": {}, "sources": {}}
    given = importance(imatrix) if imatrix else {}
    for c in parts:
        c.count_ = math.prod(c.shape)
        if c.kind in FINAL and c.name in given and len(given[c.name]) == c.cols: c.weights = given[c.name].astype(F)
    weak, parts = [c for c in parts if isinstance(c, Gptq)], [c for c in parts if not isinstance(c, Gptq)]
    found = each(lambda c, i: match(c, originals, conf, np.random.default_rng([seed, 1, i]), is_gguf), parts); todo, used = [], set()
    for c, (p, f) in zip(parts, found):
        row = out["tensors"][c.name] = dict(kind=c.kind, weights=c.count_, original=p.name if p else None, **{"by its name": named(c, originals)}, fit=round(f, 5), checked=0, wrong=0, tie=0, plain=0, units=0, bad_units=0, steps=0, odd=0, err=0., err0=0.)
        if p: todo.append((c, p, row)); used |= {q[0].name for q in p.parts}
        else: row["verdict"] = "no original found" if c.known else "format without a nearest rule"
    chosen = weak if not blocks else [weak[i] for i in sorted(np.random.default_rng([seed, 6]).choice(len(weak), min(8, len(weak)), replace=False))]         # formats without a nearest rule: whole matrices
    for c, r in zip(chosen, each(lambda c, i: c.judge(every[c.name]) if c.name in every and every[c.name].shape == c.shape else None, chosen)):
        if r: out.setdefault("weaker", {})[c.name] = r; used.add(c.name)
    out["without a nearest rule"] = len(weak); used |= {c.name for c in weak}
    big = [(c, p, r) for c, p, r in todo if len(c.shape) > 1 and c.count_ > 65536]; tiny = [(c, p, r) for c, p, r in todo if not (len(c.shape) > 1 and c.count_ > 65536)]
    # The maker may have started from the published numbers or from the same numbers after a stop at 16 bits. ONE of these sources has to explain the whole file
    fixes = [f or (lambda x: x) for f in SOURCES.values()]; total = {id(r): [dict.fromkeys(SUMS, 0) for _ in fixes] for _, _, r in todo}

    def add(row, rs, weights):
        for t, r in zip(total[id(row)], rs):
            t["checked"] += int(weights); t["units"] += len(r["wrong"]); t["bad_units"] += int((r["wrong"] > 0).sum())
            for k in ("wrong", "tie", "steps", "plain", "odd", "err", "err0"): t[k] += r[k].sum().item()
            fine = (r["err"] > r["err0"]) & (r["wrong"] == 0); t["worst"] = max(t["worst"], float(np.max(r["err"][fine] / np.maximum(r["err0"][fine], 1e-300))) if fine.any() else 1.)       # the block whose squared error is the largest multiple of the ordinary one

    def whole(j, i):                                                                                    # norms, offsets and other small parts: always completely
        c, p, row = j; rows = min(c.rows, p.rows)
        if c.kind == "F32":                                                                          # numbers in 32 bits may come from any of the sources, one tensor at a time
            y, x = c.band(0, rows).reshape(-1), p.rows_of(0, rows, c.cols).reshape(-1); w = min((y != f(x) for f in fixes), key=np.sum); add(row, [judge.answer(len(w), wrong=w.astype(np.int64), plain=~w)] * len(fixes), len(w)); return
        for rs, n in c.all(p, scales, rows, fixes): add(row, rs, n)
    each(whole, tiny)
    if blocks and big:
        n = np.array([c.pieces() * min(1, p.rows / c.rows) for c, p, _ in big]); share = np.random.default_rng([seed, 3]).multinomial(blocks, n / n.sum())

        def some(j, i):
            c, p, row, pl = j; xs = p.read(pl); rs = [c.judge(pl, xs, scales)]
            for f in fixes[1:]:
                ys = [f(x) for x in xs]; at = [k for k, (x, y) in enumerate(zip(xs, ys)) if (x != y).any()]; r = {k: v.copy() for k, v in rs[0].items()}
                if at and c.kind != "FP8":
                    again = c.judge([pl[k] for k in at], [ys[k] for k in at], scales)
                    for k in r: r[k][at] = again[k]
                rs.append(r)
            return row, rs, sum(q[2] for q in pl)
        jobs, complete = [], []
        for i, (c, p, row) in enumerate(big):
            if any(re.search(e, c.name) for e in full): complete.append((c, p, row)); continue
            pl = [q for q in map(c.place, np.random.default_rng([seed, 4, i]).integers(0, c.pieces(), share[i])) if q[0] < p.rows]; jobs += [(c, p, row, pl[k:k + 4]) for k in range(0, len(pl), 4)]
        done = each(some, jobs); [add(*r) for r in done]; out["random pieces"], hits = sum(len(rs[0]["wrong"]) for _, rs, _ in done), [sum(int(((rs[s]["wrong"] > 0) | rs[s]["odd"]).sum()) for _, rs, _ in done) for s in range(len(fixes))]
        each(whole, complete)
    else: each(whole, big)
    bad = [sum(t[s]["wrong"] + t[s]["odd"] for t in total.values()) for s in range(len(fixes))]; best = int(np.argmin(bad)); out["sources"], out["source"] = dict(zip(SOURCES, bad)), list(SOURCES)[best]
    if out.get("random pieces"): out["random bad"] = hits[best]
    for _, _, row in todo: row.update(total[id(row)][best])
    for c, p, row in todo:
        row["verdict"] = "not in the sample" if not row["checked"] else "changed" if row["wrong"] else "odd scales" if row["odd"] else "plain" if scales and row["plain"] == row["units"] else "clean"
        if p.rows < c.rows: row["note"] = f"{c.rows - p.rows} rows more than the original"
    # Some makers first multiply the columns of a matrix and divide the norm in front of it by the same numbers (AWQ and its relatives). The model stays the same, but the
    # weights are no longer the published ones. If a norm has changed, look whether its factors explain the matrices behind it.
    norms = [(c, p) for c, p, row in tiny if len(c.shape) == 1 and row["wrong"] and c.count_ > 1]; some_layers = sorted({layer(c.name) for c, _, r in big if r["verdict"] == "changed"} - {None}); some_layers = set(np.random.default_rng([seed, 7]).choice(some_layers, min(4, len(some_layers)), replace=False)) if some_layers else set()

    def reason(j, i):
        c, p, row = j
        if row["verdict"] != "changed" or layer(c.name) not in some_layers: return
        g = np.random.default_rng([seed, 5, i]); pl = [q for q in map(c.place, g.integers(0, c.pieces(), 8)) if q[0] < p.rows]; best = 1.

        def left(pl, factors):
            y = [(x * f).astype(np.float16).astype(F) for x, f in zip(p.read(pl), factors)]
            return float(c.judge(pl, y, False)["wrong"].sum() / sum(q[2] for q in pl)) if pl and all(np.isfinite(v).all() for v in y) else 1.
        for n, o in norms:
            if layer(n.name) == layer(c.name) and n.cols == c.cols:
                with np.errstate(all="ignore"): f = o.read([(0, 0, n.cols)])[0] / n.values([(0, 0, n.cols)])[0]
                best = min(best, left(pl, [f[k:k + m] for _, k, m in pl]))
        if best > .5 and hasattr(c, "band"):                                                          # the matrix behind another one: its columns times f, the rows of the other one divided by f
            for d, q, _ in big:
                if d is not c and layer(d.name) == layer(c.name) and d.rows == c.cols and d.rows != d.cols and hasattr(d, "band"):
                    f = []
                    for _, k, m in pl[:2]:
                        u, v = d.band(k, k + m).astype(float), q.rows_of(k, k + m, d.cols).astype(float); same = lambda v: (v * u).sum() ** 2 / max((v * v).sum(), 1e-300)
                        for n, o in norms:
                            if layer(n.name) == layer(d.name) and n.cols == d.cols:
                                with np.errstate(all="ignore"): w = v * (o.read([(0, 0, n.cols)])[0] / n.values([(0, 0, n.cols)])[0])
                                if np.isfinite(w).all() and same(w) > same(v): v = w
                        f.append(((v * v).sum(1) / np.where((v * u).sum(1) == 0, np.inf, (v * u).sum(1))).astype(F))
                    best = min(best, left(pl[:2], f))
        row["after the factors"] = best
    if norms: each(reason, big)
    told = [r["after the factors"] for _, _, r in big if "after the factors" in r]; out["rescaled"] = [sum(b < .1 for b in told), len(told)]
    out["small"] = small.compare(A, B, settings, conf, is_gguf)
    out["not in the copy"] = sorted(t for t in every if t not in used and not t.endswith((".inv_freq", ".masked_bias")) and not (t == "lm_head.weight" and conf.get("tie_word_embeddings")))
    out["read"] = [A.seen(), B.seen()]; out["seconds"] = round(time.time() - t0, 1); return verdict(out)


def verdict(out):
    ts = out["tensors"].values(); big = [t for t in ts if t["checked"]]; wrong = sum(t["wrong"] for t in big); n = sum(t["checked"] for t in big); units = sum(t["units"] for t in big); bad = sum(t["bad_units"] for t in big)
    open_ = [k for k, t in out["tensors"].items() if t["verdict"] in ("no original found", "format without a nearest rule")]; differ = [k for k, v in out["small"].items() if v.startswith("DIFFERENT")]
    out["wrong"], out["checked"], out["units"], out["bad_units"], out["open"] = wrong, n, units, bad, open_
    out["places"] = places(out); out["more rows"] = [k for k, t in out["tensors"].items() if "note" in t]; missing = out.get("not in the copy", [])
    out["odd"] = sum(t["odd"] for t in big); out["integers"] = "changed" if wrong else "wrong places" if out["places"] else "odd scales" if out["odd"] else "no nearest rule" if out.get("without a nearest rule") else "incomplete" if open_ or missing or out["more rows"] or not n else "nothing but rounding"
    seen = [t for t in big if t["kind"] not in CELL and not (t["kind"] == "FP8" and out["blocks"]) and t["kind"] not in ("F16", "BF16", "F32", "F64")]; units = sum(t["units"] for t in seen)     # formats whose recipe for the scales is known here
    scaled = [t for t in big if t["kind"] not in ("F16", "BF16", "F32", "F64")]
    out["scales explained"] = None if not out["compared scales"] or len(seen) < len(scaled) else sum(t["plain"] for t in seen) / units if units else 1.
    out["largest block error"] = max((t.get("worst", 1.) for t in seen), default=1.); out["ordinary"] = (out["scales explained"] or 0) > .95 and out["largest block error"] <= 2
    out["verdict"] = "changed" if differ else out["integers"]; return out


def show(out, every=False):
    kinds = {}
    for k, t in out["tensors"].items():
        g = kinds.setdefault(t["kind"], [0] * 9); g[7] += t["err"]; g[8] += t["err0"]; g[0] += 1; g[1] += t["checked"]; g[2] += t["wrong"]; g[3] += t["tie"]; g[4] += t["units"]; g[5] += t["plain"]; g[6] += t["weights"]
        if every or t["verdict"] in ("changed", "odd scales", "no original found", "format without a nearest rule"):
            print(f"  {k:42s} {t['kind']:7s} {t['verdict']:12s} {t['wrong']:>9,} of {t['checked']:>13,} integers not nearest   <- {t['original'] or '?'}" + (f"  [{t['note']}]" if "note" in t else ""))
    print(f"\n  {'format':8s}{'tensors':>8s}{'weights':>16s}{'checked':>16s}{'not nearest':>13s}{'ties':>7s}{'scales explained':>17s}{'error':>8s}")
    for k, g in kinds.items(): print(f"  {k:8s}{g[0]:8d}{g[6]:16,}{g[1]:16,}{g[2]:13,}{g[3]:7,}{(f'{100 * g[5] / g[4]:.1f}%' if g[4] else '-'):>17s}{(f'{(g[7] / g[8]) ** .5:.3f}' if g[8] else '-'):>8s}")
    print("  scales explained: blocks that are bit for bit what the ordinary recipe " + ("with the given importance matrix" if out["importance matrix"] else "without calibration") + " gives. error: distance from the original, 1 = as with that recipe")
    print("\n  small parts:"); [print(f"    {k:22s} {v}") for k, v in out["small"].items()]
    if out["not in the copy"]: print(f"    original tensors without a partner: {len(out['not in the copy'])} ({', '.join(out['not in the copy'][:3])}...)")
    print(f"\n  source: {out['source']};  read {out['read'][0] / 1e6:,.1f} MB of the original and {out['read'][1] / 1e6:,.1f} MB of the copy in {out['seconds']} s")
    print({"changed": f"\n  SOMETHING ELSE: {out['wrong']:,} of {out['checked']:,} checked integers are not the nearest ones.",
           "odd scales": f"\n  UNUSUAL SCALES: every integer comes from rounding the official weights, but in {out['odd']:,} of {out['units']:,} blocks the stored scale is not the one it was rounded with.",
           "wrong places": f"\n  WRONG PLACES: every integer comes from rounding official weights, but {len(out['places'])} tensors hold the numbers of another one: " + "; ".join(f"{k} holds {v}" for k, v in list(out["places"].items())[:3]) + ".",
           "incomplete": f"\n  INCOMPLETE: what was checked is nothing but rounding, but " + ", ".join(s for s in (f"{len(out['open'])} tensors of the copy have no partner in the original" if out["open"] else "", f"{len(out['not in the copy'])} tensors of the original are not in the copy" if out["not in the copy"] else "", f"{len(out['more rows'])} tensors have more rows than the original" if out["more rows"] else "") if s) + ".",
           "no nearest rule": f"\n  ONLY A WEAKER STATEMENT: {out.get('without a nearest rule')} matrices are in a format that pushes rounding errors on (GPTQ).",
           "nothing but rounding": f"\n  NOTHING BUT ROUNDING: all {out['checked']:,} checked integers are what rounding the official weights with the stored scales gives."}[out["integers"]])
    if out["integers"] == "nothing but rounding" and out["scales explained"] is None: print("  SCALES NOT COMPARED: for this format, or with these options, the check says nothing about them (see README: What the check cannot see).")
    if out["scales explained"] is not None and out["integers"] == "nothing but rounding":
        e = out["scales explained"]; how = "that the given importance matrix leads to" if out["importance matrix"] else "of the ordinary recipe"
        if out["ordinary"]: print(f"  SCALES EXPLAINED: {100 * e:.2f}% of the blocks have exactly the scales {how}. " + ("Nothing is left to the maker's choice." if e == 1 else f"Builds of llama.cpp with fused arithmetic differ in up to 3%. In the other blocks the squared error is at most {out['largest block error']:.2f} times the usual one."))
        else: print(f"  SCALES CHOSEN BY THE MAKER: {100 * e:.1f}% of the blocks have the scales {how}, and the squared error of a single block is up to {out['largest block error']:.1f} times the usual one. That is normal for files made with an importance matrix (up to about 5 times), but it leaves room (see README: What the check cannot see)." + ("" if out["importance matrix"] else " If the maker publishes the importance matrix, use --imatrix FILE."))
    if out.get("weaker"):
        w = out["weaker"].values(); n = sum(r["checked"] for r in w); print(f"  In {len(w)} of these matrices, read completely: {100 * sum(r['nearest'] * r['checked'] for r in w) / n:.1f}% of the integers are the nearest ones, none is more than {max(r['farthest'] for r in w)} steps away, and the error is {(sum(r['err'] for r in w) / sum(r['err0'] for r in w)) ** .5:.2f} times the smallest possible one.")
    if out.get("rescaled", [0])[0]: print(f"  A reason: somebody multiplied columns by factors and divided the norm or the matrix in front of them by the same factors (as AWQ does). That leaves the model as it is, but not its weights. Looked at four layers: in {out['rescaled'][0]} of {out['rescaled'][1]} changed matrices these factors explain more than 90% of the integers.")
    differ = [k for k, v in out["small"].items() if v.startswith("DIFFERENT")]
    if differ: print(f"  SMALL PARTS DIFFER: {', '.join(differ)}. Read the difference before you use the file.")
    if out.get("random pieces") and not out["random bad"]:
        print(f"  {out['random pieces']:,} random pieces of the large matrices were read, and all were clean. So with 95% certainty at most {100 * -math.log(.05) / out['random pieces']:.2f}% of all pieces differ. A few changed weights can't be excluded this way; the small parts were read completely.")
    if out["integers"] == "nothing but rounding": print("  This is no statement about quality: coarse rounding can still make a bad file. And it says nothing about the original itself.")


def versions(repo):
    """the versions of an original on Hugging Face that hold different weights, newest first: (revision, day, first line of the note)"""
    from files import web_json
    out, before = [], None
    for c in web_json(f"/api/models/{repo}/commits/main?limit=200"):
        ids = sorted((f["path"], f["lfs"]["oid"]) for f in web_json(f"/api/models/{repo}/tree/{c['id']}") if f["path"].endswith(".safetensors") and "lfs" in f)
        if ids and ids != before: out.append((c["id"], c["date"][:10], c["title"]))
        elif ids and out: out[-1] = (c["id"], c["date"][:10], c["title"])                                 # keep the commit that brought these weights
        before = ids or before
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("original"); p.add_argument("copy"); p.add_argument("--blocks", type=int, default=0, help="check this many random pieces instead of everything"); p.add_argument("--seed", type=int, default=None, help="for the choice of the pieces (default: a new one each time)")
    p.add_argument("--full", action="append", default=[], metavar="PATTERN", help="with --blocks: tensors that are read completely, for example embd"); p.add_argument("--no-scales", action="store_true", help="skip the comparison with the ordinary recipe for the scales (faster)")
    p.add_argument("--imatrix", metavar="FILE", help="importance matrix of the maker (GGUF or older form): are the scales the ones that it leads to?")
    p.add_argument("--versions", action="store_true", help="if integers have changed: try older versions of the original (Hugging Face)"); p.add_argument("--all", action="store_true", help="print every tensor"); p.add_argument("--json", metavar="FILE", help="write the whole result"); a = p.parse_args()
    try: out = check(a.original, a.copy, a.blocks, a.seed if a.seed is not None else int.from_bytes(np.random.default_rng().bytes(4), "little"), not a.no_scales, a.full, imatrix=a.imatrix)
    except (ValueError, OSError, KeyError) as e: print(f"  CANNOT READ THIS FILE: {e}"); sys.exit(2)
    show(out, a.all)
    if a.versions and out["integers"] == "changed" and not os.path.exists(a.original):
        print("\n  versions of the original with other weights:")
        for rev, day, note in versions(a.original.partition("@")[0]):
            r = check(f"{a.original.partition('@')[0]}@{rev}", a.copy, 300, 1, False); out.setdefault("versions", []).append([rev, day, r["wrong"], r["checked"]]); print(f"    {day}  {rev[:10]}  {r['wrong']:>9,} of {r['checked']:>9,} integers not nearest   {note[:60]}")
    if a.json: json.dump(out, open(a.json, "w"), indent=1)
    sys.exit({"nothing but rounding": 0 if out["ordinary"] else 3, "changed": 1, "odd scales": 1, "wrong places": 1}.get(out["verdict"], 2))


if __name__ == "__main__": main()
