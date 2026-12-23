"""The compressed formats: how to unpack them, and which integers plain rounding gives for the scales in the file.

Everything is numpy. A "block" is the smallest piece that carries its own scale. x are the original weights (float32),
raw the bytes of the copy. Rules were read from ggml-quants.c (llama.cpp), ops.cpp (MLX) and finegrained_fp8.py (transformers).
"""
import numpy as np

F = np.float32
IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], F)
# name: (number in GGUF, weights per block, bytes per block)
GGUF = {"F32": (0, 1, 4), "F16": (1, 1, 2), "BF16": (30, 1, 2), "Q4_0": (2, 32, 18), "Q4_1": (3, 32, 20), "Q5_0": (6, 32, 22), "Q5_1": (7, 32, 24),
        "Q8_0": (8, 32, 34), "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110), "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210),
        "IQ4_NL": (20, 32, 18), "IQ4_XS": (23, 256, 136), "IQ2_XXS": (16, 256, 66), "IQ2_XS": (17, 256, 74), "IQ3_XXS": (18, 256, 104),
        "IQ1_S": (19, 256, 50), "IQ3_S": (21, 256, 110), "IQ2_S": (22, 256, 82), "IQ1_M": (29, 256, 56)}
BY_NUMBER = {v[0]: k for k, v in GGUF.items()}
FINAL = {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"}                 # last step: nearest integer for exactly the stored scales
CELL = {"IQ4_XS", "IQ4_NL"}                                       # last step: nearest, for a scale that is stored rounded to 16 bits
PLAIN = {"Q8_0", "Q4_0", "Q5_0", "Q4_1", "Q5_1"}                 # without an importance matrix there is exactly one honest result


def half(raw, at):
    """16-bit numbers at byte position `at` of every block, as float32"""
    return raw[:, at:at + 2].copy().view("<f2")[:, 0].astype(F)


def bf16_to_f32(a): return (a.astype(np.uint32) << 16).view(F)


def f32_to_bf16(x):
    """nearest even, as ggml and gguf-py do it"""
    n = np.ascontiguousarray(x, F).view(np.uint32)
    n = np.where((n & 0x7fffffff) > 0x7f800000, (n & 0xffff0000) | (64 << 16), n).astype(np.uint64)
    return ((n + (0x7fff + ((n >> 16) & 1))) >> 16).astype(np.uint16)


def nibbles(b): return b & 15, b >> 4


def unpack(name, raw):
    """codes (blocks, groups, weights per group), scale d and offset m per group. Decoded weight = d*value(code) - m"""
    B = len(raw)
    if name == "Q2_K":
        s, qs = raw[:, :16], raw[:, 16:80].reshape(B, 2, 32)
        q = np.stack([(qs >> k) & 3 for k in (0, 2, 4, 6)], 2).reshape(B, 16, 16)
        return q, half(raw, 80)[:, None] * (s & 15).astype(F), half(raw, 82)[:, None] * (s >> 4).astype(F)
    if name == "Q3_K":
        hm, qs, s = raw[:, :32], raw[:, 32:96].reshape(B, 2, 32), raw[:, 96:108].astype(np.int32)
        q = np.stack([(qs >> k) & 3 for k in (0, 2, 4, 6)], 2).reshape(B, 256)
        q = q | (np.unpackbits(hm, axis=1, bitorder="little").reshape(B, 32, 8).transpose(0, 2, 1).reshape(B, 256) << 2)
        low = np.concatenate([s[:, :8] & 15, s[:, :8] >> 4], 1)
        high = np.stack([(s[:, 8 + j % 4] >> (2 * (j // 4))) & 3 for j in range(16)], 1)
        return q.reshape(B, 16, 16), half(raw, 108)[:, None] * ((low | high << 4) - 32).astype(F), None
    if name in ("Q4_K", "Q5_K"):
        s = raw[:, 4:16].astype(np.int32)
        ls = np.concatenate([s[:, :4] & 63, (s[:, 8:] & 15) | (s[:, :4] >> 6) << 4], 1)
        lm = np.concatenate([s[:, 4:8] & 63, (s[:, 8:] >> 4) | (s[:, 4:8] >> 6) << 4], 1)
        at = 16 if name == "Q4_K" else 48
        q = np.stack(nibbles(raw[:, at:].reshape(B, 4, 32)), 2)
        if name == "Q5_K":
            h = raw[:, 16:48]
            q = q | np.stack([(h >> k) & 1 for k in range(8)], 1).reshape(B, 4, 2, 32) << 4
        return q.reshape(B, 8, 32), half(raw, 0)[:, None] * ls.astype(F), half(raw, 2)[:, None] * lm.astype(F)
    if name == "Q6_K":
        l, h = raw[:, :128].reshape(B, 2, 64), raw[:, 128:192].reshape(B, 2, 32)
        q = np.concatenate(nibbles(l), 2).reshape(B, 2, 4, 32) | np.stack([(h >> k) & 3 for k in (0, 2, 4, 6)], 2) << 4
        return q.reshape(B, 16, 16), half(raw, 208)[:, None] * raw[:, 192:208].view(np.int8).astype(F), None
    if name == "IQ4_XS":
        h, l = raw[:, 2:4].copy().view("<u2").astype(np.int32), raw[:, 4:8].astype(np.int32)
        ls = np.stack([((l[:, i // 2] >> 4 * (i % 2)) & 15) | ((h[:, 0] >> 2 * i) & 3) << 4 for i in range(8)], 1) - 32
        return np.concatenate(nibbles(raw[:, 8:].reshape(B, 8, 16)), 2), half(raw, 0)[:, None] * ls.astype(F), None
    at = {"Q4_0": 2, "IQ4_NL": 2, "Q4_1": 4, "Q5_0": 6, "Q5_1": 8, "Q8_0": 2}[name]
    d = half(raw, 0)[:, None]
    if name == "Q8_0": return raw[:, 2:].view(np.int8)[:, None, :], d, None
    q = np.concatenate(nibbles(raw[:, at:at + 16]), 1)
    if name[:2] == "Q5": q = q | np.unpackbits(raw[:, at - 4:at], axis=1, bitorder="little") << 4
    return q[:, None, :], d, (-half(raw, 2)[:, None] if name in ("Q4_1", "Q5_1") else None)


# lowest and highest integer, and the integer that stands for zero
RANGE = {"Q2_K": (0, 3, 0), "Q3_K": (0, 7, 4), "Q4_K": (0, 15, 0), "Q5_K": (0, 31, 0), "Q6_K": (0, 63, 32), "Q4_0": (0, 15, 8), "Q5_0": (0, 31, 16),
         "Q4_1": (0, 15, 0), "Q5_1": (0, 31, 0), "Q8_0": (-127, 127, 0), "IQ4_XS": (0, 15, 0), "IQ4_NL": (0, 15, 0)}


def value(name, q):
    """the number that a code stands for, before it is multiplied by the scale"""
    return IQ4[q] if name[:3] == "IQ4" else q.astype(F) - F(RANGE[name][2])


def decode(name, raw):
    if name == "F32": return raw.reshape(-1).copy().view("<f4").reshape(len(raw), -1)
    if name == "F16": return raw.reshape(-1).copy().view("<f2").astype(F).reshape(len(raw), -1)
    if name == "BF16": return bf16_to_f32(raw.reshape(-1).copy().view("<u2")).reshape(len(raw), -1)
    q, d, m = unpack(name, raw)
    y = d[..., None] * value(name, q)
    return (y if m is None else y - m[..., None]).reshape(len(raw), -1)


def edges(name, q):
    """between which two numbers (in units of the scale) a weight must lie so that q is its nearest code"""
    lo, hi, zero = RANGE[name]
    if name[:3] == "IQ4":
        mid = np.concatenate([[-np.inf], (IQ4[1:] + IQ4[:-1]) / 2, [np.inf]])
        return mid[q], mid[q.astype(int) + 1]
    v = q.astype(np.float64) - zero
    return np.where(q == lo, -np.inf, v - .5), np.where(q == hi, np.inf, v + .5)


def nearest(name, x, d, m):
    """the last loop of the K formats of llama.cpp: nearest_int((x + m)/d) in 32-bit arithmetic, then clipped. x: (blocks, groups, n)"""
    lo, hi, zero = RANGE[name]
    with np.errstate(all="ignore"):
        t = (x if m is None else x + m[..., None]) / d[..., None]
        return (np.clip(np.nan_to_num(np.rint(t), nan=0., posinf=1e9, neginf=-1e9), lo - zero, hi - zero) + zero).astype(np.int16)


def outside(name, x, q, d, m, tol=2.0 ** -22):
    """how far (in steps) every weight lies outside of the range that belongs to its code. 0 = nearest. Differences of the size
    of the rounding errors of 32-bit arithmetic count as a tie, because other programs may calculate in another order."""
    d64 = d.astype(np.float64)[..., None]; dead = d64 == 0
    t = (x.astype(np.float64) + (0 if m is None else m.astype(np.float64)[..., None])) / np.where(dead, 1, d64)
    a, b = edges(name, q)
    out = np.maximum(np.maximum(a - t, t - b), 0)
    tie = (out > 0) & (out <= tol * (1 + np.abs(t) + (0 if m is None else np.abs(m.astype(np.float64)[..., None] / np.where(dead, 1, d64)))))
    return np.where(dead | tie, 0, out), tie & ~dead


def cell(d):
    """all numbers that a 16-bit float d stands for: the ones that are rounded to it"""
    h = d.astype(np.float16); a = np.abs(h)
    up, dn = np.nextafter(a, np.float16(np.inf)).astype(np.float64), np.nextafter(a, np.float16(0)).astype(np.float64)
    a = a.astype(np.float64)
    return (a + dn) / 2, np.where(np.isfinite(up), (a + up) / 2, a * (1 + 2.0 ** -11))


def one_scale(name, x, q, mult, lo, hi, tol=2.0 ** -21):
    """Is there ONE positive number g in [lo, hi] (per block) such that every code of the block is nearest for the scale
    1/(g*mult)?  x, q: (blocks, groups, n), mult: (blocks, groups) signed factors. Returns lowest and highest such g (empty: low > high).
    Every weight allows an interval of g; the answer is the intersection (Proposition 1a of the paper)."""
    a, b = edges(name, q)
    z = x.astype(np.float64) * np.where(mult == 0, 0, mult)[..., None]     # g*z must lie in [a, b]
    with np.errstate(all="ignore"):
        low = np.where(z > 0, a / z, np.where(z < 0, b / z, np.where((a <= 0) & (b >= 0), -np.inf, np.inf)))
        high = np.where(z > 0, b / z, np.where(z < 0, a / z, np.inf))
    skip = (mult == 0)[..., None]
    low, high = np.where(skip, -np.inf, low), np.where(skip, np.inf, high)
    ax = (1, 2)
    return np.maximum(low.max(ax) * (1 - tol), lo), np.minimum(high.min(ax) * (1 + tol), hi)


def scale_and_offset(x, q, lo, hi, tol=1e-6):
    """Is there a scale AND an offset for which every code is nearest?  q = clip(round(a*x + b)).  x, q: (blocks, n).
    For two weights with x_i > x_j the slope a must satisfy (q_i-q_j-1)/(x_i-x_j) <= a <= (q_i-q_j+1)/(x_i-x_j), and these
    conditions for all pairs are enough (Proposition 1b). Codes at the ends of the range bind only on one side."""
    x, q = x.astype(np.float64), q.astype(np.float64)
    down = np.where(q == lo, -np.inf, q - .5); up = np.where(q == hi, np.inf, q + .5)      # a*x+b in [down, up]
    dx = x[:, :, None] - x[:, None, :]
    with np.errstate(all="ignore"):
        need = (down[:, :, None] - up[:, None, :]) / dx                 # for dx > 0: a >= need;  for dx < 0: a <= need
    same = (dx == 0) & (down[:, :, None] > up[:, None, :])
    a0 = np.where(dx > 0, need, -np.inf).max((1, 2)); a1 = np.where(dx < 0, need, np.inf).min((1, 2))
    a0 = np.maximum(a0, 0)
    return (a0 <= a1 * (1 + tol) + 1e-300) & ~same.any((1, 2)), a0, a1


def plain(name, x):
    """The one honest result of the simple formats without an importance matrix (reference code of llama.cpp and gguf-py). x: (blocks, 32)"""
    x = x.astype(F); B = len(x); r = np.arange(B)
    with np.errstate(all="ignore"):
        if name == "Q8_0":
            d = np.abs(x).max(1) / F(127); i = np.where(d != 0, F(1) / d, F(0))
            t = x * i[:, None]; near = np.abs(t - np.trunc(t)) < .5                                        # half away from zero
            q = np.where(near, np.trunc(t), np.trunc(t) + np.sign(t)).astype(np.int8)
            return np.concatenate([d.astype(np.float16)[:, None].view(np.uint8), q.view(np.uint8)], 1)
        bits, sym = (4 if name[1] == "4" else 5), name.endswith("_0"); top = 2 ** bits - 1
        if sym:
            mx = x[r, np.abs(x).argmax(1)]; d = mx / F(-(2 ** (bits - 1))); i = np.where(d != 0, F(1) / d, F(0))
            q = np.trunc(x * i[:, None] + F(2 ** (bits - 1) + .5)); head = [d.astype(np.float16)[:, None].view(np.uint8)]
        else:
            lo, hi = x.min(1), x.max(1); d = (hi - lo) / F(top); i = np.where(d != 0, F(1) / d, F(0))
            q = np.trunc((x - lo[:, None]) * i[:, None] + F(.5)); head = [d.astype(np.float16)[:, None].view(np.uint8), lo.astype(np.float16)[:, None].view(np.uint8)]
        q = np.minimum(q, top).astype(np.int64).astype(np.uint8)
        if bits == 5: head.append(np.packbits(q >> 4, axis=1, bitorder="little"))
        return np.concatenate(head + [(q[:, :16] & 15) | (q[:, 16:] & 15) << 4], 1)
