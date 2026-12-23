"""The verdict for a stack of blocks: which integers are not the nearest ones to the original weights?

Every function returns a dictionary with one entry per block:
  wrong  number of integers that plain rounding would not have given for the scales in the file
  tie    number of integers that sit exactly between two choices (both are honest)
  plain  True if every bit of the block is what the ordinary recipe without calibration gives
  steps  sum of the distances between stored and nearest integer
  err, err0  squared distance from the original weights: of the file, and of the ordinary recipe (0, 0 if nobody calculated it)
  odd    True if the integers are a rounding of the original for SOME scale, but neither for the stored one nor for one that llama.cpp tries
"""
import numpy as np
from formats import (F, GGUF, FINAL, CELL, PLAIN, RANGE, IQ4, bf16_to_f32, cell, decode, edges, f32_to_bf16, half, nearest, one_scale, outside, plain,
                     scale_and_offset, unpack, value)
from recipes import SEARCH, plain_scales, weighted_scales


def answer(m, **k):
    d = dict(wrong=np.zeros(m, np.int64), tie=np.zeros(m, np.int64), plain=np.zeros(m, bool), steps=np.zeros(m, np.int64), odd=np.zeros(m, bool), err=np.zeros(m), err0=np.zeros(m)); d.update(k); return d


def usable(r, bad, n):
    """a scale that is infinite or not a number explains nothing: all n weights of such a block count as wrong"""
    if bad.any(): r["wrong"][bad] = r["steps"][bad] = n; r["plain"][bad] = r["odd"][bad] = False; r["tie"][bad] = 0; r["err"][bad] = r["err0"][bad] = 0
    return r


def square(kind, xx, q, d, off):
    y = d[..., None] * value(kind, q); y = y if off is None else y - off[..., None]; return ((y - xx).astype(np.float64) ** 2).sum((1, 2))


def gguf_blocks(kind, raw, x, scales=True):
    """raw: (blocks, bytes), x: (blocks, weights per block) original weights as float32"""
    if kind in ("F32", "F16", "BF16"): return _gguf_blocks(kind, raw, x, scales)
    _, d, off = unpack(kind, raw)
    with np.errstate(all="ignore"): return usable(_gguf_blocks(kind, raw, x, scales), ~(np.isfinite(d).all(1) & (True if off is None else np.isfinite(off).all(1))), x.shape[1])


def _gguf_blocks(kind, raw, x, scales):
    m = len(raw)
    if kind in ("F32", "F16", "BF16"):
        a = raw.reshape(-1).copy().view({"F32": "<u4", "F16": "<u2", "BF16": "<u2"}[kind]); y = x.reshape(-1)
        with np.errstate(over="ignore"): b = {"F32": lambda: y.view(np.uint32), "F16": lambda: y.astype(np.float16).view(np.uint16), "BF16": lambda: f32_to_bf16(y)}[kind]()
        bad = ((a != b) & ~((a << 1 == 0) & (b << 1 == 0))).reshape(m, -1).sum(1); return answer(m, wrong=bad, plain=bad == 0, steps=bad)
    q, d, off = unpack(kind, raw); xx = x.reshape(q.shape)
    if kind in FINAL:
        near = nearest(kind, xx, d, off); r = answer(m)
        miss = ((near != q) & (d != 0)[..., None])
        hit = np.flatnonzero(miss.any((1, 2)))
        if len(hit):
            out, tie = outside(kind, xx[hit], q[hit], d[hit], None if off is None else off[hit]); far = out > 0
            r["wrong"][hit] = far.sum((1, 2)); r["tie"][hit] = tie.sum((1, 2)); r["steps"][hit] = (np.abs(q[hit].astype(np.int64) - near[hit]) * far).sum((1, 2))
        if scales is not False:                                                               # True: the ordinary recipe; numbers: importance of the columns
            s, o = plain_scales(kind, x) if scales is True else weighted_scales(kind, x, scales); r["plain"] = (r["wrong"] == 0) & (s == d).all(1) & (True if o is None else (o == off).all(1))
            r["err"] = square(kind, xx, q, d, off); r["err0"] = square(kind, xx, nearest(kind, xx, s, o), s, o)
        return r
    if kind in CELL: return by_scale(kind, xx, q, d, off, in_cell(kind, xx, q, d, half(raw, 0)), m)
    if kind in PLAIN:
        p = plain(kind, x); same = (p == raw).all(1); r = answer(m, plain=same); rest = np.flatnonzero(~same)
        if scales: r["err0"] = square(kind, xx, *unpack(kind, p)); r["err"] = r["err0"].copy(); r["err"][rest] = square(kind, xx[rest], q[rest], d[rest], None if off is None else off[rest])
        if not len(rest): return r
        xr, qr, dr = xx[rest], q[rest], d[rest]; lo, hi, zero = RANGE[kind]
        if kind == "Q8_0": return only_one(r, rest, xr, qr, dr, (p[rest, :2] == raw[rest, :2]).all(1))
        if kind.endswith("_0"):
            fine = in_cell(kind, xr, qr, dr, half(raw[rest], 0)); listed = np.zeros(len(rest), bool); least = np.full(len(rest), 1 << 40)
            if not fine.all(): least = tried(xr[:, 0], qr[:, 0], zero); listed = least == 0
            a, b = one_scale(kind, xr, qr, np.where(dr < 0, -1., 1.), 0, np.inf); some = a <= b; t = by_scale(kind, xr, qr, dr, None, some | fine | listed, len(rest)); r["odd"][rest] = some & ~fine & ~listed
            t["wrong"] = np.minimum(t["wrong"], least)
        else:
            ok, _, _ = scale_and_offset(xr[:, 0], qr[:, 0], lo, hi); t = by_scale(kind, xr, qr, dr, off[rest], ok, len(rest))
        for k in ("wrong", "tie", "steps"): r[k][rest] = t[k]
        return r
    raise KeyError(kind)


def only_one(r, rest, x, q, d, same):
    """Q8_0 has a single honest result: scale = largest weight/127. Count the integers that differ from it, or call the scale odd"""
    big = np.abs(x).max((1, 2)).astype(F) / F(127); out, tie = outside("Q8_0", x, q, big[:, None], None); far = (out > 0).sum((1, 2)); r["tie"][rest] = np.where(same, tie.sum((1, 2)), 0)
    a, b = one_scale("Q8_0", x, q, np.ones((len(x), 1)), 0, np.inf); some = (a <= b) & ~same; t = by_scale("Q8_0", x, q, d, None, some | same, len(rest))
    r["wrong"][rest] = np.where(same, far, t["wrong"]); r["steps"][rest] = np.where(same, np.ceil(out).sum((1, 2)), t["steps"]); r["odd"][rest] = some; return r


def in_cell(kind, x, q, d, h):
    """is there ONE number that is stored as the 16-bit scale h and for which every integer of the block is nearest?"""
    lo, hi = cell(h); live = h != 0; safe = np.where(live, h, 1); mult = np.where(live[:, None], np.rint(d / safe[:, None]), 0) * np.sign(h)[:, None]
    with np.errstate(all="ignore"): a, b = one_scale(kind, x, q, np.where(mult != 0, 1 / np.where(mult == 0, 1, mult), 0), 1 / hi, 1 / np.maximum(lo, 1e-300))
    return (a <= b) | ~live


def tried(x, q, half):
    """with an importance matrix, make_qx_quants of llama.cpp tries 19 scales: -(half + k/10)/largest weight, k = -9..9.
    Returns with how many wrong integers the best of them explains the block"""
    mx = x[np.arange(len(x)), np.abs(x).argmax(1)]; best = np.full(len(x), 1 << 40)
    with np.errstate(all="ignore"):
        for k in range(-9, 10):
            inv = F(-half) / mx if k == 0 else -(F(half) + F(.1) * F(k)) / mx
            best = np.minimum(best, (np.nan_to_num(np.clip(np.rint(inv[:, None] * x), -half, half - 1)).astype(np.int64) + half != q).sum(1))
    return best


def by_scale(kind, x, q, d, off, fits, m):
    """blocks whose integers fit one hidden scale are clean; for the others count the integers that no small shift of the scale explains"""
    r = answer(m); bad = np.flatnonzero(~fits)
    if len(bad):
        q, x = q[bad], x[bad]; v = value(kind, q).astype(np.float64); y = x.astype(np.float64)
        if off is None:                                                # best line through the origin for the stored integers
            s = (v * y).sum((1, 2)) / np.maximum((v * v).sum((1, 2)), 1e-300); base = d[bad].astype(np.float64)
            line = np.where(d.shape[1] == 1, s[:, None], base); z = np.zeros_like(line)
        else:
            vm, ym = v.mean(2, keepdims=True), y.mean(2, keepdims=True); s = ((v - vm) * (y - ym)).sum(2) / np.maximum(((v - vm) ** 2).sum(2), 1e-300)
            line = s; z = vm[..., 0] * s - ym[..., 0]
        out, _ = outside(kind, y, q, line, z); r["wrong"][bad] = np.maximum((out > 0).sum((1, 2)), 1); r["steps"][bad] = np.maximum(np.ceil(out).sum((1, 2)), 1)
    return r


FP8 = np.array([(1 if c < 128 else -1) * (((c & 7) / 8) * 2.0 ** -6 if (c & 127) < 8 else (1 + (c & 7) / 8) * 2.0 ** (((c & 127) >> 3) - 7)) for c in range(256)], np.float64)
FP8[[127, 255]] = np.nan


def fp8_round(t):
    """nearest FP8 number (E4M3, ties to the even one, clipped at 448) as a byte"""
    a = np.clip(np.abs(t.astype(np.float64)), 0, 448); e = np.floor(np.log2(np.maximum(a, 2.0 ** -6))); e = np.maximum(e, -6)
    n = np.rint(a / 2.0 ** (e - 3)).astype(np.int64); carry = n == 16; n = np.where(carry, 8, n); e = np.where(carry, e + 1, e).astype(np.int64)
    code = np.where(n < 8, n, ((e + 7) << 3) + n - 8).astype(np.int64)
    return (np.minimum(code, 126) | (np.signbit(t).astype(np.int64) << 7)).astype(np.uint8)


def fp8_blocks(codes, scale, x, kind="F32", group=None):
    """codes: (m, n) bytes, scale: (m,) the number that multiplies them (stored as `kind`), x: (m, n), group: rows with the same number share a scale.
    The converters calculate in the number format of the scale, and every step is rounded to 8 or 11 bits. Two ways are in use:
    code = FP8(x / stored scale), or k = 448/largest weight, stored scale = 1/k, code = FP8(x*k). For the second one we ask for ONE k that gives
    the stored scale and all codes (at most five numbers can do that)."""
    m = len(codes); group = np.arange(m) if group is None else group; near = None
    def miss_for(t): q = fp8_round(t); return (q != codes) & ~((q & 127 == 0) & (codes & 127 == 0)), q
    with np.errstate(all="ignore"):
        if kind in ("BF16", "F16"):
            k0 = cast(kind, F(1) / scale); bits = f32_to_bf16(k0) if kind == "BF16" else k0.astype(np.float16).view(np.uint16)
            out, near = miss_for(cast(kind, (x / scale[:, None]).reshape(-1)).reshape(x.shape)); best = np.bincount(group, out.sum(1).astype(np.float64), group.max() + 1)[group]
            for j in (0, 1, -1, 2, -2):
                b = (bits.astype(np.int64) + j).clip(0, 65535).astype(np.uint16); k = bf16_to_f32(b) if kind == "BF16" else b.view(np.float16).astype(F)
                miss, q = miss_for(cast(kind, (x * k[:, None]).reshape(-1)).reshape(x.shape)); n = np.where(cast(kind, F(1) / k) == scale, miss.sum(1), 1 << 40)
                n = np.bincount(group, n.astype(np.float64), group.max() + 1)[group]
                w = n < best; best = np.where(w, n, best); near[w], out[w] = q[w], miss[w]
            tie = np.zeros(m, np.int64)
        else:
            t = x.astype(np.float64) / scale.astype(np.float64)[:, None]; out, near = miss_for(t); a, _ = miss_for(t * (1 + 2.0 ** -21)); b, _ = miss_for(t * (1 - 2.0 ** -21)); tie = (out & ~(a & b)).sum(1); out = out & a & b
    return usable(answer(m, wrong=out.sum(1), tie=tie, steps=np.where(out, np.abs((near & 127).astype(int) - (codes & 127).astype(int)), 0).sum(1)), ~np.isfinite(scale) | (scale == 0) & (x != 0).any(1), x.shape[1])


def cast(kind, v): return {"BF16": lambda: bf16_to_f32(f32_to_bf16(v)), "F16": lambda: v.astype(np.float16).astype(F), "F32": lambda: v}[kind]()


def mlx_codes(raw, bits):
    """integers of an MLX row: `bits` bits each, lowest bits first"""
    if bits == 8: return raw
    b = np.unpackbits(raw, axis=1, bitorder="little").reshape(len(raw), -1, bits); return (b << np.arange(bits, dtype=np.uint8)).sum(2).astype(np.uint8)


def mlx_groups(q, s, b, x, bits, kind):
    """q, x: (groups, weights per group), s, b: stored scale and offset (as float32, stored as `kind`)"""
    top = F(2 ** bits - 1); m = len(q)
    with np.errstate(all="ignore"):
        lo, hi = x.min(1), x.max(1); left = np.abs(lo) > np.abs(hi); s0 = np.maximum((hi - lo) / top, F(1e-7)); s0 = np.where(left, s0, -s0); edge = np.where(left, lo, hi)
        n0 = np.rint(edge / s0); s0 = np.where(n0 != 0, edge / n0, s0).astype(F); b0 = np.where(n0 != 0, edge, F(0))      # the ordinary recipe
        n = np.rint(b / s); best = np.full(m, 1 << 40)                                          # the scale was edge/n with a whole number n before it was stored in 16 bits
        for j in (0, 1, -1, 2, -2):
            if j and not (best > 0).any(): break
            k = n + j; h = np.where(k != 0, b / np.where(k == 0, 1, k), s).astype(F); fits = (cast(kind, h) == s) | (j == 0)
            tj = (x - b[:, None]) / h[:, None]; qj = np.nan_to_num(np.clip(np.rint(tj), 0, top)).astype(np.uint8); e = np.where(fits, (qj != q).sum(1), 1 << 40); w = e < best
            if j == 0: t, near = tj, qj
            t[w], near[w], best[w] = tj[w], qj[w], e[w]
    ordinary = (cast(kind, s0) == s) & (cast(kind, b0) == b); miss = near != q; r = answer(m)
    if miss.any() and kind != "F32":                                                          # MLX before version 0.25 did all steps in 16 bits, with the stored scale
        hit = np.flatnonzero(miss.any(1)); c = lambda v: cast(kind, v.astype(F).reshape(-1)).reshape(v.shape)
        with np.errstate(all="ignore"):
            old = np.rint(c(c(x[hit] - b[hit][:, None]) / s[hit][:, None])); same = (np.nan_to_num(np.clip(old, 0, top)).astype(np.uint8) == q[hit]).all(1); miss[hit[same]] = False
            z = c(c(hi - lo) / top); z = np.where(left, z, -z); k = np.rint(c(edge / z)); ordinary |= (c(edge / np.where(k == 0, 1, k)) == s) & (b0 == b)
    if miss.any():
        hit = np.flatnonzero(miss.any(1)); tt = t[hit].astype(np.float64); qq = q[hit].astype(np.float64)
        out = np.maximum(np.where(qq == 0, -np.inf, qq - .5) - tt, tt - np.where(qq == top, np.inf, qq + .5)); far = out > 2.0 ** -20 * (1 + np.abs(tt))
        r["tie"][hit] = (miss[hit] & ~far).sum(1); wrong = far.sum(1); again = wrong > 0
        if again.any():                                                                      # trained or searched scales: does ANY scale and offset fit?
            sub = hit[again]; up = np.sign(s)[:, None]; ok = np.concatenate([scale_and_offset(x[c] * up[c], q[c], 0, int(top))[0] for c in np.array_split(sub, len(sub) // 4096 + 1)])
            wrong[again] = np.where(ok, 0, wrong[again]); r["odd"][sub[ok]] = True
        r["wrong"][hit] = wrong; r["steps"][hit] = np.where(wrong[:, None] > 0, np.ceil(np.maximum(out, 0)), 0).sum(1)
    r["plain"] = ordinary & (r["wrong"] == 0) & ~r["odd"]; e = lambda c, s, b: ((c * s[:, None] + b[:, None] - x).astype(np.float64) ** 2).sum(1)
    with np.errstate(all="ignore"): q0 = np.clip(np.rint((x - b0[:, None]) / s0[:, None]), 0, top)
    with np.errstate(all="ignore"): r["err"] = e(q, s, b); r["err0"] = np.where(r["plain"], r["err"], e(q0, cast(kind, s0), cast(kind, b0)))      # the ordinary file stores its scales rounded, too
    return usable(r, ~(np.isfinite(s) & np.isfinite(b)), x.shape[1])
