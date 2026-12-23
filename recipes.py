"""The recipes of llama.cpp for the scales, without and with an importance matrix, step by step in 32-bit arithmetic, for many blocks at once.
They tell whether the scales of a file are the ordinary ones (or the ones that a given importance matrix leads to), and how large the error of the ordinary file is.
Follows the build without fused multiply-add; builds with it choose other scales in about one block of a hundred."""
import numpy as np
from formats import F, IQ4


def _sum(a):
    """adds up from left to right in 32 bits, like the loops in C"""
    s = np.zeros(a.shape[0], F)
    for i in range(a.shape[1]): s = s + a[:, i]
    return s


def affine(x, w, top, rmin, rdelta, steps, absolute):
    """make_qkx2_quants: scale and offset (>= 0) with the smallest weighted error among `steps`+2 candidates. x, w: (blocks, n)"""
    lo, hi = np.minimum(x.min(1), 0), x.max(1); flat = hi == lo
    sw, sx = _sum(w), _sum(w * x)
    with np.errstate(all="ignore"):
        inv = F(top) / (hi - lo); scale, off = F(1) / inv, lo.copy()

        def err(l, s, m):
            d = s[:, None] * l + m[:, None] - x
            return _sum(w * (np.abs(d) if absolute else d * d))
        l = np.clip(np.rint(inv[:, None] * (x - lo[:, None])), 0, top); best = err(l, scale, lo)
        for k in range(steps + 1):
            inv = (F(rmin) + F(rdelta) * F(k) + F(top)) / (hi - off)                          # the C code moves its offset along with the best fit
            l = np.clip(np.rint(inv[:, None] * (x - off[:, None])), 0, top).astype(F)
            wl = w * l; sl, sl2, sxl = _sum(wl), _sum(wl * l), _sum(wl * x)
            D = sw * sl2 - sl * sl
            s = (sw * sxl - sx * sl) / D; m = (sl2 * sx - sl * sxl) / D
            pos = m > 0; s = np.where(pos, sxl / sl2, s); m = np.where(pos, F(0), m)
            e = err(l, s, m); good = (D > 0) & (e < best)
            best, scale, off = np.where(good, e, best), np.where(good, s, scale), np.where(good, m, off)
    return np.where(flat, F(0), scale), np.where(flat, -lo, -off)


def symmetric(x, half, w=None, codes=False):
    """make_qx_quants: one signed scale per block. Weights: x*x, or the given ones. codes: also the whole numbers of the best try"""
    r = np.arange(len(x)); mx = x[r, np.abs(x).argmax(1)]; w = x * x if w is None else w

    def fit(inv):
        l = np.clip(np.rint(inv[:, None] * x), -half, half - 1).astype(F)
        return _sum(w * x * l), _sum(w * l * l), l
    with np.errstate(all="ignore"):
        a, b, L = fit(F(-half) / mx); scale = np.where(b != 0, a / b, F(0)); best = scale * a
        for k in range(-9, 10):
            if k == 0: continue
            a, b, l = fit(-(F(half) + F(.1) * F(k)) / mx); good = (b > 0) & (a * a > best * b)
            scale = np.where(good, a / b, scale); best = np.where(good, scale * a, best); L = np.where(good[:, None], l, L)
    dead = np.abs(mx) < 1e-15; scale = np.where(dead, F(0), scale); return (scale, np.where(dead[:, None], F(-half), np.nan_to_num(L))) if codes else scale


def q3(x):
    """make_q3_quants: 3-bit codes improved one by one"""
    r = np.arange(len(x)); mx = x[r, np.abs(x).argmax(1)]; w = x * x
    with np.errstate(all="ignore"):
        l = np.clip(np.rint((F(-4) / mx)[:, None] * x), -4, 3).astype(F); l = np.nan_to_num(l)
        a, b = _sum(w * x * l), _sum(w * l * l); busy = np.ones(len(x), bool)
        for _ in range(5):
            moved = np.zeros(len(x), bool)
            for i in range(x.shape[1]):
                wi, xi, li = w[:, i], x[:, i], l[:, i]; sa = a - wi * xi * li; sb = b - wi * li * li
                n = np.nan_to_num(np.clip(np.rint(xi * sb / sa), -4, 3)); ok = busy & (sa > 0) & (n != li)
                sa, sb = sa + wi * xi * n, sb + wi * n * n
                ok &= (sb > 0) & (sa * sa * b > a * a * sb)
                l[:, i] = np.where(ok, n, li); a = np.where(ok, sa, a); b = np.where(ok, sb, b); moved |= ok
            busy &= moved
            if not busy.any(): break
        s = np.where(b > 0, a / b, F(0))
    return np.where(np.abs(mx) < 1e-15, F(0), s)


def f16(v): return v.astype(np.float16)


def plain_scales(name, x):
    """scale bytes of the plain recipe. x: (blocks, 256). Returns the same (d, m) per group that formats.unpack gives."""
    B = len(x); x = x.astype(F)
    with np.errstate(all="ignore"):
        if name in ("Q2_K", "Q4_K", "Q5_K"):
            n, top, deep = (16, 3, 15) if name == "Q2_K" else (32, 15 if name == "Q4_K" else 31, 63); g = x.reshape(-1, n)
            if name == "Q2_K": s, m = affine(g, np.abs(g), 3, -.5, .1, 15, True)
            else:
                w = np.sqrt(_sum(g * g) / F(32))[:, None] + np.abs(g)
                s, m = affine(g, w, top, *((-1., .1, 20) if name == "Q4_K" else (-.5, .1, 15)), False)
            s, m = s.reshape(B, -1), m.reshape(B, -1); out = []
            for v in (s, m):
                mx = np.maximum(v.max(1), 0); inv = np.where(mx > 0, F(deep) / mx, F(0))
                l = np.minimum(np.rint(inv[:, None] * v), deep); out.append(f16(mx / F(deep)).astype(F)[:, None] * l.astype(F))
            return out[0], out[1]
        g = x.reshape(-1, 16); s = (q3(g) if name == "Q3_K" else symmetric(g, 32)).reshape(B, 16)
        mx = s[np.arange(B), np.abs(s).argmax(1)]; k = 32 if name == "Q3_K" else 128
        inv = F(-k) / mx; l = np.clip(np.rint(inv[:, None] * s), -k, k - 1); d = f16(F(1) / inv).astype(F)
        dead = np.abs(mx) < (1e-15 if name == "Q6_K" else 1e-45)
        return np.where(dead[:, None], F(0), d[:, None] * l.astype(F)), None


def qkx3(x, w, top, rmin, rdelta, steps):
    """make_qkx3_quants. Returns scale, offset (>= 0) and the integers of the best candidate"""
    lo, hi = np.minimum(x.min(1), 0), x.max(1); flat = hi <= lo; sw, sx = _sum(w), _sum(w * x)
    with np.errstate(all="ignore"):
        inv = F(top) / (hi - lo); scale, off = F(1) / inv, lo.copy()

        def err(l, s, m): d = s[:, None] * l + m[:, None] - x; return _sum(w * (d * d))
        L = np.clip(np.rint(inv[:, None] * (x - lo[:, None])), 0, top).astype(F); best = err(L, scale, lo)
        for k in range(steps + 1):
            inv = (F(rmin) + F(rdelta) * F(k) + F(top)) / (hi - off); v = inv[:, None] * (x - off[:, None])
            l = np.where(v > 0, np.rint(np.minimum(v, F(top))), 0).astype(F); wl = w * l; sl, sl2, sxl = _sum(wl), _sum(wl * l), _sum(wl * x); D = sw * sl2 - sl * sl
            s = (sw * sxl - sx * sl) / D; m = (sl2 * sx - sl * sxl) / D; pos = m > 0; s = np.where(pos, sxl / sl2, s); m = np.where(pos, F(0), m); e = err(l, s, m); good = (D > 0) & (e < best)
            best, scale, off = np.where(good, e, best), np.where(good, s, scale), np.where(good, m, off); L = np.where(good[:, None], l, L)
    return np.where(flat, F(0), scale), np.where(flat, -lo, -off), L


def qp(x, top, w):
    """make_qp_quants: rounds the scales of one block to whole numbers with one common step. Returns the step and the whole numbers"""
    mx = np.maximum(x.max(1), 0); dead = mx < 1e-15
    with np.errstate(all="ignore"):
        inv = F(top) / mx; L = np.rint(inv[:, None] * x).astype(F); s = F(1) / inv; d = x - s[:, None] * L; best = _sum(w * d * d); pick = inv.copy()
        for k in range(-4, 5):
            if k == 0: continue
            i = (F(.1) * F(k) + F(top)) / mx; s = F(1) / i; l = np.minimum(np.rint(i[:, None] * x), top).astype(F); d = x - s[:, None] * l; e = _sum(w * d * d); good = e < best; best = np.where(good, e, best); pick = np.where(good, i, pick)
        L = np.nan_to_num(np.minimum(np.rint(pick[:, None] * x), top)).astype(F); a, b = _sum(w * x * L), _sum(w * L * L); busy = np.ones(len(x), bool)
        for _ in range(5):
            moved = np.zeros(len(x), bool)
            for i in range(x.shape[1]):
                wi, xi, li = w[:, i], x[:, i], L[:, i]; sa, sb = a - wi * xi * li, b - wi * li * li; n = np.nan_to_num(np.minimum(np.rint(xi * sb / sa), top)); ok = busy & (sa > 0) & (sb > 0) & (n != li)
                sa, sb = sa + wi * xi * n, sb + wi * n * n; ok &= sa * sa * b > a * a * sb; L[:, i] = np.where(ok, n, li); a, b = np.where(ok, sa, a), np.where(ok, sb, b); moved |= ok
            busy &= moved
            if not busy.any(): break
        s = np.where(b > 0, a / b, F(0))
    return np.where(dead, F(0), s), np.where(dead[:, None], F(0), L)


SEARCH = {"Q4_K": (32, 15, 63, -.9, .05, 36, 2.), "Q5_K": (32, 31, 63, -.9, .05, 36, 2.), "Q2_K": (16, 3, 15, -.9, .05, 36, 1.)}


def weighted_scales(kind, x, h, more=False):
    """the scales for a given importance matrix. x: (blocks, 256), h: importance of the columns, (256,) or (blocks, 256). Returns scale and offset per group as formats.unpack gives them"""
    R = len(x); x = x.astype(F); h = np.broadcast_to(h.astype(F), x.shape)
    if kind in ("Q3_K", "Q6_K"):
        g = x.reshape(-1, 16)
        with np.errstate(all="ignore"):
            if kind == "Q3_K":
                w = (h * np.sqrt((F(2) * _sum(x * x) / F(256))[:, None] + x * x)).reshape(-1, 16); d, l = symmetric(symmetric(g, 4, w).reshape(R, 16), 32, _sum(w).reshape(R, 16), True); return f16(d).astype(F)[:, None] * l.astype(F), None
            s = symmetric(g, 32, h.reshape(-1, 16)).reshape(R, 16); mx = s[np.arange(R), np.abs(s).argmax(1)]; inv = F(-128) / mx; l = np.minimum(np.rint(inv[:, None] * s), 127); return np.where((np.abs(mx) < 1e-15)[:, None], F(0), f16(F(1) / inv).astype(F)[:, None] * l.astype(F)), None
    n, top, deep, rmin, rdelta, steps, two = SEARCH[kind]; s2 = F(two) * _sum(x * x) / F(256); w = (h * np.sqrt(s2[:, None] + x * x)).reshape(-1, n)
    s, m, L = qkx3(x.reshape(-1, n), w, top, rmin, rdelta, steps); sw = _sum(w).reshape(R, -1); s, m = s.reshape(R, -1), m.reshape(R, -1); a, la = qp(s, deep, sw); b, lb = qp(m, deep, sw)
    out = (f16(a).astype(F)[:, None] * la, f16(b).astype(F)[:, None] * lb); return (*out, s, m, L.reshape(R, -1, n)) if more else out
