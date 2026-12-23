"""An experiment: read the importance matrix (one number per column) back from the scales of a file."""
import numpy as np
from formats import F, half, unpack
from recipes import SEARCH, qkx3, weighted_scales


def line(L, x, w):
    """weighted straight line x = a L - b with b >= 0 for every row, and its derivatives with respect to log w"""
    sw, sl, sx = w.sum(1), (w * L).sum(1), (w * x).sum(1); sl2, sxl = (w * L * L).sum(1), (w * L * x).sum(1); D = sw * sl2 - sl * sl; D = np.where(D > 0, D, np.inf); one = np.maximum(sl2, 1e-300)
    a = (sw * sxl - sx * sl) / D; b = -(sl2 * sx - sl * sxl) / D; zero = b < 0; a = np.where(zero, sxl / one, a); b = np.where(zero, 0, b); r = x - (a[:, None] * L - b[:, None])
    Ja = np.where(zero[:, None], w * r * L / one[:, None], w * r * (sw[:, None] * L - sl[:, None]) / D[:, None]); Jb = np.where(zero[:, None], 0, -w * r * (sl2[:, None] - sl[:, None] * L) / D[:, None]); return a, b, Ja, Jb


def fit_group(x, g, s, m, ds, dm, q, search, rounds=12):
    """one group of columns: log importance (mean 0) for which the search of the quantizer gives the stored scales s and offsets m. x, g, q: (rows, n), ds, dm: units in which they are stored"""
    n, top, _, rmin, rdelta, steps, _ = search; u = np.zeros(n); L = q.astype(float); X = x.astype(float)
    for it in range(rounds):
        w = np.exp(u)[None] * g
        if it >= 3: L = qkx3(x, w.astype(F), top, rmin, rdelta, steps)[2].astype(float)
        a, b, Ja, Jb = line(L, X, w); e = np.concatenate([(s - a) / ds, (m - b) / dm]); J = np.concatenate([Ja / ds[:, None], Jb / dm[:, None]]); ok = np.isfinite(e) & np.isfinite(J).all(1) & (np.concatenate([s, m]) > 0); e, J = e[ok], J[ok]
        c = np.median(np.abs(e)) * 1.48 + .05; W = 1 / (1 + (e / (1.5 * max(c, .3))) ** 4); H = J.T @ (J * W[:, None]) / .09 + np.eye(n) / 4; du = np.linalg.solve(H, J.T @ (W * e) / .09 - u / 4); u += np.clip(du, -1.5, 1.5); u -= u.mean()
    return u


def explain(kind, raw, x):
    """raw: the blocks of one block of 256 columns (one per row), x: (rows, 256) original weights. Fits ONE importance per column on the first half of the rows and
    reports for the other half: share of scales and offsets that the search reproduces exactly, and within one unit"""
    q, d, m = unpack(kind, raw); s = SEARCH[kind]; n = s[0]; G = 256 // n; x = x.astype(F); D, M = (half(raw, 0), half(raw, 2)) if kind != "Q2_K" else (half(raw, 80), half(raw, 82)); s2 = s[6] * (x.astype(float) ** 2).mean(1); g = np.sqrt(s2[:, None] + x.astype(float) ** 2); H = len(x) // 2
    u = np.concatenate([fit_group(x[:H, n * j:n * j + n], g[:H, n * j:n * j + n], d[:H, j].astype(float), m[:H, j].astype(float), D[:H].astype(float), M[:H].astype(float), q[:H, j], s) for j in range(G)]); level = np.zeros(G)
    S, O = np.rint(d / D[:, None]), np.rint(m / M[:, None])

    def result(level, rows):
        a, b = weighted_scales(kind, x[rows], np.exp(u + np.repeat(level, n)).astype(F)); return a, b
    def score(level, rows): a, b = result(level, rows); return float(((a == d[rows]) & (b == m[rows])).mean())
    few = slice(0, min(H, 256)); best = score(level, few)
    for _ in range(2):
        for j in range(G):
            for step in (-2., -1., -.5, .5, 1., 2.):
                t = level.copy(); t[j] += step; v = score(t, few)
                if v > best: best, level = v, t
    rest = slice(H, None); a, b = result(level, rest); D, M = D[rest, None], M[rest, None]
    return dict(rows=len(x), exact=float(((a == d[rest]) & (b == m[rest])).mean()), exact_scale=float((a == d[rest]).mean()), near=float(((np.abs(a - d[rest]) <= 1.01 * D) & (np.abs(b - m[rest]) <= 1.01 * M)).mean()), log_importance=u + np.repeat(level, n))
