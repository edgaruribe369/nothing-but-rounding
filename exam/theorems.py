"""Checks the statements of the paper by counting, on small cases that can be listed completely and on random ones. Takes about half a minute.   python theorems.py"""
import itertools, json, sys, time
import numpy as np
from formats import F, nearest, scale_and_offset

rng = np.random.default_rng(7); out = {}


def exact_products():
    """Theorem 2: 16-bit scale times small whole number is exact in 32 bits, for ALL scales and all whole numbers that the formats use. So a fused multiply-add changes nothing"""
    h = np.arange(65536, dtype=np.uint16).view(np.float16); h = h[np.isfinite(h)]; k = np.arange(-128, 128)
    a = h.astype(F)[:, None] * k.astype(F)[None]; b = h.astype(np.float64)[:, None] * k[None]; assert (a.astype(np.float64) == b).all(); return int(a.size)


def rounding_trick():
    """the integer function of llama.cpp (add 12582912, read the low bits) is rounding half to even"""
    v = np.concatenate([np.arange(-300, 300) + .5, np.arange(-300, 300) + 0., rng.uniform(-4e6, 4e6, 200000), rng.uniform(-300, 300, 2000000)]).astype(F); t = (v + F(12582912)).view(np.int32); assert ((t & 0x7FFFFF) - 0x400000 == np.rint(v)).all(); return len(v)


def toy(headers=16, codes=4, n=4, blocks=200):
    """Theorem 1: a small format with 16 headers (scale, offset) and 4 weights with 2 bits: list ALL 4,096 possible blocks and count the clean ones"""
    s = rng.uniform(.3, 1.5, headers); m = rng.uniform(-1, 3, headers); all_q = np.array(list(itertools.product(range(codes), repeat=n))); most = 0
    for _ in range(blocks):
        x = rng.normal(0, 1, n); clean = 0
        for h in range(headers):
            d = np.abs(s[h] * np.arange(codes)[:, None] - m[h] - x[None]); best = d.min(0); clean += int((np.abs(s[h] * all_q - m[h] - x) <= best + 1e-12).all(1).sum())
        most = max(most, clean)
    assert most <= headers; return dict(possible=headers * codes ** n, clean_at_most=most, bound=headers)


def one_hidden_scale(n=8, L=15, blocks=300):
    """Proposition 1a: walk through all scales. The number of different integer vectors is at most 1 + n L"""
    most = 0; edge = np.arange(-(L // 2), L - L // 2) + .5 - 1 + (L % 2 == 0)
    for _ in range(blocks):
        x = rng.normal(0, 1, n); g = np.array([b / v for v in x for b in edge if b / v > 0]); g = np.unique(g); mid = np.concatenate([[g[0] / 2], (g[1:] + g[:-1]) / 2, [g[-1] * 2]]); q = np.searchsorted(edge, mid[:, None] * x[None]); most = max(most, len(np.unique(q, axis=0)))
        assert len(np.unique(q, axis=0)) <= 1 + n * L
    return dict(largest=most, bound=1 + n * L)


def scale_and_offset_test(n=4, top=2, blocks=60):
    """Proposition 1b: the test over all pairs against linear programming, for ALL integer vectors of a small block; and the bound for their number"""
    from scipy.optimize import linprog
    vectors = np.array(list(itertools.product(range(top + 1), repeat=n))); most = asked = 0; m = n * top
    for _ in range(blocks):
        x = rng.normal(0, 1, n); ok, a0, a1 = scale_and_offset(np.repeat(x[None], len(vectors), 0), vectors, 0, top, 0.); count = 0
        for q, yes, lo, hi in zip(vectors, ok, a0, a1):
            if np.isfinite(lo) and np.isfinite(hi) and abs(hi - lo) < 1e-9 * max(1, hi): continue               # exactly on a border
            A, b = [], []
            for xi, qi in zip(x, q):
                if qi > 0: A.append([-xi, -1]); b.append(-(qi - .5))
                if qi < top: A.append([xi, 1]); b.append(qi + .5)
            r = linprog([0, 0], A_ub=A, b_ub=b, bounds=[(0, None), (None, None)], method="highs"); assert (r.status == 0) == bool(yes), (x, q, yes, r.status); count += bool(yes); asked += 1
        most = max(most, count); assert count <= 1 + m + m * (m - 1) // 2
    return dict(compared=asked, largest=most, bound=1 + m + m * (m - 1) // 2)


def flips(n=2_000_000, times=20):
    """Proposition 2: weights at random places of their cell: number of steps = sum of |change| / step"""
    z = []
    for _ in range(times):
        x = rng.uniform(-6, 6, n); d = rng.normal(0, 10 ** rng.uniform(-5, 0), n); got = np.abs(np.rint(x + d) - np.rint(x)).sum(); f = np.abs(d) % 1; z.append((got - np.abs(d).sum()) / max(1, (f * (1 - f)).sum()) ** .5)
    assert np.abs(z).max() < 4.5; return dict(largest_deviation_in_standard_errors=round(float(np.abs(z).max()), 2))


def sample():
    """Proposition 3: n clean pieces out of n: a share of 3/n or more would have shown up with 95%"""
    for n in (10, 100, 300, 1000, 3000, 10 ** 6): assert (1 - 3 / n) ** n < .05
    n, p = 300, .01; hit = (rng.random((20000, n)) < p).any(1).mean(); assert abs(hit - (1 - (1 - p) ** n)) < .01; return dict(simulated=round(float(hit), 4), formula=round(1 - (1 - p) ** n, 4))


def distance(blocks=4000):
    """Theorem 3: two clean blocks of one group (32 weights, 4 bits) are at most (sqrt(e1) + sqrt(e2)) apart, and no weight inside of the range is further than half a step away"""
    x = rng.normal(0, 1, (blocks, 1, 32)).astype(F); far = []
    for _ in range(4):
        w = []
        for _ in range(2):
            m = -x.min(-1) * F(rng.uniform(.8, 1.1)); d = (x.max(-1) + m) / F(15) * F(rng.uniform(.8, 1.2)); q = nearest("Q4_K", x, d, m); y = d[..., None] * q - m[..., None]; inner = (q > 0) & (q < 15); assert (np.abs(y - x) <= d[..., None] * F(.5000001) + 1e-6)[inner].all(); w.append((y, np.sqrt(((y - x) ** 2).sum((1, 2)))))
        a = np.sqrt(((w[0][0] - w[1][0]) ** 2).sum((1, 2))) / (w[0][1] + w[1][1]); assert (a <= 1 + 1e-6).all(); far.append(float(a.max()))
    return dict(largest_share_of_the_bound=round(max(far), 3))


if __name__ == "__main__":
    for f in (exact_products, rounding_trick, toy, one_hidden_scale, scale_and_offset_test, flips, sample, distance):
        t = time.time(); out[f.__name__] = f(); print(f"{f.__name__:24s} holds  {out[f.__name__]}  {time.time() - t:.1f}s", flush=True)
    if len(sys.argv) > 1: json.dump(out, open(sys.argv[1], "w"), indent=1)
