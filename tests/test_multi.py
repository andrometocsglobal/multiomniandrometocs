import random
from fractions import Fraction as F
import multiomniandrometocs as mo
from _checks import eq, close, ok

R = random.Random(int(__import__("os").environ.get("MO_SEED", 11)))


def rseg(fams=("AP", "GP", "HP", "GEO"), exact_only=False):
    fam = R.choice(fams if not exact_only else [f for f in fams if f != "HP"])
    n = R.randint(1, 30)
    if fam == "AP":
        return mo.OmniSegment("AP", R.randint(-40, 40), R.choice([R.randint(-6, 6), F(R.randint(-9, 9), 4)]), n)
    if fam == "GP":
        return mo.OmniSegment("GP", R.choice([R.randint(-9, 9) or 1, F(R.randint(1, 9), 2)]),
                              R.choice([2, -2, 3, F(1, 2), F(-2, 3), 1, -1, 0]), n)
    if fam == "HP":
        a, h = R.randint(1, 30), R.choice([1, 2, F(1, 3)])
        return mo.OmniSegment("HP", a, h, n) if R.random() < 0.7 else mo.OmniSegment("HP", -a, -h, n)
    shape = R.choice(["cube", "cross"] if exact_only else list(mo.SHAPES))
    return mo.OmniSegment("GEO", R.randint(-5, 9), R.randint(-3, 3), n, shape=shape, geo_dim=R.randint(1, 4))


def test_segment_sums_and_pad_clip():
    for _ in range(500):
        g = rseg()
        vals = [g.value(t) for t in range(g.length)]
        t0 = R.randint(0, g.length)
        t1 = R.randint(t0, g.length)
        p = R.randint(1, 4)
        brute = sum(F(v) ** p if not isinstance(v, float) else v ** p for v in vals[t0:t1])
        if g.exact:
            eq(g.power_sum(t0, t1, p), brute, repr(g))
        else:
            close(g.power_sum(t0, t1, p), brute, 1e-9, repr(g))
        if g.family == "HP":
            eq(g.power_sum_exact(t0, t1, p), brute)
        # pad and clip on a random grid
        if g.family != "HP":
            side, dim = R.randint(1, 4), R.randint(1, 3)
            gg = mo.OmniSegment.from_dict({**g.to_dict(), "sides": [side] * dim})
            if g.exact:
                eq(gg.pad_clip_total(p), g.total(p), "pad/clip")
            else:
                close(gg.pad_clip_total(p), g.total(p), 1e-9)
        eq(mo.OmniSegment.from_dict(g.to_dict()), g, "json round trip")
        # monotone runs cover every position once, ascending
        seen = []
        for p0, ps, c in g.monotone_runs():
            run = [g.value(p0 + ps * i) for i in range(c)]
            ok(all(run[i] <= run[i + 1] for i in range(c - 1)), f"run not sorted {g}")
            seen += [p0 + ps * i for i in range(c)]
        eq(sorted(seen), list(range(g.length)), "runs cover")


def rmulti(exact_only=True, exc=True):
    segs = [rseg(exact_only=exact_only) for _ in range(R.randint(1, 8))]
    N = sum(s.length for s in segs)
    ex = {}
    if exc:
        for _ in range(R.randint(0, 6)):
            ex[R.randrange(N)] = R.randint(-60, 60)
    return mo.MultiOmni(segs, ex)


def test_multi_range_sums():
    for _ in range(300):
        m = rmulti(exact_only=R.random() < 0.8)
        L = m.to_list()
        for _ in range(4):
            i = R.randint(0, len(L))
            j = R.randint(i, len(L))
            p = R.randint(1, 4)
            brute = sum(F(v) ** p if not isinstance(v, float) else v ** p for v in L[i:j])
            if m.exact:
                eq(m.range_sum(i, j, p), brute)
            else:
                close(m.range_sum(i, j, p), brute, 1e-9, f"{m.segs} {m.ex} {i} {j} {p}")
        for i in range(len(L)):
            eq(m.value(i), L[i])
        eq(mo.MultiOmni.from_dict(m.to_dict()).to_list(), L, "json")


def test_order_statistics():
    for _ in range(300):
        m = rmulti(exact_only=False)
        L = m.to_list()
        S = sorted(L)
        for _ in range(5):
            k = R.randrange(len(L))
            eq(m.kth_smallest(k), S[k], "kth")
            x = R.choice(L) if R.random() < 0.6 else R.randint(-80, 80)
            eq(m.count_le(x), sum(v <= x for v in L))
            eq(m.count_lt(x), sum(v < x for v in L))
            eq(m.index_of(x), L.index(x) if x in L else -1, "index_of")


def test_big_kth():
    # one million values in 100 segments: k-th without writing them out
    segs = [mo.OmniSegment("AP", R.randint(-10 ** 6, 10 ** 6), R.randint(-50, 50), 10000) for _ in range(100)]
    m = mo.MultiOmni(segs, {R.randrange(10 ** 6): R.randint(-10 ** 7, 10 ** 7) for _ in range(100)})
    L = sorted(m.to_list())
    for k in (0, 1, 499999, 777777, 999999):
        eq(m.kth_smallest(k), L[k])


def test_from_values_round_trip():
    for _ in range(300):
        vals = []
        for _ in range(R.randint(1, 8)):
            g = rseg(fams=("AP", "GP", "HP"))
            vals += g.values()
            if R.random() < 0.3:
                vals.append(R.randint(-99, 99))
        m = mo.MultiOmni.from_values(vals)
        eq(m.to_list(), [F(v) if not isinstance(v, int) else v for v in vals], "round trip")
        ok(m.num_segments <= len(vals))
        r, depth = mo.MultiOmni.refit(vals, b=R.choice([2, 3, 10]))
        eq(r.to_list(), vals, "refit round trip")
        ok(all(not e for e in r.ex))
        c = mo.MultiOmni(m.segs, m.exceptions()).compact()
        eq(c.to_list(), m.to_list(), "compact")


def test_multi_omni_examples_from_the_paper():
    A = mo.OmniSegment("AP", 2, 5, sides=(3, 3))
    B = mo.OmniSegment("AP", 100, -7, side=2, dim=3)
    m = mo.MultiOmni([A, B])
    for p, want in zip((1, 2, 3, 4), (802, 53516, 4103920, 338169080)):
        eq(m.total(p), want)
    s1 = mo.OmniSegment("AP", 4, 3, 5, side=2, dim=3)
    s2 = mo.OmniSegment("AP", 50, -2, 7, side=2, dim=2)
    s3 = mo.OmniSegment("AP", 9, 0, 3)
    m = mo.MultiOmni([s1, s2, s3])
    eq((s1.grid_total(), s1.pad_total(), s2.clip_total()), (116, 66, 120))
    eq(m.total(), 385)
    eq(m.range_sum(3, 13), 346)
    r, depth = mo.MultiOmni.refit([5, 8, 11, 14, 17, 20, 24, 26])
    eq((r.num_segments, depth, r.total()), (3, 3, 125))
