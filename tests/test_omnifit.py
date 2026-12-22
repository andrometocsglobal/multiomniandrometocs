import random
from fractions import Fraction as F
import multiomniandrometocs as mo
from _checks import eq, ok, close

R = random.Random(int(__import__("os").environ.get("MO_SEED", 7)))


def test_irregular_to_daily_keeps_totals():
    for _ in range(200):
        days = sorted(R.sample(range(0, 120), R.randint(2, 25)))
        cum, c = [], R.randint(0, 1000)
        for _ in days:
            c += R.randint(0, 5000); cum.append(c)
        out_days, vals, segs = mo.irregular_to_daily(days, cum)
        eq(out_days, list(range(days[0] + 1, days[-1] + 1)))
        ok(all(v >= 0 for v in vals), "no negative day")
        for j in range(1, len(days)):
            eq(sum(v for dd, v in zip(out_days, vals) if days[j - 1] < dd <= days[j]), cum[j] - cum[j - 1])


def test_sweden_weekend_example():
    # Thu 11, Fri 12 Mar (712527), Tue 16 (725289), Wed 17 Mar 2021
    days = [11, 12, 16, 17]
    cum = [712527 - 5335, 712527, 725289, 725289 + 6781]
    _, vals, segs = mo.irregular_to_daily(days, cum)
    g = segs[1]
    close(g.h, F(6781 - 5335, 5)); close(g.a, F(12762, 4) - F(3, 2) * F(1446, 5))
    eq(g.total(), 12762)


def test_snap_to_grid_example():
    t = [0, 10, 20, 31, 40, 50, 61, 70]
    s = mo.snap_to_grid(t)
    eq(s["h"], 10); eq(s["snapped"], [0, 10, 20, 30, 40, 50, 60, 70]); eq(s["residual"], [0, 0, 0, 1, 0, 0, 1, 0])


def test_fit_keeps_power_1_and_2_totals():
    for _ in range(200):
        y = [R.randint(-100, 100) for _ in range(R.randint(1, 40))]
        f = mo.fit_ap(y)
        eq(f.total(1), sum(y)); eq(f.total(2), sum(v * v for v in y))
        for f in mo.piecewise_fit(y, rel_tol=0.2):
            pass
        pf = mo.piecewise_fit(y, rel_tol=0.2)
        eq(sum(s.total(1) for s in pf), sum(y)); eq(sum(s.total(2) for s in pf), sum(v * v for v in y))


def test_detect_family():
    eq(mo.detect_family([3, 7, 11, 15])[:3], ("AP", 3, 4))
    eq(mo.detect_family([3, 6, 12, 24])[:3], ("GP", 3, 2))
    eq(mo.detect_family([1, F(1, 2), F(1, 3), F(1, 4)])[:3], ("HP", 1, 1))
    eq(mo.detect_family([1, 5, 2, 9]), None)
