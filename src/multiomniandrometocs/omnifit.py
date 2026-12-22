"""OmniFit: turn irregular, noisy data into regular omnidimensional structure.

  * estimate_interval / snap_to_grid: irregular timestamps -> common interval h* and grid indices.
  * detect_family: which family (AP, GP, HP) a run follows, or None.
  * irregular_to_daily: the gap layer for irregular reports (e.g. COVID-19 counts reported on some
    days only): each gap becomes one AP whose midpoint keeps the reported total EXACT.
  * fit_ap / piecewise_fit: least-squares AP segments. Values are ESTIMATES; the totals of powers
    1 and 2 stay EXACT because the leftovers add up to zero and their squares are stored.
"""
from fractions import Fraction
from statistics import median

from ._exact import to_exact, norm
from .ap import ap_power_sum
from .segment import OmniSegment

__all__ = ["estimate_interval", "snap_to_grid", "detect_family", "irregular_to_daily", "fit_ap",
           "FittedSegment", "piecewise_fit"]


def estimate_interval(times, band=0.25):
    """Robust common interval h*: the median of the gaps that lie within +-band of the median gap."""
    t = sorted(times)
    gaps = [b - a for a, b in zip(t, t[1:]) if b != a]
    if not gaps:
        raise ValueError("need at least two distinct times")
    m = median(gaps)
    near = [g for g in gaps if abs(g - m) <= band * abs(m)]
    return median(near) if near else m


def snap_to_grid(times, h=None, t0=None):
    """k_i = round((t_i - t0)/h*), t_hat_i = t0 + k_i h*. Keeps the residuals (nothing is
    silently overwritten). Returns dict(h, t0, index, snapped, residual)."""
    if h is None:
        h = estimate_interval(times)
    if t0 is None:
        t0 = min(times)
    idx, snapped, res = [], [], []
    for x in times:
        q = (x - t0) / h
        k = int(q + 0.5) if q >= 0 else -int(-q + 0.5)
        idx.append(k)
        snapped.append(t0 + k * h)
        res.append(x - (t0 + k * h))
    return {"h": h, "t0": t0, "index": idx, "snapped": snapped, "residual": res}


def detect_family(values, rel_tol=0.0):
    """Return ('AP'|'GP'|'HP', a, h, worst_relative_residual) for the family that fits best within
    rel_tol, or None. rel_tol = 0 asks for an exact fit."""
    v = [to_exact(x) for x in values]
    if len(v) < 2:
        return None
    best = None

    def worst(pred):
        scale = max(abs(x) for x in v) or 1
        return max(abs(Fraction(pred(t)) - v[t]) for t in range(len(v))) / scale

    a, h = v[0], v[1] - v[0]
    cands = [("AP", a, h, lambda t: a + h * t)]
    if v[0] != 0 and v[1] != 0:
        r = Fraction(v[1]) / v[0]
        cands.append(("GP", v[0], norm(r), lambda t, r=r: v[0] * r ** t))
        ra, rh = Fraction(1) / v[0], Fraction(1) / v[1] - Fraction(1) / v[0]
        if all(ra + rh * t != 0 for t in range(len(v))):
            cands.append(("HP", norm(ra), norm(rh), lambda t: 1 / (ra + rh * t)))
    for fam, a, h, f in cands:
        w = worst(f)
        if w <= rel_tol and (best is None or w < best[3]):
            best = (fam, a, h, norm(w))
    return best


def irregular_to_daily(report_days, cumulative, cap_nonnegative=True):
    """Gap layer of the multi-omni AP. report_days: increasing whole numbers (day of each report);
    cumulative: running total at each report. Each gap of g days with increase T becomes the AP
    a, a+h, ..., a+(g-1)h with midpoint M = T/g (so the gap total is exactly T); h comes from the
    midpoints of the neighbouring gaps and is capped so that no day goes negative.
    Returns (days, values, segments): one value per day from report_days[0]+1 to report_days[-1]."""
    d = list(report_days)
    C = [to_exact(c) for c in cumulative]
    if len(d) != len(C) or len(d) < 2:
        raise ValueError("need matching report_days and cumulative with at least 2 reports")
    gaps = []
    for j in range(1, len(d)):
        g = d[j] - d[j - 1]
        if g <= 0:
            raise ValueError("report_days must increase")
        T = C[j] - C[j - 1]
        gaps.append((g, Fraction(T) / g, Fraction(d[j - 1] + 1 + d[j], 2)))
    segs, days, vals = [], [], []
    for j, (g, M, c) in enumerate(gaps):
        if len(gaps) == 1:
            h = Fraction(0)
        else:
            jl, jr = max(0, j - 1), min(len(gaps) - 1, j + 1)
            h = (gaps[jr][1] - gaps[jl][1]) / (gaps[jr][2] - gaps[jl][2])
        if cap_nonnegative and g > 1 and M >= 0:
            lim = 2 * M / (g - 1)
            h = max(-lim, min(lim, h))
        a = M - h * Fraction(g - 1, 2)
        seg = OmniSegment("AP", norm(a), norm(h), g)
        segs.append(seg)
        for t in range(g):
            days.append(d[j] + 1 + t)
            vals.append(seg.value(t))
    return days, vals, segs


class FittedSegment:
    """A least-squares AP over real data: values are estimates, sums of powers 1 and 2 are exact."""
    __slots__ = ("segment", "leftover_sq")

    def __init__(self, segment, leftover_sq):
        self.segment, self.leftover_sq = segment, leftover_sq

    def total(self, p=1):
        if p == 1:
            return self.segment.total(1)
        if p == 2:
            return norm(self.segment.total(2) + self.leftover_sq)
        raise ValueError("a fitted segment stores leftovers for powers 1 and 2 only")

    def __repr__(self):
        return f"FittedSegment({self.segment!r}, leftover_sq={self.leftover_sq})"


def fit_ap(values):
    """Exact least-squares AP: returns FittedSegment. sum of leftovers is 0 and they are
    uncorrelated with t, so totals at p = 1 and p = 2 are exact."""
    y = [to_exact(x) for x in values]
    n = len(y)
    if n == 0:
        raise ValueError("no values")
    if n == 1:
        return FittedSegment(OmniSegment("AP", y[0], 0, 1), 0)
    tm = Fraction(n - 1, 2)
    ym = Fraction(sum(y)) / n
    sxx = sum((t - tm) ** 2 for t in range(n))
    sxy = sum((t - tm) * (y[t] - ym) for t in range(n))
    h = sxy / sxx
    a = ym - h * tm
    seg = OmniSegment("AP", norm(a), norm(h), n)
    sq = sum((y[t] - (a + h * t)) ** 2 for t in range(n))
    return FittedSegment(seg, norm(sq))


def piecewise_fit(values, rel_tol=0.05, min_len=2):
    """Split into least-squares AP segments: a range is halved while its average miss is more
    than rel_tol of its average size. Returns a list of FittedSegment."""
    y = [to_exact(x) for x in values]
    out = []

    def go(lo, hi):
        f = fit_ap(y[lo:hi])
        n = hi - lo
        scale = Fraction(sum(abs(v) for v in y[lo:hi])) / n or 1
        miss = Fraction(sum(abs(y[lo + t] - f.segment.value(t)) for t in range(n))) / n
        if miss <= rel_tol * scale or n < 2 * min_len:
            out.append(f)
            return
        mid = lo + n // 2
        go(lo, mid)
        go(mid, hi)

    if y:
        go(0, len(y))
    return out
