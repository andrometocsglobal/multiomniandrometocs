"""Multi-omnidimensional data: many OmniSegments (each with its own family, start, step, dimension
and side) plus exceptions (positions whose real value differs from the formula).

  * total and any range sum at any power: three closed-form steps (left piece, running totals,
    right piece) plus the exceptions in the two edge segments.
  * from_values: one O(N) scan turns raw values into segments + exceptions.
  * refit: the recursive leftover refit (omni tree) that makes every leaf an exact progression.
  * search / order statistics (index_of, count_le, kth_smallest) without writing out the N values.
"""
from fractions import Fraction

from ._exact import to_exact, norm
from .segment import OmniSegment

__all__ = ["MultiOmni"]


def _bisect_count(val, c, x, strict):
    """number of i in [0, c) with val(i) <= x (or < x when strict); val is non-decreasing."""
    lo, hi = 0, c
    while lo < hi:
        mid = (lo + hi) // 2
        v = val(mid)
        if (v < x) if strict else (v <= x):
            lo = mid + 1
        else:
            hi = mid
    return lo


class MultiOmni:
    """Read-mostly multi-omni sequence. For a structure with inserts, deletes and point updates
    use dsa.OmniArray, which has the same queries."""

    def __init__(self, segments, exceptions=None):
        self.segs = [s if isinstance(s, OmniSegment) else OmniSegment.from_dict(s) for s in segments]
        self.ex = [dict() for _ in self.segs]
        self._reindex()
        for i, v in (exceptions or {}).items():
            k, t = self.locate(i)
            self.ex[k][t] = to_exact(v) if not isinstance(v, float) else v
        self._run = {}

    # ---- layout
    def _reindex(self):
        self.starts = []
        s = 0
        for g in self.segs:
            self.starts.append(s)
            s += g.length
        self.N = s

    def __len__(self):
        return self.N

    def locate(self, i):
        """global position -> (segment number, local position). O(log K)."""
        if not 0 <= i < self.N:
            raise IndexError("position out of range")
        lo, hi = 0, len(self.starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.starts[mid] <= i:
                lo = mid
            else:
                hi = mid - 1
        while self.segs[lo].length == 0:
            lo += 1
        return lo, i - self.starts[lo]

    @property
    def num_segments(self):
        return len(self.segs)

    @property
    def num_exceptions(self):
        return sum(len(e) for e in self.ex)

    @property
    def exact(self):
        return all(g.exact for g in self.segs)

    def exceptions(self):
        return {self.starts[k] + t: v for k, e in enumerate(self.ex) for t, v in e.items()}

    # ---- values
    def value(self, i):
        k, t = self.locate(i)
        e = self.ex[k]
        return e[t] if t in e else self.segs[k].value(t)

    __getitem__ = value

    def to_list(self):
        out = []
        for g, e in zip(self.segs, self.ex):
            out += [e[t] if t in e else g.value(t) for t in range(g.length)]
        return out

    # ---- sums
    def _part(self, k, t0, t1, p):
        g = self.segs[k]
        e = self.ex[k]
        inside = [t for t in e if t0 <= t < t1]
        if g.exact and not any(isinstance(e[t], float) for t in inside):
            v = g.power_sum(t0, t1, p)
            for t in inside:
                v += e[t] ** p - g.value(t) ** p
            return v
        # An estimate is involved. Subtracting a replaced term from a float sum can lose every digit
        # of a small exception (a huge ball term replaced by 23 gave 23**4 + 0.25), so add the closed
        # forms over the gaps between the exceptions and the exceptions themselves, all exactly, and
        # round once.
        parts = [0, Fraction(0), 0]

        def take(v):
            for c, x in enumerate(split_total(v)):
                parts[c] += x

        cur = t0
        for t in sorted(inside):
            if t > cur:
                take(g.power_sum(cur, t, p))
            take(e[t] ** p)
            cur = t + 1
        if cur < t1:
            take(g.power_sum(cur, t1, p))
        return join_total(*parts)

    def segment_total(self, k, p=1):
        return self._part(k, 0, self.segs[k].length, p)

    def _running(self, p):
        """Running totals over segments in three parts: the exact totals, the estimates added
        up exactly (each float turned into its exact Fraction, so a huge estimate never swamps
        a small one), and how many segments are estimates."""
        r = self._run.get(p)
        if r is None:
            ex, fl, nf = [0], [Fraction(0)], [0]
            for k in range(len(self.segs)):
                e, f, c = split_total(self.segment_total(k, p))
                ex.append(ex[-1] + e); fl.append(fl[-1] + f); nf.append(nf[-1] + c)
            r = self._run[p] = (ex, fl, nf)
        return r

    def _between(self, k0, k1, p):
        """sum of whole segments k0 .. k1-1."""
        ex, fl, nf = self._running(p)
        return join_total(ex[k1] - ex[k0], fl[k1] - fl[k0], nf[k1] - nf[k0])

    def total(self, p=1):
        return norm_any(self._between(0, len(self.segs), p))

    def range_sum(self, i, j, p=1):
        """sum of value**p over positions i .. j-1: left piece + running totals + right piece."""
        i, j = max(0, i), min(self.N, j)
        if j <= i:
            return 0
        kl, tl = self.locate(i)
        kr, tr = self.locate(j - 1)
        if kl == kr:
            return norm_any(self._part(kl, tl, tr + 1, p))
        return norm_any(self._part(kl, tl, self.segs[kl].length, p) + self._between(kl + 1, kr, p)
                        + self._part(kr, 0, tr + 1, p))

    def mean(self, i=0, j=None):
        j = self.N if j is None else j
        s = self.range_sum(i, j, 1)
        return norm_any(Fraction(s) / (j - i)) if not isinstance(s, float) else s / (j - i)

    # ---- search and order statistics
    def _runs(self):
        for k, g in enumerate(self.segs):
            for p0, ps, c in g.monotone_runs():
                yield k, g, p0, ps, c

    def count_le(self, x, strict=False):
        """How many values are <= x (or < x). O(K log n + E), no values written out."""
        x = to_exact(x) if not isinstance(x, float) else x
        c = 0
        for k, g, p0, ps, cnt in self._runs():
            c += _bisect_count(lambda i: g.value(p0 + ps * i), cnt, x, strict)
        for k, e in enumerate(self.ex):
            g = self.segs[k]
            for t, v in e.items():
                fv = g.value(t)
                c += ((v < x) if strict else (v <= x)) - ((fv < x) if strict else (fv <= x))
        return c

    def count_lt(self, x):
        return self.count_le(x, strict=True)

    def kth_smallest(self, k):
        """k-th smallest value (k from 0). Pivot search over the segments' sorted runs:
        about O((K log n + E) log N), never sorts or writes out the N values."""
        if not 0 <= k < self.N:
            raise IndexError("k out of range")
        runs = list(self._runs())
        val = [(lambda g, p0, ps: (lambda i: g.value(p0 + ps * i)))(g, p0, ps) for _, g, p0, ps, _ in runs]
        win = [[0, r[4]] for r in runs]
        lo = hi = None                                   # answer in (lo, hi)
        exc_vals = [v for e in self.ex for v in e.values()]
        while True:
            mass = sum(r - l for l, r in win)
            if mass <= 64:
                break
            mids = sorted(((val[q]((l + r) // 2), r - l) for q, (l, r) in enumerate(win) if r > l),
                          key=lambda z: z[0])
            acc, half, pivot = 0, mass / 2, mids[-1][0]
            for v, w in mids:
                acc += w
                if acc >= half:
                    pivot = v
                    break
            le, lt = self.count_le(pivot), self.count_lt(pivot)
            if lt <= k < le:
                return pivot
            if le <= k:
                lo = pivot
            else:
                hi = pivot
            for q, r in enumerate(runs):
                c = r[4]
                win[q][0] = _bisect_count(val[q], c, lo, False) if lo is not None else 0
                win[q][1] = _bisect_count(val[q], c, hi, True) if hi is not None else c
        cands = set()
        for q, (l, r) in enumerate(win):
            for i in range(l, r):
                cands.add(val[q](i))
        for v in exc_vals:
            if (lo is None or v > lo) and (hi is None or v < hi):
                cands.add(v)
        for v in sorted(cands):
            if self.count_lt(v) <= k < self.count_le(v):
                return v
        raise RuntimeError("k-th value not found")  # pragma: no cover

    def median_low(self):
        return self.kth_smallest((self.N - 1) // 2)

    def index_of(self, v):
        """First position holding v, or -1. O(K log n + E)."""
        v = to_exact(v) if not isinstance(v, float) else v
        for k, g in enumerate(self.segs):
            e = self.ex[k]
            best = min((t for t, x in e.items() if x == v), default=None)
            for p0, ps, c in g.monotone_runs():
                f = lambda i: g.value(p0 + ps * i)
                i0 = _bisect_count(f, c, v, True)
                i1 = _bisect_count(f, c, v, False)
                if i1 <= i0:
                    continue
                poss = sorted(p0 + ps * i for i in ((i0, i1 - 1) if i1 - i0 > 2 else range(i0, i1)))
                lo_pos, hi_pos = poss[0], poss[-1]
                step = abs(ps)
                t = lo_pos
                while t <= hi_pos:                     # skip positions overwritten by exceptions
                    if t not in e:
                        if best is None or t < best:
                            best = t
                        break
                    t += step
            if best is not None:
                return self.starts[k] + best
        return -1

    def contains(self, v):
        return self.index_of(v) >= 0

    # ---- construction from raw values
    @classmethod
    def from_values(cls, values, families=("AP", "GP", "HP"), max_stray_frac=0.25):
        """Greedy O(N) scan. A run follows one AP (or GP, or HP); a single stray value whose
        neighbour continues the run becomes an exception (a clip/pad), so one bad reading does
        not break the segment. Round trip: from_values(v).to_list() == v."""
        vals = [to_exact(x) if not isinstance(x, float) else to_exact(x) for x in values]
        segs, exc = [], {}
        i, N = 0, len(vals)
        while i < N:
            if i + 1 >= N:
                segs.append(OmniSegment("AP", vals[i], 0, 1))
                break
            best = None
            if "AP" in families:
                a = vals[i]
                h = vals[i + 1] - a
                t, ex = 2, {}
                while i + t < N:
                    if vals[i + t] == a + h * t:
                        t += 1
                        continue
                    if (i + t + 1 < N and vals[i + t + 1] == a + h * (t + 1)
                            and len(ex) + 1 <= max_stray_frac * t):
                        ex[t] = vals[i + t]
                        t += 2
                        continue
                    break
                best = ("AP", a, h, t, ex)
            if "GP" in families and vals[i] != 0 and vals[i + 1] != 0:
                r = Fraction(vals[i + 1]) / vals[i]
                u, cur = 2, vals[i + 1]
                while i + u < N and cur * r == vals[i + u]:
                    cur = cur * r
                    u += 1
                if best is None or u > best[3]:
                    best = ("GP", vals[i], norm(r), u, {})
            if "HP" in families and all(vals[j] != 0 for j in (i, i + 1)):
                ra = Fraction(1) / vals[i]
                rh = Fraction(1) / vals[i + 1] - ra
                u = 2 if (ra + rh > 0) == (ra > 0) else 0   # an HP run keeps one sign
                while (u and i + u < N and vals[i + u] != 0 and (ra + rh * u > 0) == (ra > 0)
                       and Fraction(1) / vals[i + u] == ra + rh * u):
                    u += 1
                if u > 2 and (best is None or u > best[3]):
                    best = ("HP", norm(ra), norm(rh), u, {})
            if best is None:
                best = ("AP", vals[i], vals[i + 1] - vals[i], 2, {})
            fam, a, h, n, ex = best
            segs.append(OmniSegment(fam, a, h, n))
            for tt, x in ex.items():
                exc[i + tt] = x
            i += n
        return cls(segs, exc)

    @classmethod
    def refit(cls, values, b=2, families=("AP", "GP")):
        """Recursive leftover refit (the omni tree): a range that is not one exact progression is
        split into b parts and each is refit. Any 2 values form an AP, so it always ends.
        Returns (MultiOmni, depth)."""
        if b < 2:
            raise ValueError("b must be >= 2")
        vals = [to_exact(x) for x in values]
        segs = []
        depth = [0]

        def fits(lo, hi):
            n = hi - lo
            if n <= 2:
                return OmniSegment("AP", vals[lo], (vals[lo + 1] - vals[lo]) if n == 2 else 0, n)
            if "AP" in families:
                a, h = vals[lo], vals[lo + 1] - vals[lo]
                if all(vals[lo + t] == a + h * t for t in range(n)):
                    return OmniSegment("AP", a, h, n)
            if "GP" in families and vals[lo] != 0:
                r = Fraction(vals[lo + 1]) / vals[lo]
                if all(vals[lo + t] == vals[lo] * r ** t for t in range(n)):
                    return OmniSegment("GP", vals[lo], norm(r), n)
            return None

        def go(lo, hi, lvl):
            depth[0] = max(depth[0], lvl)
            s = fits(lo, hi)
            if s is not None:
                segs.append(s)
                return
            n = hi - lo
            parts = min(b, n)
            cuts = [lo + (n * q) // parts for q in range(parts + 1)]
            for q in range(parts):
                if cuts[q + 1] > cuts[q]:
                    go(cuts[q], cuts[q + 1], lvl + 1)

        if vals:
            go(0, len(vals), 1)
        return cls(segs), depth[0]

    def compact(self):
        """Merge neighbouring AP or GP segments that continue one progression (no exceptions)."""
        S, E = [], []
        for g, e in zip(self.segs, self.ex):
            if g.length == 0:
                continue
            if S and not e and not E[-1] and g.family == S[-1].family and g.family in ("AP", "GP"):
                p = S[-1]
                if p.length >= 2:
                    step = p.h
                elif g.family == "AP":
                    step = g.a - p.a
                else:
                    step = norm(Fraction(g.a) / p.a) if p.a != 0 else None
                if step is not None:
                    cont = OmniSegment(p.family, p.a, step, p.length + g.length)
                    if cont.value(p.length) == g.a and (g.length == 1 or g.h == step):
                        S[-1] = cont
                        continue
            S.append(g)
            E.append(e)
        self.segs, self.ex = S, E
        self._reindex()
        self._run = {}
        return self

    # ---- interchange
    def to_dict(self):
        from .segment import _enc
        return {"segments": [g.to_dict() for g in self.segs],
                "exceptions": {str(i): _enc(v) for i, v in sorted(self.exceptions().items())}}

    @classmethod
    def from_dict(cls, d):
        from .segment import _dec
        return cls([OmniSegment.from_dict(s) for s in d["segments"]],
                   {int(i): _dec(v) for i, v in d.get("exceptions", {}).items()})

    def nbytes_model(self):
        """Memory model: 6 numbers per segment, 2 per exception, 8 bytes each."""
        return 8 * (6 * len(self.segs) + 2 * self.num_exceptions)


def split_total(v):
    """(exact part, estimate part as an exact Fraction, 1 if v is an estimate else 0)."""
    if isinstance(v, float):
        return 0, Fraction(v), 1
    return v, 0, 0


def join_total(e, f, count):
    """Put split parts back together: a float when any estimate was added in."""
    return float(e + f) if count else norm(e)


def norm_any(x):
    return norm(x) if isinstance(x, Fraction) else x
