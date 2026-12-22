"""OmniArray: a multi-omni array you can change. K segments + exceptions + a Fenwick tree over
segment totals (one per power asked for).

  get              O(log K)
  range power-sum  O(log K + p**2 + exceptions in the two edge segments)
  set (point)      O(log K)       (stored as an exception, segment kept)
  insert / delete  O(K)           (split a segment, rebuild the Fenwick over K)
  add_ap(l, r)     O(K)           (AP + AP is still an AP)
  memory           O(K + E)

Normal structures still win for: a single lookup (a plain list is faster), a prefix-sum array
once it is built (fewer steps per range sum), and many scattered updates on random data.
"""
from fractions import Fraction

from .._exact import to_exact, norm
from ..multi import MultiOmni, split_total, join_total
from ..segment import OmniSegment

__all__ = ["Fenwick", "OmniArray"]


class Fenwick:
    """Fenwick (binary indexed) tree over K numbers."""

    def __init__(self, vals):
        self.n = len(vals)
        t = [0] + list(vals)
        for i in range(1, self.n + 1):
            j = i + (i & -i)
            if j <= self.n:
                t[j] += t[i]
        self.t = t

    def add(self, i, d):
        i += 1
        while i <= self.n:
            self.t[i] += d
            i += i & -i

    def prefix(self, i):
        """sum of items 0 .. i-1."""
        s = 0
        while i > 0:
            s += self.t[i]
            i -= i & -i
        return s

    def range(self, l, r):
        return self.prefix(r) - self.prefix(l)


class OmniArray(MultiOmni):
    def __init__(self, segments=(), exceptions=None):
        super().__init__(segments, exceptions)
        self.fw = {}

    @classmethod
    def from_values(cls, values, **kw):
        m = MultiOmni.from_values(values, **kw)
        return cls(m.segs, m.exceptions())

    def _between(self, k0, k1, p):
        fw = self.fw.get(p)
        if fw is None:
            parts = [split_total(self.segment_total(k, p)) for k in range(len(self.segs))]
            fw = self.fw[p] = tuple(Fenwick([x[c] for x in parts]) for c in range(3))
        return join_total(*(f.range(k0, k1) for f in fw))

    def _is_estimate(self, k):
        return not self.segs[k].exact or any(isinstance(x, float) for x in self.ex[k].values())

    def _changed(self):
        self._reindex()
        self.fw = {}
        self._run = {}

    def set(self, i, v):
        """Point update. The segment stays a closed form; v is kept as an exception."""
        v = to_exact(v) if not isinstance(v, float) else v
        k, t = self.locate(i)
        g = self.segs[k]
        e = self.ex[k]
        old = e.get(t, g.value(t))
        was = self._is_estimate(k) if self.fw else False
        # an estimate segment's total is recomputed (O(exceptions in it)) rather than patched with
        # v**p - old**p, which would cancel digits of the float total
        before = {p: split_total(self.segment_total(k, p)) for p in self.fw} if was else None
        if v == g.value(t):
            e.pop(t, None)
            v = g.value(t)      # the segment now holds its exact formula value, not a float copy
        else:
            e[t] = v
        if self.fw:
            now = self._is_estimate(k)
            if was != now:      # the segment moved between exact and estimate (rare): rebuild, O(K)
                self.fw = {}
                return
            for p, fw in self.fw.items():
                if now:
                    after = split_total(self.segment_total(k, p))
                    for c in range(3):
                        fw[c].add(k, after[c] - before[p][c])
                else:
                    fw[0].add(k, v ** p - old ** p)

    __setitem__ = set

    def _split_at(self, i):
        """Make position i the first of a segment; return that segment's number. O(K)."""
        if i >= self.N:
            return len(self.segs)
        k, t = self.locate(i)
        if t == 0:
            return k
        L, R = self.segs[k].split(t)
        e = self.ex[k]
        self.segs[k:k + 1] = [L, R]
        self.ex[k:k + 1] = [{u: x for u, x in e.items() if u < t}, {u - t: x for u, x in e.items() if u >= t}]
        self._reindex()
        return k + 1

    def insert(self, i, v):
        if not 0 <= i <= self.N:
            raise IndexError("position out of range")
        v = to_exact(v) if not isinstance(v, float) else v
        k = self._split_at(i)
        self.segs.insert(k, OmniSegment("AP", v, 0, 1))
        self.ex.insert(k, {})
        self._changed()

    def append(self, v):
        """Add at the end; extends the last AP/GP segment when v continues it."""
        v = to_exact(v) if not isinstance(v, float) else v
        if self.segs and not self.ex[-1] and not isinstance(v, float) and self.segs[-1].exact:
            g = self.segs[-1]
            if g.family in ("AP", "GP") and g.length >= 2 and g.value(g.length) == v:
                g.length += 1
                g.sides = (g.length,)
                self._changed()
                return
            if g.family == "AP" and g.length == 1:
                self.segs[-1] = OmniSegment("AP", g.a, v - g.a, 2)
                self._changed()
                return
        self.segs.append(OmniSegment("AP", v, 0, 1))
        self.ex.append({})
        self._changed()

    def delete(self, i):
        if not 0 <= i < self.N:
            raise IndexError("position out of range")
        k = self._split_at(i)
        self._split_at(i + 1)
        del self.segs[k]
        del self.ex[k]
        self._changed()

    def add_ap(self, l, r, a, h):
        """Add a + h (i - l) to every position i in l .. r-1. AP segments only (AP + AP = AP)."""
        a, h = to_exact(a), to_exact(h)
        l, r = max(0, l), min(self.N, r)
        if r <= l:
            return
        kl = self._split_at(l)
        kr = self._split_at(r)
        if any(self.segs[k].family != "AP" for k in range(kl, kr)):
            raise ValueError("adding an AP keeps only AP segments as closed forms")
        for k in range(kl, kr):
            g = self.segs[k]
            off = self.starts[k] - l
            self.segs[k] = OmniSegment("AP", g.a + a + h * off, g.h + h, g.length)
            self.ex[k] = {t: norm(x + a + h * (off + t)) for t, x in self.ex[k].items()}
        self._changed()

    def compact(self):
        super().compact()
        self.fw = {}
        return self
