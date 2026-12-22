"""OmniStack and OmniQueue: stacks and queues of runs instead of single values.

Any family can be pushed as a whole run (push_run). Single pushes extend the top run when the
value continues it: two values start an AP, and a third value that fits a constant ratio instead
turns the run into a GP.

  push / pop / put / get       O(1)
  push_run / put_run           O(1)        (normal: O(m))
  pop_many / get_many with sum O(runs touched)  (normal: O(m))
  memory                       O(runs)

Normal structures still win for single pushes and pops: a Python list or deque does those in C.
"""
from collections import deque
from fractions import Fraction

from .._exact import to_exact, norm
from ..segment import OmniSegment

__all__ = ["OmniStack", "OmniQueue"]


def _num(v):
    return v if isinstance(v, float) else to_exact(v)


def _extend(seg, v):
    """Try to extend seg (in place) with value v at its end; return the (possibly new) segment or None."""
    L = seg.length
    if isinstance(v, float) or not seg.exact:   # estimates never join a run: float rounding would drift
        return None
    if seg.family in ("AP", "GP") and L >= 2:
        if seg.value(L) == v:
            seg.length += 1
            seg.sides = (seg.length,)
            return seg
        if seg.family == "AP" and L == 2 and seg.a != 0 and seg.value(1) != 0:
            r = Fraction(seg.value(1)) / seg.a
            if seg.value(1) * r == v:
                return OmniSegment("GP", seg.a, norm(r), 3)
        return None
    if seg.family == "AP" and L == 1:
        return OmniSegment("AP", seg.a, v - seg.a, 2)
    return None


def _run(family, a, h=None, n=None, **kw):
    if isinstance(family, OmniSegment):
        g = family
        return OmniSegment.from_dict(g.to_dict())
    return OmniSegment(family, a, h, n, **kw)


class OmniStack:
    def __init__(self):
        self.runs = []
        self.size = 0

    def __len__(self):
        return self.size

    def push(self, v):
        v = _num(v)
        if self.runs:
            g = _extend(self.runs[-1], v)
            if g is not None:
                self.runs[-1] = g
                self.size += 1
                return
        self.runs.append(OmniSegment("AP", v, 0, 1))
        self.size += 1

    def push_run(self, family, a=None, h=None, n=None, **kw):
        """Push a whole run in O(1): push_run('AP', a, h, n) or push_run(OmniSegment(...))."""
        g = _run(family, a, h, n, **kw)
        if g.length:
            self.runs.append(g)
            self.size += g.length

    def top(self):
        if not self.size:
            raise IndexError("empty stack")
        g = self.runs[-1]
        return g.value(g.length - 1)

    def pop(self):
        v = self.top()
        g = self.runs[-1]
        g.length -= 1
        g.sides = (g.length,)
        if g.length == 0:
            self.runs.pop()
        self.size -= 1
        return v

    def pop_many(self, m, p=1):
        """Pop m values and return the sum of their p-th powers. O(runs touched)."""
        if m > self.size:
            raise IndexError("not enough values")
        tot = 0
        while m:
            g = self.runs[-1]
            take = min(m, g.length)
            tot += g.power_sum(g.length - take, g.length, p)
            g.length -= take
            g.sides = (g.length,)
            m -= take
            self.size -= take
            if g.length == 0:
                self.runs.pop()
        return norm(tot) if isinstance(tot, Fraction) else tot

    def total(self, p=1):
        s = sum(g.total(p) for g in self.runs)
        return norm(s) if isinstance(s, Fraction) else s

    def to_list(self):
        """Bottom to top."""
        return [v for g in self.runs for v in g.values()]


class OmniQueue:
    def __init__(self):
        self.runs = deque()        # entries [segment, offset of the front value]
        self.size = 0

    def __len__(self):
        return self.size

    def put(self, v):
        v = _num(v)
        if self.runs:
            ent = self.runs[-1]
            g = _extend(ent[0], v)
            if g is not None:
                ent[0] = g
                self.size += 1
                return
        self.runs.append([OmniSegment("AP", v, 0, 1), 0])
        self.size += 1

    def put_run(self, family, a=None, h=None, n=None, **kw):
        g = _run(family, a, h, n, **kw)
        if g.length:
            self.runs.append([g, 0])
            self.size += g.length

    def front(self):
        if not self.size:
            raise IndexError("empty queue")
        g, off = self.runs[0]
        return g.value(off)

    def get(self):
        v = self.front()
        ent = self.runs[0]
        ent[1] += 1
        if ent[1] == ent[0].length:
            self.runs.popleft()
        self.size -= 1
        return v

    def get_many(self, m, p=1):
        """Take m values from the front; return the sum of their p-th powers. O(runs touched)."""
        if m > self.size:
            raise IndexError("not enough values")
        tot = 0
        while m:
            ent = self.runs[0]
            g, off = ent
            take = min(m, g.length - off)
            tot += g.power_sum(off, off + take, p)
            ent[1] += take
            m -= take
            self.size -= take
            if ent[1] == g.length:
                self.runs.popleft()
        return norm(tot) if isinstance(tot, Fraction) else tot

    def total(self, p=1):
        s = sum(g.power_sum(off, g.length, p) for g, off in self.runs)
        return norm(s) if isinstance(s, Fraction) else s

    def to_list(self):
        """Front to back."""
        return [g.value(t) for g, off in self.runs for t in range(off, g.length)]
