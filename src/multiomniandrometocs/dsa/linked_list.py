"""OmniLinkedList: a singly linked list whose nodes are whole segments (any family).

  find position i       O(K) walk over nodes (normal list: O(N))
  insert / delete       O(K) walk + O(1) split into at most 3 nodes
  total at any power    O(K)
  memory                O(K)

Normal lists still win after many scattered inserts: each one adds up to 2 nodes, so the list
drifts back toward one node per value. compact() merges neighbours only when they really continue.
"""
from fractions import Fraction

from .._exact import to_exact, norm
from ..segment import OmniSegment

__all__ = ["OmniLinkedList"]


class _Node:
    __slots__ = ("seg", "next")

    def __init__(self, seg, nxt=None):
        self.seg, self.next = seg, nxt


class OmniLinkedList:
    def __init__(self, segments=()):
        self.head = None
        self.size = 0
        for g in reversed(list(segments)):
            if g.length:
                self.head = _Node(g, self.head)
                self.size += g.length

    def __len__(self):
        return self.size

    def _find(self, i):
        prev, cur, s = None, self.head, 0
        while cur is not None and s + cur.seg.length <= i:
            s += cur.seg.length
            prev, cur = cur, cur.next
        return prev, cur, i - s

    def get(self, i):
        if not 0 <= i < self.size:
            raise IndexError("position out of range")
        _, cur, t = self._find(i)
        return cur.seg.value(t)

    __getitem__ = get

    def insert(self, i, v):
        if not 0 <= i <= self.size:
            raise IndexError("position out of range")
        v = v if isinstance(v, float) else to_exact(v)
        prev, cur, t = self._find(i)
        new = _Node(OmniSegment("AP", v, 0, 1))
        self.size += 1
        if cur is None or t == 0:
            new.next = cur
            if prev is None:
                self.head = new
            else:
                prev.next = new
            return
        L, R = cur.seg.split(t)
        cur.seg = L
        new.next = _Node(R, cur.next)
        cur.next = new

    def delete(self, i):
        if not 0 <= i < self.size:
            raise IndexError("position out of range")
        prev, cur, t = self._find(i)
        L, R = cur.seg.split(t)
        R = R.piece(1, R.length)
        nxt = cur.next
        for part in (R, L):
            if part.length:
                nxt = _Node(part, nxt)
        if prev is None:
            self.head = nxt
        else:
            prev.next = nxt
        self.size -= 1

    def total(self, p=1):
        s, cur = 0, self.head
        while cur is not None:
            s += cur.seg.total(p)
            cur = cur.next
        return norm(s) if isinstance(s, Fraction) else s

    def nodes(self):
        c, cur = 0, self.head
        while cur is not None:
            c += 1
            cur = cur.next
        return c

    def segments(self):
        out, cur = [], self.head
        while cur is not None:
            out.append(cur.seg)
            cur = cur.next
        return out

    def to_list(self):
        return [v for g in self.segments() for v in g.values()]

    def compact(self):
        """Merge neighbouring AP/GP nodes that continue one progression."""
        from ..multi import MultiOmni
        m = MultiOmni(self.segments()).compact()
        self.__init__(m.segs)
        return self
