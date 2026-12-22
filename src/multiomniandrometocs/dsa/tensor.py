"""Multi-dimensional arrays as formula tiles.

box_sum: one d-dimensional AP block a + sum_j h_j i_j. Sum of p-th powers over any box by a
multinomial expansion into 1-D power sums: work ~ C(p+d, d) * p, independent of the box size. EXACT.

OmniTensor: a grid of such tiles + exceptions + a summed table over TILE totals (not over cells).
Box query = summed table for whole tiles + one closed form per edge tile + exception corrections.

Normal arrays still win when a summed-area table over all cells is already built (fewer steps per
query), and in 3-D for small boxes a plain slice can be faster.
"""
import itertools
from fractions import Fraction
from math import factorial, prod

from .._exact import to_exact, norm, powsum

__all__ = ["box_sum", "OmniTensor"]


def _compositions(p, parts):
    if parts == 1:
        yield (p,)
        return
    for e in range(p + 1):
        for rest in _compositions(p - e, parts - 1):
            yield (e,) + rest


def box_sum(a, hs, lo, hi, p=1):
    """sum over lo <= i < hi (each dimension) of (a + sum_j hs[j] i_j)**p. EXACT."""
    a = to_exact(a)
    hs = [to_exact(h) for h in hs]
    d = len(hs)
    if any(h_ <= l_ for l_, h_ in zip(lo, hi)):
        return 0
    if p == 1:
        vol = prod(h_ - l_ for l_, h_ in zip(lo, hi))
        tot = Fraction(a) * vol
        for hj, l_, h_ in zip(hs, lo, hi):
            L = h_ - l_
            tot += hj * Fraction(vol, L) * Fraction((l_ + h_ - 1) * L, 2)
        return norm(tot)
    tot = 0
    for e in _compositions(p, d + 1):
        coef = factorial(p)
        for x in e:
            coef //= factorial(x)
        term = coef * Fraction(a) ** e[0]
        for j in range(d):
            if e[j + 1]:
                term *= hs[j] ** e[j + 1] * (powsum(e[j + 1], hi[j]) - powsum(e[j + 1], lo[j]))
            else:
                term *= hi[j] - lo[j]
        tot += term
    return norm(tot)


class OmniTensor:
    """shape: cells per dimension; tile: tile size per dimension (must divide shape);
    params[tile_index] = (a, [h_1..h_d]) in the tile's local coordinates; exceptions[cell] = value."""

    def __init__(self, shape, tile, params, exceptions=None):
        self.shape, self.tile = tuple(shape), tuple(tile)
        if any(s % t for s, t in zip(self.shape, self.tile)):
            raise ValueError("tile size must divide the shape")
        self.nt = tuple(s // t for s, t in zip(self.shape, self.tile))
        self.params = {tuple(k): (to_exact(a), [to_exact(h) for h in hs]) for k, (a, hs) in params.items()}
        if len(self.params) != prod(self.nt):
            raise ValueError("every tile needs parameters")
        self.exc = {tuple(k): to_exact(v) for k, v in (exceptions or {}).items()}
        self._sat = {}

    def _tile_of(self, idx):
        return tuple(i // t for i, t in zip(idx, self.tile))

    def formula_value(self, idx):
        T = self._tile_of(idx)
        a, hs = self.params[T]
        return norm(a + sum(h * (i - Ti * t) for h, i, Ti, t in zip(hs, idx, T, self.tile)))

    def value(self, idx):
        idx = tuple(idx)
        if not all(0 <= i < s for i, s in zip(idx, self.shape)):
            raise IndexError("cell outside the tensor")
        return self.exc[idx] if idx in self.exc else self.formula_value(idx)

    def set(self, idx, v):
        idx = tuple(idx)
        self.exc[idx] = to_exact(v)
        self._sat = {}

    def _table(self, p):
        S = self._sat.get(p)
        if S is not None:
            return S
        dims = [n + 1 for n in self.nt]
        strides = [1] * len(dims)
        for j in range(len(dims) - 2, -1, -1):
            strides[j] = strides[j + 1] * dims[j + 1]
        flat = [0] * prod(dims)
        for T, (a, hs) in self.params.items():
            flat[sum((Ti + 1) * st for Ti, st in zip(T, strides))] = box_sum(a, hs, [0] * len(T), list(self.tile), p)
        for idx, v in self.exc.items():
            T = self._tile_of(idx)
            flat[sum((Ti + 1) * st for Ti, st in zip(T, strides))] += v ** p - self.formula_value(idx) ** p
        for ax, st in enumerate(strides):
            for pos in range(len(flat)):
                if (pos // st) % dims[ax] > 0:
                    flat[pos] += flat[pos - st]
        S = (flat, strides)
        self._sat[p] = S
        return S

    def box(self, lo, hi, p=1):
        """sum of value**p over the cells lo <= i < hi. EXACT."""
        d = len(self.shape)
        lo = [max(0, l) for l in lo]
        hi = [min(s, h) for h, s in zip(hi, self.shape)]
        if any(h <= l for l, h in zip(lo, hi)):
            return 0
        inner = [(-(-l // t), h // t) for l, h, t in zip(lo, hi, self.tile)]
        whole = all(a < b for a, b in inner)
        tot = 0
        if whole:
            flat, strides = self._table(p)
            for corner in itertools.product((0, 1), repeat=d):
                pos = sum(inner[j][c] * strides[j] for j, c in enumerate(corner))
                tot += (-1) ** (d - sum(corner)) * flat[pos]
        rngs = [range(l // t, (h - 1) // t + 1) for l, h, t in zip(lo, hi, self.tile)]
        for T in itertools.product(*rngs):
            if whole and all(a <= Ti < b for Ti, (a, b) in zip(T, inner)):
                continue
            a, hs = self.params[T]
            base = [Ti * t for Ti, t in zip(T, self.tile)]
            l2 = [max(l, b) - b for l, b in zip(lo, base)]
            h2 = [min(h, b + t) - b for h, b, t in zip(hi, base, self.tile)]
            tot += box_sum(a, hs, l2, h2, p)
            for idx, v in self.exc.items():
                if self._tile_of(idx) == T and all(l <= i < h for i, l, h in zip(idx, lo, hi)):
                    tot += v ** p - self.formula_value(idx) ** p
        return norm(Fraction(tot))
