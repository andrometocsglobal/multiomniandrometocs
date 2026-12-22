"""OmniSegment: one omnidimensional piece of data, in any of the four families.

  family 'AP'  value(t) = a + h t
  family 'GP'  value(t) = a * h**t            (h is the ratio r)
  family 'HP'  value(t) = 1 / (a + h t)
  family 'GEO' value(t) = k * (a + h t)**g     (volume of a g-dimensional shape whose size grows as an AP;
                                               k = fill factor of 'cube', 'ball', 'simplex', 'cross' or a number)

The segment has `length` real values (t = 0 .. length-1) and may sit on a d-dimensional grid of
X = side**dim (or prod(sides)) points. When X > length the extra grid points are virtual (a pad);
when X < length the values past the grid are clipped. Both corrections are progressions too, so
total = grid_total - pad_total + clip_total stays exact.
"""
from fractions import Fraction
from math import prod

from ._exact import to_exact, norm
from .ap import ap_power_sum
from .gp import gp_power_sum
from .hp import hp_sum, hp_sum_exact
from .geometry import fill_factor, SHAPES
from .bridge import index_to_coords, coords_to_index

__all__ = ["OmniSegment", "FAMILIES"]

FAMILIES = ("AP", "GP", "HP", "GEO")


def _enc(x):
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, Fraction):
        return f"{x.numerator}/{x.denominator}"
    return str(x)


def _dec(s):
    if isinstance(s, (int, float, Fraction)):
        return s
    if any(c in s for c in ".eE") and "/" not in s and not s.lstrip("-").isdigit():
        return float(s)
    return norm(Fraction(s))


class OmniSegment:
    __slots__ = ("family", "a", "h", "length", "sides", "fill", "shape", "geo_dim")

    def __init__(self, family, a, h, length=None, *, dim=1, side=None, sides=None,
                 shape=None, fill=None, geo_dim=1):
        family = family.upper()
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        self.family = family
        self.a = to_exact(a)
        self.h = to_exact(h)
        if sides is not None:
            self.sides = tuple(int(s) for s in sides)
        elif side is not None:
            self.sides = (int(side),) * int(dim)
        else:
            self.sides = None
        if length is None:
            if self.sides is None:
                raise ValueError("give length, or side and dim, or sides")
            length = prod(self.sides)
        if not isinstance(length, int) or length < 0:
            raise ValueError("length must be a whole number >= 0")
        self.length = length
        if self.sides is None:
            self.sides = (length,)
        self.shape = None
        self.geo_dim = 1
        self.fill = 1
        if family == "GEO":
            self.geo_dim = int(geo_dim)
            if shape is not None:
                if shape not in SHAPES:
                    raise ValueError(f"shape must be one of {SHAPES}")
                self.shape = shape
                self.fill = fill_factor(shape, self.geo_dim)
            elif fill is not None:
                self.fill = fill if isinstance(fill, float) else to_exact(fill)
            else:
                self.shape, self.fill = "cube", 1
        if family == "HP":
            for t in (0, length - 1):
                if length and self.a + self.h * t == 0:
                    raise ValueError("HP denominator hits zero")
            if length > 1 and ((self.a > 0) != (self.a + self.h * (length - 1) > 0)):
                raise ValueError("HP denominators must not cross zero")

    # ---- shape of the segment
    @property
    def dim(self):
        return len(self.sides)

    @property
    def grid_size(self):
        """X = n**d (or the product of the sides)."""
        return prod(self.sides)

    @property
    def exact(self):
        """True when sums are exact rationals; False for HP sums and float fill factors."""
        if self.family == "HP":
            return False
        if self.family == "GEO":
            return not isinstance(self.fill, float)
        return True

    def __len__(self):
        return self.length

    def __repr__(self):
        extra = f", shape={self.shape!r}, geo_dim={self.geo_dim}" if self.family == "GEO" else ""
        return f"OmniSegment({self.family!r}, a={self.a}, h={self.h}, length={self.length}, sides={self.sides}{extra})"

    def __eq__(self, o):
        return isinstance(o, OmniSegment) and self.to_dict() == o.to_dict()

    # ---- values
    def value(self, t):
        """Value at position t (t may run past length: that gives the virtual pad values)."""
        f = self.family
        if f == "AP":
            return norm(self.a + self.h * t)
        if f == "GP":
            return norm(self.a * (Fraction(self.h) ** t if t >= 0 else 1 / Fraction(self.h) ** -t))
        if f == "HP":
            return norm(Fraction(1) / (self.a + self.h * t))
        base = self.a + self.h * t
        if isinstance(self.fill, float):
            return self.fill * float(base) ** self.geo_dim
        return norm(self.fill * Fraction(base) ** self.geo_dim)

    def coords(self, t):
        """Grid coordinates of position t (row-major)."""
        return index_to_coords(t, self.sides)

    def value_at(self, coords):
        return self.value(coords_to_index(coords, self.sides))

    def values(self):
        return [self.value(t) for t in range(self.length)]

    # ---- sums
    def power_sum(self, t0=0, t1=None, p=1):
        """sum of value**p over positions t0 .. t1-1 by one closed form."""
        if t1 is None:
            t1 = self.length
        m = t1 - t0
        if m <= 0:
            return 0
        f = self.family
        if f == "AP":
            return ap_power_sum(self.a + self.h * t0, self.h, m, p)
        if f == "GP":
            return gp_power_sum(self.value(t0), self.h, m, p)
        if f == "HP":
            return hp_sum(self.a + self.h * t0, self.h, m, p)
        core = ap_power_sum(self.a + self.h * t0, self.h, m, p * self.geo_dim)
        if isinstance(self.fill, float):
            return self.fill ** p * float(core)
        return norm(Fraction(self.fill) ** p * core)

    def power_sum_exact(self, t0=0, t1=None, p=1):
        """Exact sum for every family. HP pays O(t1 - t0) here; the others stay closed forms."""
        if self.family == "HP":
            if t1 is None:
                t1 = self.length
            return hp_sum_exact(self.a + self.h * t0, self.h, max(0, t1 - t0), p)
        if not self.exact:
            raise ValueError("this GEO segment has a float fill factor; its sums are estimates")
        return self.power_sum(t0, t1, p)

    def total(self, p=1):
        return self.power_sum(0, self.length, p)

    def grid_total(self, p=1):
        """Sum over all X grid points (virtual ones included)."""
        return self.power_sum(0, self.grid_size, p)

    def pad_total(self, p=1):
        """Virtual grid terms past the real data (X > length)."""
        X = self.grid_size
        return self.power_sum(self.length, X, p) if X > self.length else 0

    def clip_total(self, p=1):
        """Real terms past the grid (length > X)."""
        X = self.grid_size
        return self.power_sum(X, self.length, p) if self.length > X else 0

    def pad_clip_total(self, p=1):
        """total by Kumaran's pad-and-clip route: grid - pad + clip."""
        if self.family == "GEO" and isinstance(self.fill, float):
            X, L, g = self.grid_size, self.length, p * self.geo_dim
            core = ap_power_sum(self.a, self.h, X, g)
            if X > L:
                core -= ap_power_sum(self.a + self.h * L, self.h, X - L, g)
            if L > X:
                core += ap_power_sum(self.a + self.h * X, self.h, L - X, g)
            return self.fill ** p * float(core)
        return self.grid_total(p) - self.pad_total(p) + self.clip_total(p)

    # ---- pieces
    def piece(self, t0, t1):
        """The sub-segment t0 .. t1-1 (one shifted segment, no grid layout)."""
        t0 = max(0, t0)
        t1 = min(self.length, t1)
        return OmniSegment(self.family, self.value(t0) if self.family == "GP" else self.a + self.h * t0,
                           self.h, max(0, t1 - t0), shape=self.shape,
                           fill=None if self.shape else self.fill, geo_dim=self.geo_dim)

    def split(self, t):
        """(left 0..t-1, right t..length-1)."""
        return self.piece(0, t), self.piece(t, self.length)

    # ---- order statistics support
    def monotone_runs(self):
        """List of (first_pos, step, count): along pos = first_pos + step*i (i = 0..count-1) the
        values never decrease. Every position appears in exactly one run."""
        L = self.length
        if L == 0:
            return []
        ranges = []
        f = self.family
        if f == "GP" and self.h < 0 and L > 1:
            ranges = [(0, 2, (L + 1) // 2), (1, 2, L // 2)]
        elif f == "GP" and self.h == 0 and L > 1:
            ranges = [(0, 1, 1), (1, 1, L - 1)]
        elif f == "GEO" and self.geo_dim % 2 == 0 and self.h != 0:
            # base a + h t may cross zero; values k*base**g fall then rise
            tz = Fraction(-self.a) / self.h
            cut = max(0, min(L, int(tz) + (1 if tz > int(tz) else 0)))  # first t with base on the far side
            ranges = [r for r in ((0, 1, cut), (cut, 1, L - cut)) if r[2] > 0]
        else:
            ranges = [(0, 1, L)]
        out = []
        for p0, ps, c in ranges:
            last = p0 + ps * (c - 1)
            if self.value(p0) <= self.value(last):
                out.append((p0, ps, c))
            else:
                out.append((last, -ps, c))
        return out

    # ---- interchange (same JSON in Python and JavaScript)
    def to_dict(self):
        d = {"family": self.family, "a": _enc(self.a), "h": _enc(self.h), "length": self.length,
             "sides": list(self.sides)}
        if self.family == "GEO":
            d["geo_dim"] = self.geo_dim
            if self.shape:
                d["shape"] = self.shape
            else:
                d["fill"] = _enc(self.fill)
        return d

    @classmethod
    def from_dict(cls, d):
        kw = {}
        if d["family"].upper() == "GEO":
            kw["geo_dim"] = d.get("geo_dim", 1)
            if "shape" in d:
                kw["shape"] = d["shape"]
            else:
                kw["fill"] = _dec(d.get("fill", "1"))
        return cls(d["family"], _dec(d["a"]), _dec(d["h"]), d["length"], sides=d.get("sides"), **kw)
