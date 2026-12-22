"""Omnidimensional AP (arithmetic progression): value a + h*t for t = 0 .. X-1, X = n**d.

Every function here is exact for int, Fraction or float inputs (floats are read exactly).
"""
from fractions import Fraction
from math import comb

from ._exact import to_exact, norm, powsum
from .bridge import omni_count

__all__ = [
    "ap_term", "ap_last", "ap_sum", "ap_power_sum", "ap_range_sum", "ap_omni_sum",
    "ap_midpoint", "ap_midpoint_moment", "ap_midpoint_power_sum", "ap_mean", "ap_variance",
    "ap_contains", "ap_index_of", "ap_count_le", "ap_nearest_index",
    "ladder_heads", "ladder_sum", "ap_power_sum_ladder",
]


def _chk_n(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("term count must be a whole number >= 0")
    return n


def _chk_p(p):
    if not isinstance(p, int) or isinstance(p, bool) or p < 0:
        raise ValueError("power p must be a whole number >= 0")
    return p


def ap_term(a, h, k):
    """k-th term (k counted from 0): a + k h. O(1)."""
    return norm(to_exact(a) + to_exact(h) * k)


def ap_last(a, h, n):
    """Last of n terms: a + (n-1) h."""
    return ap_term(a, h, _chk_n(n) - 1)


def ap_sum(a, h, n):
    """S = n (first + last) / 2 = n * M. O(1)."""
    a, h, n = to_exact(a), to_exact(h), _chk_n(n)
    return norm(n * a + h * Fraction(n * (n - 1), 2))


def ap_power_sum(a, h, n, p=1):
    """sum_{t<n} (a + h t)**p, exact, any whole p >= 0. Work ~ p**2, independent of n."""
    a, h, n, p = to_exact(a), to_exact(h), _chk_n(n), _chk_p(p)
    if n == 0:
        return 0
    if p == 1:
        return ap_sum(a, h, n)
    return norm(sum(comb(p, i) * a ** (p - i) * h ** i * powsum(i, n) for i in range(p + 1)))


def ap_range_sum(a, h, i, j, p=1):
    """sum of terms i .. j-1 (0-based) to the power p: a shifted segment, O(1) in the range length."""
    if j <= i:
        return 0
    return ap_power_sum(ap_term(a, h, i), h, j - i, p)


def ap_omni_sum(a, h, n, d, p=1):
    """Omnidimensional AP: X = n**d terms on a d-dimensional grid with side n."""
    return ap_power_sum(a, h, omni_count(n, d), p)


def ap_midpoint(a, h, n):
    """M = a + h (n-1)/2 (mean of the n terms)."""
    return norm(to_exact(a) + to_exact(h) * Fraction(_chk_n(n) - 1, 2))


def ap_midpoint_moment(X, j):
    """mu_j(X) = (1/X) sum_{t<X} (t - (X-1)/2)**j, exact. Zero for odd j."""
    X, j = _chk_n(X), _chk_p(j)
    if X == 0:
        raise ValueError("X must be >= 1")
    if j % 2:
        return 0
    c = Fraction(X - 1, 2)
    s = sum(comb(j, i) * (-c) ** (j - i) * powsum(i, X) for i in range(j + 1))
    return norm(Fraction(s) / X)


def ap_midpoint_power_sum(a, h, X, p=1):
    """Kumaran's midpoint form: D^p = X * sum_m C(p,2m) M^(p-2m) h^(2m) mu_2m(X). Exact.

    Gives the same number as ap_power_sum; kept as its own route because it is the form in the
    four-family paper and it shows that odd midpoint moments vanish."""
    a, h, X, p = to_exact(a), to_exact(h), _chk_n(X), _chk_p(p)
    if X == 0:
        return 0
    M = a + h * Fraction(X - 1, 2)
    s = sum(comb(p, 2 * m) * M ** (p - 2 * m) * h ** (2 * m) * Fraction(ap_midpoint_moment(X, 2 * m))
            for m in range(p // 2 + 1))
    return norm(X * s)


def ap_mean(a, h, n):
    return ap_midpoint(a, h, n)


def ap_variance(a, h, n):
    """Population variance of the n terms: h**2 (n**2 - 1) / 12. Exact."""
    h, n = to_exact(h), _chk_n(n)
    if n == 0:
        raise ValueError("n must be >= 1")
    return norm(h * h * Fraction(n * n - 1, 12))


def ap_index_of(a, h, n, v):
    """Position t with a + h t == v, or -1. O(1)."""
    a, h, v, n = to_exact(a), to_exact(h), to_exact(v), _chk_n(n)
    if n == 0:
        return -1
    if h == 0:
        return 0 if v == a else -1
    t = Fraction(v - a) / h
    if t.denominator == 1 and 0 <= t < n:
        return int(t)
    return -1


def ap_contains(a, h, n, v):
    """Membership test: bounds + divisibility. O(1)."""
    return ap_index_of(a, h, n, v) >= 0


def ap_count_le(a, h, n, x):
    """How many of the n terms are <= x. O(1)."""
    a, h, x, n = to_exact(a), to_exact(h), to_exact(x), _chk_n(n)
    if n == 0:
        return 0
    if h == 0:
        return n if a <= x else 0
    q = Fraction(x - a) / h          # t <= q when h > 0, t >= q when h < 0
    if h > 0:
        fl = q.numerator // q.denominator
        return max(0, min(n, fl + 1))
    ce = -((-q.numerator) // q.denominator)
    return max(0, min(n, n - max(ce, 0)))


def ap_nearest_index(a, h, n, x):
    """Nearest grid position to x (periodic scheduling: round((x - a)/h)), clamped to [0, n-1]."""
    a, h, x, n = to_exact(a), to_exact(h), to_exact(x), _chk_n(n)
    if n == 0:
        raise ValueError("n must be >= 1")
    if h == 0:
        return 0
    q = Fraction(x - a) / h
    k = int(q + Fraction(1, 2)) if q >= 0 else -int(-q + Fraction(1, 2))
    return max(0, min(n - 1, k))


# ---- finite-difference ladder (hybrid ladder in the O(1) report) --------------------------------
def ladder_heads(values):
    """Leading finite differences [f0, Δf0, Δ²f0, ...] of a list of values f(0), f(1), ..."""
    row = [to_exact(v) for v in values]
    heads = []
    while row:
        heads.append(norm(row[0]))
        row = [row[i + 1] - row[i] for i in range(len(row) - 1)]
    return heads


def ladder_sum(heads, X):
    """sum_{k<X} f(k) = sum_j Δ^j f(0) * C(X, j+1). Exact when f is a polynomial whose degree is
    below len(heads)."""
    X = _chk_n(X)
    return norm(sum(Fraction(h) * comb(X, j + 1) for j, h in enumerate(heads)))


def ap_power_sum_ladder(a, h, X, p=1):
    """Same number as ap_power_sum, by the ladder with p+1 heads."""
    p = _chk_p(p)
    a, h = to_exact(a), to_exact(h)
    return ladder_sum(ladder_heads([(a + h * k) ** p for k in range(p + 1)]), X)
