"""Omnidimensional GP (geometric progression): value a * r**t for t = 0 .. X-1, X = n**d.

Exact for int / Fraction / float inputs (floats read exactly). The formula count is constant,
but the numbers themselves grow with n, so very large n means very large integers.
"""
import math
from fractions import Fraction

from ._exact import to_exact, norm
from .bridge import omni_count

__all__ = ["gp_term", "gp_sum", "gp_power_sum", "gp_range_sum", "gp_product", "gp_omni_sum",
           "gp_omni_product", "gp_log_abs_product", "gp_index_of", "gp_contains"]


def _chk_n(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("term count must be a whole number >= 0")
    return n


def _pow(x, e):
    return x ** e if e >= 0 else Fraction(1) / (Fraction(x) ** -e)


def gp_term(a, r, k):
    """a * r**k."""
    return norm(to_exact(a) * _pow(to_exact(r), k))


def gp_sum(a, r, n):
    """a (r**n - 1)/(r - 1), or n*a when r == 1."""
    return gp_power_sum(a, r, n, 1)


def gp_power_sum(a, r, n, p=1):
    """sum_{t<n} (a r**t)**p = a**p (q**n - 1)/(q - 1) with q = r**p. Exact."""
    a, r, n = to_exact(a), to_exact(r), _chk_n(n)
    if not isinstance(p, int) or p < 0:
        raise ValueError("power p must be a whole number >= 0")
    if n == 0:
        return 0
    q = r ** p
    if q == 1:
        return norm(a ** p * n)
    return norm(a ** p * (Fraction(q) ** n - 1) / (q - 1))


def gp_range_sum(a, r, i, j, p=1):
    """sum of terms i .. j-1 (0-based) to the power p."""
    if j <= i:
        return 0
    return gp_power_sum(gp_term(a, r, i), r, j - i, p)


def gp_product(a, r, n):
    """prod_{t<n} a r**t = a**n * r**(n(n-1)/2). Exact."""
    a, r, n = to_exact(a), to_exact(r), _chk_n(n)
    return norm(Fraction(a) ** n * _pow(Fraction(r), n * (n - 1) // 2))


def gp_omni_sum(a, r, n, d, p=1):
    """GP over X = n**d terms."""
    return gp_power_sum(a, r, omni_count(n, d), p)


def gp_omni_product(a, r, n, d):
    return gp_product(a, r, omni_count(n, d))


def _log_abs(x):
    x = Fraction(x)
    return math.log(abs(x.numerator)) - math.log(x.denominator)


def gp_log_abs_product(a, r, n):
    """ln |product| as a float, for products too big to write out. Estimate (float)."""
    a, r, n = to_exact(a), to_exact(r), _chk_n(n)
    if a == 0 or (r == 0 and n > 1):
        return float("-inf")
    return n * _log_abs(a) + (n * (n - 1) // 2) * _log_abs(r) if n > 1 else n * _log_abs(a)


def gp_index_of(a, r, n, v):
    """Position t with a r**t == v, or -1. O(1) formula calls (a log, then exact checks)."""
    a, r, v, n = to_exact(a), to_exact(r), to_exact(v), _chk_n(n)
    if n == 0:
        return -1
    if v == a:
        return 0
    if a == 0 or n == 1:
        return -1
    if r == 0:
        return 1 if v == 0 else -1
    if v == 0:
        return -1
    if abs(r) == 1:
        return 1 if v == a * r else -1
    ratio = Fraction(v) / a
    if (ratio < 0) and r > 0:
        return -1
    g = _log_abs(ratio) / _log_abs(r)
    if not math.isfinite(g):
        return -1
    base = int(round(g))
    for t in (base - 1, base, base + 1):
        if 0 <= t < n and a * _pow(Fraction(r), t) == v:
            return t
    return -1


def gp_contains(a, r, n, v):
    return gp_index_of(a, r, n, v) >= 0
