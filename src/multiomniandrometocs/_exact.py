"""Exact-arithmetic helpers shared by every family.

All exact formulas work on Python ints and fractions.Fraction. A float given to an exact
formula is converted to the Fraction it really stores (no rounding), so the answer is the
exact answer for that float. Results are returned as int when they are whole numbers.
"""
from fractions import Fraction
from math import comb

__all__ = ["to_exact", "norm", "bernoulli", "powsum", "is_exact_number"]


def is_exact_number(x):
    return isinstance(x, (int, Fraction)) and not isinstance(x, bool)


def to_exact(x):
    """int -> int, Fraction -> Fraction, float -> exact Fraction, str -> Fraction('3/4')."""
    if isinstance(x, bool):
        raise TypeError("booleans are not numbers here")
    if isinstance(x, int):
        return x
    if isinstance(x, Fraction):
        return norm(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            raise ValueError("exact formulas need a finite number")
        return norm(Fraction(x))
    if isinstance(x, str):
        return norm(Fraction(x))
    raise TypeError(f"cannot use {type(x).__name__} in an exact formula")


def norm(x):
    """Fraction with denominator 1 -> int."""
    if isinstance(x, Fraction) and x.denominator == 1:
        return x.numerator
    return x


_B = [Fraction(1)]


def bernoulli(m):
    """Bernoulli number B_m with B_1 = -1/2, exact."""
    while len(_B) <= m:
        k = len(_B)
        _B.append(-sum(comb(k + 1, j) * _B[j] for j in range(k)) / (k + 1))
    return _B[m]


_PS = {}


def powsum(i, n):
    """sum_{t=0}^{n-1} t**i as an exact int (Faulhaber). Work depends on i, not on n."""
    if i < 0:
        raise ValueError("power must be >= 0")
    if n <= 0:
        return 0
    if i == 0:
        return n
    if i == 1:
        return n * (n - 1) // 2
    if i == 2:
        return (n - 1) * n * (2 * n - 1) // 6
    if i == 3:
        m = n * (n - 1) // 2
        return m * m
    c = _PS.get(i)
    if c is None:
        c = [comb(i + 1, k) * bernoulli(k) for k in range(i + 1)]
        _PS[i] = c
    tot = sum(c[k] * n ** (i + 1 - k) for k in range(i + 1)) / (i + 1)
    return int(tot)
