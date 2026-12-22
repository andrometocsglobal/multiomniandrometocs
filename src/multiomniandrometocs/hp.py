"""Omnidimensional HP (harmonic progression): value 1/(a + h t) for t = 0 .. X-1.

HP sums have no finite elementary closed form. This module keeps two kinds of answer apart:
  * *_exact functions return the exact Fraction, by adding the terms (O(n) work).
  * the other sum functions return a float ESTIMATE in constant work (digamma for p = 1,
    Hurwitz zeta for p > 1, Euler-Maclaurin for H_X), relative error about 1e-12.
"""
import math
from fractions import Fraction

from ._exact import to_exact, norm, bernoulli

__all__ = ["hp_term", "hp_sum", "hp_range_sum", "hp_sum_exact", "harmonic_exact", "harmonic_approx",
           "hp_omni_harmonic_approx", "digamma", "hurwitz_zeta", "EULER_GAMMA"]

EULER_GAMMA = 0.57721566490153286060651209


def hp_term(a, h, k):
    """1 / (a + h k), exact Fraction."""
    d = to_exact(a) + to_exact(h) * k
    if d == 0:
        raise ZeroDivisionError("HP term with a zero denominator")
    return norm(Fraction(1) / d)


def digamma(x):
    """psi(x) for x > 0, float, relative error ~1e-14."""
    if x <= 0:
        raise ValueError("digamma here needs x > 0")
    s = 0.0
    while x < 12.0:
        s -= 1.0 / x
        x += 1.0
    x2 = 1.0 / (x * x)
    return s + math.log(x) - 0.5 / x - x2 * (1 / 12 - x2 * (1 / 120 - x2 * (1 / 252 - x2 * (1 / 240 - x2 / 132))))


def hurwitz_zeta(s, x):
    """zeta(s, x) = sum_{k>=0} (x + k)**-s for s > 1, x > 0. Float, relative error ~1e-13."""
    if s <= 1 or x <= 0:
        raise ValueError("hurwitz_zeta here needs s > 1 and x > 0")
    tot = 0.0
    while x < 16:
        tot += x ** -s
        x += 1
    t = x ** (1 - s) / (s - 1) + 0.5 * x ** -s
    for m in range(1, 7):
        r = 1.0
        for j in range(2 * m - 1):
            r *= s + j
        t += float(bernoulli(2 * m)) / math.factorial(2 * m) * r * x ** (-s - 2 * m + 1)
    return tot + t


def _positive_run(a, h, n):
    """Return (first, step, sign) so the terms are sign * 1/(first + step t) with first, step >= 0."""
    a, h = to_exact(a), to_exact(h)
    last = a + h * (n - 1)
    if (a > 0) != (last > 0) or a == 0 or last == 0:
        raise ValueError("HP terms must not cross or touch zero")
    sign = 1
    if a < 0:
        a, h, last, sign = -a, -h, -last, -1
    if h < 0:
        a, h = last, -h
    return a, h, sign


def _em_tail_sum(x, n, p, terms=7):
    """sum_{t<n} (x + t)**-p for x >= 16 by Euler-Maclaurin, written with log1p/expm1 so that
    no difference of two nearly equal numbers is formed. Stays accurate when x >> n, where
    digamma(x + n) - digamma(x) would lose most of its digits to cancellation."""
    L = math.log1p(n / x)                      # ln((x + n) / x), exact-ish even when n << x
    if p == 1:
        s = L
    else:
        s = x ** (1 - p) * -math.expm1((1 - p) * L) / (p - 1)
    s += 0.5 * x ** -p * -math.expm1(-p * L)   # (f(0) - f(n)) / 2
    for k in range(1, terms + 1):
        q = p + 2 * k - 1
        r = 1.0                                # rising factorial p (p+1) ... (p+2k-2)
        for j in range(2 * k - 1):
            r *= p + j
        s += float(bernoulli(2 * k)) / math.factorial(2 * k) * r * x ** -q * -math.expm1(-q * L)
    return s


def hp_sum(a, h, n, p=1):
    """ESTIMATE of sum_{t<n} 1/(a + h t)**p in constant work. p may be any real >= 1
    (an integer when the terms are negative). Runs of 64 or fewer terms are added directly."""
    if n <= 0:
        return 0.0
    if p == 0:
        return float(n)
    if n <= 64:
        return math.fsum(float(Fraction(1) / (to_exact(a) + to_exact(h) * t)) ** p for t in range(n))
    a0, h0, sign = _positive_run(a, h, n)
    if sign < 0 and not float(p).is_integer():
        raise ValueError("negative HP terms need a whole power p")
    sgn = sign ** int(p) if sign < 0 else 1
    if h0 == 0:
        return sgn * n * float(a0) ** -p
    x = float(Fraction(a0) / h0)
    hf = float(h0)
    if p < 1:
        raise ValueError("hp_sum needs p >= 1")
    if x >= 16.0:
        return sgn * _em_tail_sum(x, float(n), p) / hf ** p
    if p == 1:
        return sgn * (digamma(x + n) - digamma(x)) / hf
    if p < 1:
        raise ValueError("hp_sum needs p >= 1")
    return sgn * (hurwitz_zeta(p, x) - hurwitz_zeta(p, x + n)) / hf ** p


def hp_range_sum(a, h, i, j, p=1):
    """ESTIMATE of the sum of terms i .. j-1."""
    if j <= i:
        return 0.0
    return hp_sum(to_exact(a) + to_exact(h) * i, h, j - i, p)


def hp_sum_exact(a, h, n, p=1):
    """EXACT Fraction sum_{t<n} 1/(a + h t)**p for whole p. O(n) work: it adds every term."""
    a, h = to_exact(a), to_exact(h)
    if not isinstance(p, int) or p < 0:
        raise ValueError("exact HP sums need a whole power p >= 0")
    s = Fraction(0)
    for t in range(n):
        d = a + h * t
        if d == 0:
            raise ZeroDivisionError("HP term with a zero denominator")
        s += Fraction(1, 1) / Fraction(d) ** p
    return norm(s)


def harmonic_exact(X):
    """H_X = 1 + 1/2 + ... + 1/X, exact Fraction, O(X)."""
    return hp_sum_exact(1, 1, X, 1)


def harmonic_approx(X=None, terms=4, n=None, d=None):
    """ESTIMATE of H_X by Euler-Maclaurin: ln X + gamma + 1/(2X) - 1/(12X^2) + 1/(120X^4) - ...
    Pass X, or n and d for X = n**d (ln X is then d ln n, so X may be astronomically large)."""
    if X is None:
        if n is None or d is None:
            raise ValueError("give X, or n and d")
        lnX = d * math.log(n)
        try:
            X = n ** d
        except OverflowError:  # pragma: no cover
            X = None
    else:
        if X < 1:
            raise ValueError("X must be >= 1")
        lnX = math.log(X)
    if X is not None and X <= 32:
        return float(harmonic_exact(X))
    s = lnX + EULER_GAMMA
    if X is None or X > 10 ** 300:
        return s
    inv = 1.0 / float(X)                       # powers of 1/X underflow to 0 instead of overflowing
    s += 0.5 * inv
    for k in range(1, terms + 1):
        s -= float(bernoulli(2 * k)) / (2 * k) * inv ** (2 * k)
    return s


def hp_omni_harmonic_approx(n, d, terms=4):
    """ESTIMATE of H_{n^d} ~ d ln n + gamma + 1/(2 n^d) - ..."""
    return harmonic_approx(n=n, d=d, terms=terms)
