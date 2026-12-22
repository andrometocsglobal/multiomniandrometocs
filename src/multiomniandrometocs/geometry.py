"""Omnidimensional geometry: d-ball, d-cube, d-simplex and d-cross-polytope.

Unified lens: V(d) = k(d) * s**d. Cube and cross-polytope have rational k(d), so their
volumes are EXACT. The ball has pi in k(d) and the simplex a square root: their float
functions are ESTIMATES, and the *_exact_parts / *_squared functions give the exact pieces.
"""
import math
from fractions import Fraction
from math import comb, factorial

from ._exact import to_exact, norm
from .ap import ap_power_sum

__all__ = [
    "SHAPES", "ball_volume", "ball_volume_exact_parts", "ball_surface", "cube_volume", "cube_surface",
    "cube_diagonal", "cube_faces", "simplex_volume", "simplex_volume_squared", "simplex_faces",
    "simplex_surface", "cross_polytope_volume", "cross_polytope_faces", "cross_polytope_surface",
    "fill_factor", "shape_volume", "shape_faces", "geometry_power_sum",
]

SHAPES = ("ball", "cube", "simplex", "cross")


def _chk_d(d):
    if not isinstance(d, int) or isinstance(d, bool) or d < 0:
        raise ValueError("dimension d must be a whole number >= 0")
    return d


# ---- d-ball ---------------------------------------------------------------------------------
def ball_volume_exact_parts(d):
    """(c, m) with V_d = c * pi**m * R**d exactly, c a Fraction.
    d = 2m: c = 1/m!.  d = 2m+1: c = 2 * m! * 4**m / (2m+1)!."""
    d = _chk_d(d)
    m = d // 2
    if d % 2 == 0:
        return Fraction(1, factorial(m)), m
    return Fraction(2 * factorial(m) * 4 ** m, factorial(d)), m


def ball_volume(d, R=1):
    """pi**(d/2) / Gamma(d/2 + 1) * R**d. ESTIMATE (float, because of pi)."""
    c, m = ball_volume_exact_parts(d)
    return float(c) * math.pi ** m * float(R) ** d


def ball_surface(d, R=1):
    """Surface (boundary) measure S_d = d V_d / R. ESTIMATE (float)."""
    _chk_d(d)
    if d == 0:
        return 0.0
    return d * ball_volume(d, R) / float(R)


# ---- d-cube ---------------------------------------------------------------------------------
def cube_volume(d, a=1):
    """a**d, EXACT."""
    return norm(Fraction(to_exact(a)) ** _chk_d(d))


def cube_surface(d, a=1):
    """2 d a**(d-1), EXACT."""
    d = _chk_d(d)
    if d == 0:
        return 0
    return norm(2 * d * Fraction(to_exact(a)) ** (d - 1))


def cube_diagonal(d, a=1):
    """a sqrt(d). ESTIMATE (float); the exact square is d a**2."""
    return float(a) * math.sqrt(_chk_d(d))


def cube_faces(d, k):
    """Number of k-dimensional faces: C(d, k) 2**(d-k). EXACT."""
    d = _chk_d(d)
    if not 0 <= k <= d:
        return 0
    return comb(d, k) * 2 ** (d - k)


# ---- d-simplex (regular, edge a) ------------------------------------------------------------
def simplex_volume_squared(d, a=1):
    """V_d**2 = a**(2d) (d+1) / (d!**2 2**d), EXACT."""
    d = _chk_d(d)
    a = Fraction(to_exact(a))
    return norm(a ** (2 * d) * (d + 1) / (factorial(d) ** 2 * 2 ** d))


def simplex_volume(d, a=1):
    """a**d / d! * sqrt((d+1)/2**d). ESTIMATE (float, square root)."""
    return math.sqrt(float(simplex_volume_squared(d, a)))


def simplex_faces(d, k):
    """C(d+1, k+1), EXACT."""
    d = _chk_d(d)
    if not 0 <= k <= d:
        return 0
    return comb(d + 1, k + 1)


def simplex_surface(d, a=1):
    """(d+1) facets, each a regular (d-1)-simplex with edge a. ESTIMATE (float)."""
    d = _chk_d(d)
    if d == 0:
        return 0.0
    return (d + 1) * simplex_volume(d - 1, a)


# ---- d-cross-polytope (orthoplex, vertices at +-R e_i) -------------------------------------
def cross_polytope_volume(d, R=1):
    """2**d / d! * R**d, EXACT."""
    d = _chk_d(d)
    return norm(Fraction(2 ** d, factorial(d)) * Fraction(to_exact(R)) ** d)


def cross_polytope_faces(d, k):
    """2**(k+1) C(d, k+1) for 0 <= k <= d-1, EXACT. The dual of the d-cube."""
    d = _chk_d(d)
    if not 0 <= k <= d - 1:
        return 1 if k == d else 0
    return 2 ** (k + 1) * comb(d, k + 1)


def cross_polytope_surface(d, R=1):
    """2**d facets, each a regular (d-1)-simplex with edge R sqrt(2). ESTIMATE (float)."""
    d = _chk_d(d)
    if d == 0:
        return 0.0
    return 2 ** d * simplex_volume(d - 1, 1) * (float(R) * math.sqrt(2)) ** (d - 1)


# ---- unified lens ----------------------------------------------------------------------------
def fill_factor(shape, d):
    """k(d) in V(d) = k(d) s**d. Exact Fraction for cube and cross, float for ball and simplex.
    s is R for ball and cross, the edge a for cube and simplex."""
    d = _chk_d(d)
    if shape == "cube":
        return 1
    if shape == "cross":
        return norm(Fraction(2 ** d, factorial(d)))
    if shape == "ball":
        return ball_volume(d, 1)
    if shape == "simplex":
        return simplex_volume(d, 1)
    raise ValueError(f"shape must be one of {SHAPES}")


def shape_volume(shape, d, s=1):
    """V(d) = k(d) s**d."""
    if shape == "cube":
        return cube_volume(d, s)
    if shape == "cross":
        return cross_polytope_volume(d, s)
    if shape == "ball":
        return ball_volume(d, s)
    if shape == "simplex":
        return simplex_volume(d, s)
    raise ValueError(f"shape must be one of {SHAPES}")


def shape_faces(shape, d, k):
    if shape == "cube":
        return cube_faces(d, k)
    if shape == "cross":
        return cross_polytope_faces(d, k)
    if shape == "simplex":
        return simplex_faces(d, k)
    raise ValueError("faces are defined for cube, simplex and cross")


def geometry_power_sum(shape, d, a, h, n, p=1):
    """sum_{t<n} V(d)(a + h t)**p = k(d)**p * sum (a + h t)**(p d).
    EXACT for cube and cross; for ball and simplex the AP part is exact and k(d)**p is a float."""
    core = ap_power_sum(a, h, n, p * _chk_d(d))
    k = fill_factor(shape, d)
    if isinstance(k, float):
        return k ** p * float(core)
    return norm(Fraction(k) ** p * core)
