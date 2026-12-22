"""The omnidimensional bridge X = n**d, and grid addressing (coordinates <-> linear index)."""
from math import prod

__all__ = ["omni_count", "omni_count_sides", "coords_to_index", "index_to_coords", "nearest_grid_coords"]


def omni_count(n, d):
    """X = n**d: values on a d-dimensional grid with n points per side."""
    if not isinstance(n, int) or not isinstance(d, int) or n < 0 or d < 0:
        raise ValueError("n and d must be whole numbers >= 0")
    return n ** d


def omni_count_sides(sides):
    """X = n1 * n2 * ... * nd for a grid with unequal sides."""
    if any((not isinstance(s, int)) or s < 0 for s in sides):
        raise ValueError("sides must be whole numbers >= 0")
    return prod(sides)


def coords_to_index(coords, sides):
    """Row-major linear index of (i1, ..., id). O(d)."""
    if len(coords) != len(sides):
        raise ValueError("coords and sides need the same length")
    k = 0
    for c, s in zip(coords, sides):
        if not 0 <= c < s:
            raise IndexError("coordinate outside the grid")
        k = k * s + c
    return k


def index_to_coords(k, sides):
    """Inverse of coords_to_index. O(d)."""
    X = prod(sides)
    if not 0 <= k < X:
        raise IndexError("index outside the grid")
    out = []
    for s in reversed(sides):
        out.append(k % s)
        k //= s
    return tuple(reversed(out))


def nearest_grid_coords(point, origin, strides, sides):
    """Nearest cell of a regular lattice: round each coordinate to its stride. O(d)."""
    out = []
    for x, o, st, s in zip(point, origin, strides, sides):
        q = (x - o) / st
        i = int(q + 0.5) if q >= 0 else -int(-q + 0.5)
        out.append(max(0, min(s - 1, i)))
    return tuple(out)
