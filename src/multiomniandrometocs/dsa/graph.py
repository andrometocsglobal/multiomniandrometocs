"""Grid graphs at any dimension, and chains of grid blocks (multi-omni graphs).

Lattice graphs (images, maps, game boards, meshes) have closed forms for size, distance and the
number of shortest paths. All results are EXACT integers.

Normal graph algorithms still win (and are needed) for anything that is not grid-shaped: roads,
social networks, the web need BFS, Dijkstra and adjacency lists.
"""
from math import factorial, prod

__all__ = ["grid_counts", "grid_counts_sides", "grid_dist", "grid_paths", "grid_neighbors", "OmniGridChain"]


def grid_counts(n, d):
    """n x ... x n grid graph (d dimensions): (nodes, edges) = (n**d, d n**(d-1) (n-1))."""
    if d == 0:
        return 1, 0
    return n ** d, d * n ** (d - 1) * (n - 1)


def grid_counts_sides(sides):
    """Grid with unequal sides: nodes = prod n_j, edges = sum_j (n_j - 1) prod_{i != j} n_i."""
    V = prod(sides)
    E = sum((s - 1) * (V // s) for s in sides if s)
    return V, E


def grid_dist(u, v):
    """Shortest-path length = Manhattan distance. O(d)."""
    return sum(abs(x - y) for x, y in zip(u, v))


def grid_paths(u, v):
    """Number of shortest paths = multinomial (sum |delta_j|)! / prod |delta_j|!. EXACT."""
    ds = [abs(x - y) for x, y in zip(u, v)]
    r = factorial(sum(ds))
    for x in ds:
        r //= factorial(x)
    return r


def grid_neighbors(u, sides):
    out = []
    for j, (x, s) in enumerate(zip(u, sides)):
        for dx in (-1, 1):
            if 0 <= x + dx < s:
                w = list(u)
                w[j] += dx
                out.append(tuple(w))
    return out


class OmniGridChain:
    """K grid blocks (block k is n_k**d_k), the far corner of block k joined by one edge to the
    origin of block k+1. Counts O(K); distance O(d) after an O(K) prefix table."""

    def __init__(self, blocks):
        self.blocks = [(int(n), int(d)) for n, d in blocks]
        self.pre = [0]
        for n, d in self.blocks:
            self.pre.append(self.pre[-1] + d * (n - 1) + 1)

    def counts(self):
        V = sum(n ** d for n, d in self.blocks)
        E = sum(grid_counts(n, d)[1] for n, d in self.blocks) + max(0, len(self.blocks) - 1)
        return V, E

    def dist(self, bi, u, bj, v):
        """Distance from cell u of block bi to cell v of block bj."""
        if bi == bj:
            return grid_dist(u, v)
        if bi > bj:
            bi, bj, u, v = bj, bi, v, u
        n, d = self.blocks[bi]
        out = grid_dist(u, (n - 1,) * d) + 1
        mid = self.pre[bj] - self.pre[bi + 1]
        return out + mid + sum(v)

    def paths(self, bi, u, bj, v):
        """Number of shortest paths (the joining edges are single, so the counts multiply)."""
        if bi == bj:
            return grid_paths(u, v)
        if bi > bj:
            bi, bj, u, v = bj, bi, v, u
        n, d = self.blocks[bi]
        r = grid_paths(u, (n - 1,) * d)
        for k in range(bi + 1, bj):
            nk, dk = self.blocks[k]
            r *= grid_paths((0,) * dk, (nk - 1,) * dk)
        return r * grid_paths((0,) * len(v), v)
