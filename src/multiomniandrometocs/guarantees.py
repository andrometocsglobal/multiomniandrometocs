"""Which answers are proven exact and which are estimates, and where normal structures still win.

EXACT means the identity is proven and the code returns the exact int or Fraction (floats given
as input are read exactly). ESTIMATE means a float with the stated error.
"""

GUARANTEES = {
    # AP
    "ap_term": "exact", "ap_sum": "exact", "ap_power_sum": "exact", "ap_range_sum": "exact",
    "ap_omni_sum": "exact", "ap_midpoint_power_sum": "exact", "ap_midpoint_moment": "exact",
    "ap_variance": "exact", "ap_count_le": "exact", "ap_index_of": "exact", "ladder_sum": "exact",
    # GP
    "gp_term": "exact", "gp_sum": "exact", "gp_power_sum": "exact", "gp_product": "exact",
    "gp_omni_sum": "exact", "gp_omni_product": "exact", "gp_index_of": "exact",
    "gp_log_abs_product": "estimate: float logarithm",
    # HP
    "hp_term": "exact", "hp_sum_exact": "exact, but O(n): adds every term", "harmonic_exact": "exact, but O(X)",
    "hp_sum": "estimate: relative error about 1e-12 (digamma / Hurwitz zeta)",
    "harmonic_approx": "estimate: Euler-Maclaurin, error below the first dropped term",
    "hp_omni_harmonic_approx": "estimate: Euler-Maclaurin",
    # geometry
    "cube_volume": "exact", "cube_surface": "exact", "cube_faces": "exact", "simplex_faces": "exact",
    "simplex_volume_squared": "exact", "cross_polytope_volume": "exact", "cross_polytope_faces": "exact",
    "ball_volume_exact_parts": "exact (rational times a power of pi)",
    "ball_volume": "estimate: float (pi)", "ball_surface": "estimate: float (pi)",
    "simplex_volume": "estimate: float (square root)", "simplex_surface": "estimate: float",
    "cross_polytope_surface": "estimate: float", "cube_diagonal": "estimate: float (square root)",
    "geometry_power_sum": "exact for cube and cross; float for ball and simplex",
    # structures
    "OmniSegment.power_sum": "exact for AP, GP, cube/cross GEO; estimate for HP and ball/simplex GEO",
    "MultiOmni.range_sum": "exact when every segment is exact",
    "MultiOmni.kth_smallest": "exact", "MultiOmni.index_of": "exact", "MultiOmni.count_le": "exact",
    "box_sum": "exact", "OmniTensor.box": "exact", "grid_paths": "exact", "OmniGridChain.dist": "exact",
    "irregular_to_daily": "gap totals exact; daily values are an AP estimate of the real days",
    "fit_ap": "estimate of the values; totals of powers 1 and 2 exact",
    "piecewise_fit": "estimate of the values; totals of powers 1 and 2 exact per segment",
}

WHERE_NORMAL_WINS = [
    "Random or noisy data: segments ~ values (K close to N), so there is nothing to compress.",
    "A single lookup: a plain list or array index is faster than locating a segment.",
    "A prefix-sum array that is already built answers a range sum in fewer steps.",
    "Single push, pop, enqueue or dequeue: list and deque do these in C.",
    "Many scattered range updates: a lazy segment tree beats splitting segments.",
    "Many lookups of arbitrary values: a hash set is O(1) after it is built.",
    "Graphs that are not grids (roads, social networks, the web): use BFS, Dijkstra, adjacency lists.",
    "HP sums: no finite closed form; exact answers cost O(n), fast answers are estimates.",
    "GP with huge n: constant formula calls, but the integers themselves get very long.",
    "Finding the structure in raw data costs one O(N) scan; the gains come after that.",
]


def guarantee(name):
    return GUARANTEES.get(name, "not listed")
