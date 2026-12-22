import itertools, math, random
from fractions import Fraction as F
import multiomniandrometocs as mo
from _checks import eq, close, ok

R = random.Random(int(__import__("os").environ.get("MO_SEED", 2026)))


def rnum(r=R, frac=True):
    if frac and r.random() < 0.3:
        return F(r.randint(-50, 50), r.randint(1, 9))
    return r.randint(-50, 50)


def test_ap_sums_all_routes():
    for _ in range(400):
        a, h, n, p = rnum(), rnum(), R.randint(0, 60), R.randint(0, 6)
        brute = sum((F(a) + h * t) ** p for t in range(n)) if n else 0
        eq(mo.ap_power_sum(a, h, n, p), brute, "faulhaber")
        if n:
            eq(mo.ap_midpoint_power_sum(a, h, n, p), brute, "midpoint")
        eq(mo.ap_power_sum_ladder(a, h, n, p), brute, "ladder")
        if p == 1:
            eq(mo.ap_sum(a, h, n), brute, "sum")


def test_ap_omni_and_ranges():
    for _ in range(200):
        a, h, n, d, p = rnum(), rnum(), R.randint(1, 4), R.randint(1, 4), R.randint(1, 4)
        X = n ** d
        eq(mo.ap_omni_sum(a, h, n, d, p), sum((F(a) + h * t) ** p for t in range(X)))
        i = R.randint(0, X)
        j = R.randint(i, X)
        eq(mo.ap_range_sum(a, h, i, j, p), sum((F(a) + h * t) ** p for t in range(i, j)))
    # huge X: exact integers, no enumeration
    eq(mo.ap_omni_sum(1, 1, 10, 12), 10 ** 12 * (10 ** 12 + 1) // 2)


def test_ap_stats_and_search():
    for _ in range(400):
        a, h, n = rnum(), rnum(), R.randint(1, 40)
        vals = [F(a) + h * t for t in range(n)]
        m = sum(vals) / n
        eq(mo.ap_mean(a, h, n), m)
        eq(mo.ap_variance(a, h, n), sum((v - m) ** 2 for v in vals) / n)
        x = rnum()
        eq(mo.ap_count_le(a, h, n, x), sum(v <= x for v in vals), "count_le")
        v = R.choice(vals) if R.random() < 0.7 else rnum()
        eq(mo.ap_index_of(a, h, n, v), vals.index(v) if v in vals else -1, "index_of")
        eq(mo.ap_contains(a, h, n, v), v in vals)
        if h != 0:
            k = mo.ap_nearest_index(a, h, n, x)
            best = min(abs(vals[t] - x) for t in range(n))
            ok(abs(vals[k] - x) == best, "nearest")
    for X in range(1, 30):
        for j in range(0, 9):
            c = F(X - 1, 2)
            eq(mo.ap_midpoint_moment(X, j), sum((t - c) ** j for t in range(X)) / X)


def test_gp():
    for _ in range(400):
        a = rnum()
        r = R.choice([R.randint(-5, 5), F(R.randint(-9, 9), R.randint(1, 6))])
        n, p = R.randint(0, 25), R.randint(0, 4)
        terms = [F(a) * F(r) ** t for t in range(n)]
        eq(mo.gp_power_sum(a, r, n, p), sum(x ** p for x in terms) if n else 0, "gp power sum")
        prod = F(1)
        for x in terms:
            prod *= x
        if not (r == 0 and n > 1 and False):
            eq(mo.gp_product(a, r, n), prod, "gp product")
        if n:
            i = R.randint(0, n)
            j = R.randint(i, n)
            eq(mo.gp_range_sum(a, r, i, j, p), sum(x ** p for x in terms[i:j]))
            v = R.choice(terms) if R.random() < 0.7 else rnum()
            eq(mo.gp_index_of(a, r, n, v), terms.index(v) if v in terms else -1, f"gp index {a} {r} {n} {v}")
    eq(mo.gp_omni_sum(1, 2, 2, 5), 2 ** 32 - 1)
    eq(mo.gp_omni_product(2, 3, 2, 2), 2 ** 4 * 3 ** 6)
    P = F(mo.gp_product(3, F(1, 2), 50))
    close(mo.gp_log_abs_product(3, F(1, 2), 50), math.log(P.numerator) - math.log(P.denominator))


def test_hp():
    for _ in range(150):
        a = R.choice([R.randint(1, 40), F(R.randint(1, 90), R.randint(1, 7))])
        h = R.choice([R.randint(1, 9), F(R.randint(1, 30), R.randint(1, 7))])
        if R.random() < 0.3:
            a, h = -a, -h            # all-negative terms
        n = R.choice([R.randint(1, 64), R.randint(65, 4000)])
        p = R.choice([1, 2, 3, 4])
        exact = mo.hp_sum_exact(a, h, n, p)
        eq(exact, sum(F(1) / (F(a) + h * t) ** p for t in range(n)), "exact hp")
        close(mo.hp_sum(a, h, n, p), exact, 1e-10, f"hp estimate a={a} h={h} n={n} p={p}")
    for _ in range(40):  # decreasing positive denominators and real p
        n = R.randint(70, 3000)
        h = -F(R.randint(1, 5), 3)
        a = -h * n + R.randint(1, 20)
        p = R.choice([1, 1.5, 2.5])
        close(mo.hp_sum(a, h, n, p), math.fsum(float(F(1) / (a + h * t)) ** p for t in range(n)), 1e-10)
    for X in [1, 5, 33, 100, 1000, 5000]:
        close(mo.harmonic_approx(X), mo.harmonic_exact(X), 1e-12, f"H_{X}")
    close(mo.hp_omni_harmonic_approx(10, 3), mo.harmonic_exact(1000), 1e-12)
    ok(abs(mo.hp_omni_harmonic_approx(10, 400) - (400 * math.log(10) + mo.EULER_GAMMA)) < 1e-9)


def _det(M):
    M = [row[:] for row in M]
    n, d = len(M), F(1)
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return F(0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n):
                M[r][k] -= f * M[c][k]
    return d


def test_hp_far_out_ranges_and_huge_harmonic():
    """0.1.1: HP ranges that start far out keep full relative accuracy (no digamma cancellation),
    and harmonic_approx no longer overflows for X between 1e39 and 1e300."""
    rng = random.Random(1101)
    for start in (16, 100, 10**3, 10**6, 10**9, 10**12, 10**15, 10**18):
        for n in (65, 100, 777):
            for p in (1, 2, 3):
                a = rng.randint(1, 9); h = rng.randint(1, 5)
                est = mo.hp_range_sum(a, h, start, start + n, p)
                ex = float(sum(F(1, a + h * (start + t)) ** p for t in range(n)))
                ok(abs(est - ex) <= 1e-12 * ex, f"far-out hp {a} {h} {start} {n} {p}: {est} vs {ex}")
    for e in (39, 40, 80, 150, 299):
        v = mo.harmonic_approx(10**e)
        ok(abs(v - (e * math.log(10) + mo.EULER_GAMMA)) < 1e-9, f"H(10^{e})")
    for n, d in ((10**10, 5), (10**20, 3), (7, 200)):
        v = mo.hp_omni_harmonic_approx(n, d)
        ok(abs(v - (d * math.log(n) + mo.EULER_GAMMA)) < 1e-9, f"H({n}^{d})")


def test_geometry_faces_by_enumeration():
    for d in range(0, 7):
        # cube faces: each coordinate is 0, 1 or free
        cnt = {}
        for f in itertools.product((0, 1, None), repeat=d):
            k = sum(x is None for x in f)
            cnt[k] = cnt.get(k, 0) + 1
        for k in range(d + 1):
            eq(mo.cube_faces(d, k), cnt.get(k, 0), "cube faces")
            eq(mo.simplex_faces(d, k), sum(1 for _ in itertools.combinations(range(d + 1), k + 1)))
        verts = [(i, s) for i in range(d) for s in (1, -1)]
        for k in range(d):
            c = sum(1 for S in itertools.combinations(verts, k + 1) if len({i for i, _ in S}) == k + 1)
            eq(mo.cross_polytope_faces(d, k), c, "cross faces")


def test_geometry_volumes():
    for d in range(1, 9):
        for a in (1, 2, F(3, 2)):
            G = [[F(a) ** 2 if i == j else F(a) ** 2 / 2 for j in range(d)] for i in range(d)]
            eq(mo.simplex_volume_squared(d, a), _det(G) / math.factorial(d) ** 2, "simplex gram")
            close(mo.simplex_volume(d, a), math.sqrt(_det(G)) / math.factorial(d))
            # cross-polytope = 2^d orthant simplices with legs R
            eq(mo.cross_polytope_volume(d, a), 2 ** d * F(a) ** d / math.factorial(d))
            eq(mo.cube_volume(d, a), F(a) ** d)
            eq(mo.cube_surface(d, a), 2 * d * F(a) ** (d - 1))
        close(mo.ball_volume(d, 1), math.pi ** (d / 2) / math.gamma(d / 2 + 1), 1e-13)
        c, m = mo.ball_volume_exact_parts(d)
        close(float(c) * math.pi ** m, mo.ball_volume(d), 1e-13)
        if d >= 3:
            close(mo.ball_volume(d, 1), 2 * math.pi / d * mo.ball_volume(d - 2, 1), 1e-13, "ball recurrence")
        close(mo.ball_surface(d, 2), d * mo.ball_volume(d, 2) / 2)
    close(mo.cross_polytope_surface(2, 1), 4 * math.sqrt(2))
    close(mo.cross_polytope_surface(3, 1), 8 * math.sqrt(3) / 2)
    close(mo.simplex_surface(3, 1), 4 * math.sqrt(3) / 4)
    rr = random.Random(5)
    for d in (2, 3, 4):          # Monte Carlo cross-check, loose tolerance
        N = 60000
        inb = sum(sum(rr.uniform(-1, 1) ** 2 for _ in range(d)) <= 1 for _ in range(N))
        ok(abs(inb / N * 2 ** d - mo.ball_volume(d)) < 0.08 * mo.ball_volume(d), "ball monte carlo")


def test_geometry_power_sum():
    for _ in range(100):
        shape = R.choice(mo.SHAPES)
        d, a, h, n, p = R.randint(1, 4), R.randint(0, 9), R.randint(0, 5), R.randint(1, 20), R.randint(1, 3)
        brute = sum(mo.shape_volume(shape, d, a + h * t) ** p for t in range(n))
        if shape in ("cube", "cross"):
            eq(mo.geometry_power_sum(shape, d, a, h, n, p), brute)
        else:
            close(mo.geometry_power_sum(shape, d, a, h, n, p), brute, 1e-12)


def test_bridge():
    for _ in range(100):
        sides = [R.randint(1, 5) for _ in range(R.randint(1, 4))]
        X = mo.omni_count_sides(sides)
        for k in range(X):
            eq(mo.coords_to_index(mo.index_to_coords(k, sides), sides), k)
    eq(mo.omni_count(7, 3), 343)
