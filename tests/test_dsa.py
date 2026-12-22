import itertools, random
from collections import deque
from fractions import Fraction as F
import multiomniandrometocs as mo
from _checks import eq, ok
from test_multi import rseg

R = random.Random(int(__import__("os").environ.get("MO_SEED", 99)))


def test_omni_array_random_ops():
    for _ in range(120):
        segs = [rseg(fams=("AP", "GP", "GEO"), exact_only=True) for _ in range(R.randint(1, 5))]
        A = mo.OmniArray(segs)
        L = A.to_list()
        for _ in range(25):
            op = R.random()
            if op < 0.2 and L:
                i = R.randrange(len(L)); v = R.randint(-50, 50); A.set(i, v); L[i] = v
            elif op < 0.35:
                i = R.randint(0, len(L)); v = R.randint(-50, 50); A.insert(i, v); L.insert(i, v)
            elif op < 0.45 and len(L) > 1:
                i = R.randrange(len(L)); A.delete(i); del L[i]
            elif op < 0.55:
                v = R.randint(-50, 50); A.append(v); L.append(v)
            elif op < 0.65 and all(g.family == "AP" for g in A.segs):
                l = R.randint(0, len(L)); r = R.randint(l, len(L)); a, h = R.randint(-5, 5), R.randint(-3, 3)
                A.add_ap(l, r, a, h)
                for t in range(l, r):
                    L[t] = L[t] + a + h * (t - l)
            elif op < 0.7:
                A.compact()
            i = R.randint(0, len(L)); j = R.randint(i, len(L)); p = R.randint(1, 3)
            eq(A.range_sum(i, j, p), sum(F(v) ** p for v in L[i:j]), "array range")
            if L:
                k = R.randrange(len(L))
                eq(A.kth_smallest(k), sorted(L)[k])
                eq(A[k], L[k])
        eq(A.to_list(), L)


def test_stack_and_queue():
    for _ in range(150):
        S, Q = mo.OmniStack(), mo.OmniQueue()
        ls, lq = [], deque()
        for _ in range(60):
            op = R.random()
            if op < 0.35:
                v = R.choice([R.randint(-9, 9), (ls[-1] + 3) if ls else 1, (ls[-1] * 2) if ls else 2])
                S.push(v); ls.append(v); Q.put(v); lq.append(v)
            elif op < 0.55:
                g = rseg(exact_only=R.random() < 0.9)
                S.push_run(g); ls += g.values(); Q.put_run(g); lq.extend(g.values())
            elif op < 0.7 and ls:
                eq(S.pop(), ls.pop()); eq(Q.get(), lq.popleft())
            elif op < 0.9 and ls:
                m = R.randint(1, len(ls)); p = R.randint(1, 3)
                want_s = sum(F(v) ** p if not isinstance(v, float) else v ** p for v in ls[-m:])
                want_q = sum(F(v) ** p if not isinstance(v, float) else v ** p for v in list(lq)[:m])
                got_s, got_q = S.pop_many(m, p), Q.get_many(m, p)
                for got, want in ((got_s, want_s), (got_q, want_q)):
                    if isinstance(got, float) or isinstance(want, float):   # HP or ball/simplex inside: estimate
                        ok(abs(got - float(want)) <= 1e-9 * max(1, abs(float(want))))
                    else:
                        eq(got, want)
                del ls[-m:]
                for _ in range(m):
                    lq.popleft()
            eq(len(S), len(ls)); eq(len(Q), len(lq))
            eq(S.to_list(), ls, f'S {S.runs}'); eq(Q.to_list(), list(lq), f'Q {[(e[0], e[1]) for e in Q.q] if hasattr(Q, "q") else Q.__dict__}')
    S = mo.OmniStack()
    for v in (3, 6, 12, 24, 48):
        S.push(v)
    eq(len(S.runs), 1, "push turns 3, 6, 12 into a GP run")
    S.push_run("AP", 0, 1, 10 ** 12)
    eq(S.pop_many(10 ** 12 // 2), sum(range(10 ** 12 // 2, 10 ** 12)) if False else (10 ** 12 // 2) * (10 ** 12 // 2 + 10 ** 12 - 1) // 2)


def test_linked_list():
    for _ in range(150):
        segs = [rseg(exact_only=True) for _ in range(R.randint(1, 5))]
        LL = mo.OmniLinkedList(segs)
        L = [v for g in segs for v in g.values()]
        for _ in range(20):
            op = R.random()
            if op < 0.4:
                i = R.randint(0, len(L)); v = R.randint(-30, 30); LL.insert(i, v); L.insert(i, v)
            elif op < 0.7 and L:
                i = R.randrange(len(L)); LL.delete(i); del L[i]
            elif op < 0.8:
                LL.compact()
            p = R.randint(1, 3)
            eq(LL.total(p), sum(F(v) ** p for v in L))
            if L:
                i = R.randrange(len(L)); eq(LL[i], L[i])
        eq(LL.to_list(), L)


def test_box_sum_and_tensor():
    for _ in range(200):
        d = R.randint(1, 4)
        a, hs = R.randint(-9, 9), [R.choice([R.randint(-4, 4), F(R.randint(-5, 5), 3)]) for _ in range(d)]
        sides = [R.randint(1, 5) for _ in range(d)]
        lo = [R.randint(0, s) for s in sides]
        hi = [R.randint(l, s) for l, s in zip(lo, sides)]
        p = R.randint(1, 4)
        brute = sum((a + sum(h * i for h, i in zip(hs, idx))) ** p
                    for idx in itertools.product(*[range(l, h) for l, h in zip(lo, hi)]))
        eq(mo.box_sum(a, hs, lo, hi, p), brute, "box")
    for _ in range(60):
        d = R.randint(1, 3)
        tile = [R.randint(1, 3) for _ in range(d)]
        nt = [R.randint(1, 3) for _ in range(d)]
        shape = [t * n for t, n in zip(tile, nt)]
        params = {T: (R.randint(-9, 9), [R.randint(-3, 3) for _ in range(d)]) for T in itertools.product(*[range(n) for n in nt])}
        cells = list(itertools.product(*[range(s) for s in shape]))
        exc = {c: R.randint(-50, 50) for c in R.sample(cells, min(len(cells), R.randint(0, 5)))}
        T = mo.OmniTensor(shape, tile, params, exc)
        for _ in range(6):
            lo = [R.randint(0, s) for s in shape]
            hi = [R.randint(l, s) for l, s in zip(lo, shape)]
            p = R.randint(1, 3)
            brute = sum(T.value(c) ** p for c in itertools.product(*[range(l, h) for l, h in zip(lo, hi)]))
            eq(T.box(lo, hi, p), brute, "tensor box")


def _bfs(adj, s):
    dist, paths, q = {s: 0}, {s: 1}, deque([s])
    while q:
        u = q.popleft()
        for w in adj(u):
            if w not in dist:
                dist[w] = dist[u] + 1; paths[w] = paths[u]; q.append(w)
            elif dist[w] == dist[u] + 1:
                paths[w] += paths[u]
    return dist, paths


def test_grid_graphs_vs_bfs():
    for d in range(1, 5):
        for n in range(1, 5 if d < 4 else 4):
            sides = [n] * d
            nodes = list(itertools.product(range(n), repeat=d))
            E = sum(len(mo.grid_neighbors(u, sides)) for u in nodes) // 2
            eq(mo.grid_counts(n, d), (len(nodes), E))
            eq(mo.grid_counts_sides(sides), (len(nodes), E))
            s = R.choice(nodes)
            dist, paths = _bfs(lambda u: mo.grid_neighbors(u, sides), s)
            for v in nodes:
                eq(mo.grid_dist(s, v), dist[v]); eq(mo.grid_paths(s, v), paths[v])
    for _ in range(20):
        blocks = [(R.randint(1, 4), R.randint(1, 3)) for _ in range(R.randint(1, 4))]
        G = mo.OmniGridChain(blocks)
        nodes = [(b, c) for b, (n, d) in enumerate(blocks) for c in itertools.product(range(n), repeat=d)]

        def adj(x):
            b, c = x; n, d = blocks[b]
            out = [(b, w) for w in mo.grid_neighbors(c, [n] * d)]
            if c == (n - 1,) * d and b + 1 < len(blocks):
                out.append((b + 1, (0,) * blocks[b + 1][1]))
            if c == (0,) * d and b > 0:
                pn, pd = blocks[b - 1]; out.append((b - 1, (pn - 1,) * pd))
            return out
        E = sum(len(adj(x)) for x in nodes) // 2
        eq(G.counts(), (len(nodes), E))
        s = R.choice(nodes)
        dist, paths = _bfs(adj, s)
        for v in nodes:
            eq(G.dist(s[0], s[1], v[0], v[1]), dist[v]); eq(G.paths(s[0], s[1], v[0], v[1]), paths[v])
