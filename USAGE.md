# Using multiomniandrometocs

A practical guide with examples you can paste. Every output shown here was produced by
running the code with version 0.1.1.

```
pip install multiomniandrometocs
```

```python
import multiomniandrometocs as mo
from fractions import Fraction as F
```

Exact answers come back as `int` or `Fraction`. Estimates come back as `float`.
`mo.guarantee("name")` tells you which one a function gives.

---

## 1. Arithmetic progressions (AP): a, a+h, a+2h, ...

```python
mo.ap_sum(3, 2, 10)                       # 120      3 + 5 + ... + 21
mo.ap_power_sum(3, 2, 10, p=2)            # 1770     sum of squares, no loop
mo.ap_omni_sum(3, 2, n=2, d=3, p=2)       # 968      X = n**d = 8 terms, squared
mo.ap_midpoint_power_sum(3, 2, 8, p=2)    # 968      same answer, midpoint form
mo.ap_power_sum_ladder(3, 2, 8, p=2)      # 968      same answer, difference ladder
mo.ap_index_of(3, 2, 100, 51)             # 24       position of 51, or -1
mo.ap_count_le(3, 2, 100, 50)             # 24       how many terms are <= 50
```

Any whole power `p` works; the work depends on `p`, not on how many terms there are.
Use `ap_range_sum(a, h, i, j, p)` for terms `i .. j-1`.

## 2. Geometric progressions (GP): a, a r, a r^2, ...

```python
mo.gp_sum(2, 3, 10)                       # 59048
mo.gp_power_sum(2, F(1, 2), 5, p=2)       # Fraction(341, 64)   exact for fractions
mo.gp_product(2, 3, 4)                    # 11664
mo.gp_omni_sum(2, 3, n=2, d=2)            # 80
mo.gp_index_of(2, 3, 50, 2 * 3**20)       # 20
```

`gp_log_abs_product(a, r, n)` gives the logarithm when the product is too big to write out.

## 3. Harmonic progressions (HP): 1/a, 1/(a+h), 1/(a+2h), ...

HP sums have no finite closed form, so there are two kinds of answer:

```python
mo.hp_sum_exact(1, 1, 10)                 # Fraction(7381, 2520)   exact, adds every term
mo.hp_sum(1, 1, 10)                       # 2.9289682539682538     estimate, constant work
mo.hp_sum(1, 1, 10**12)                   # 28.208236780830582
mo.harmonic_approx(10**100)               # 230.8357249643061     H(X) for huge X
```

`hp_sum` has a relative error of about 1e-12. Use `hp_sum_exact` when you need the exact value
and the count is small enough to loop over.

## 4. Geometry in any dimension

Volume is `k(d) * s**d` for the d-ball, d-cube, d-simplex and cross-polytope.

```python
mo.cube_volume(4, 3)                      # 81        4-cube with side 3
mo.ball_volume(4, 2.0)                    # 78.95683520871486   4-ball, radius 2
mo.ball_volume_exact_parts(4)             # (Fraction(1, 2), 2)  so V = (1/2) * pi**2 * R**4
mo.shape_volume("simplex", 3, 2.0)        # 0.9428090415820634
```

Cube and cross-polytope answers are exact; ball (because of pi) and simplex (square roots)
are floats. `shape_faces`, `geometry_power_sum` and `fill_factor` are there too.

## 5. The omnidimensional bridge X = n**d

```python
mo.omni_count(10, 6)                      # 1000000
mo.coords_to_index((1, 2, 3), (4, 5, 6))  # 45
mo.index_to_coords(45, (4, 5, 6))         # (1, 2, 3)
```

---

## 6. One segment: OmniSegment

A segment is one run of any family, stored as a rule instead of a list.

```python
g = mo.OmniSegment("AP", 3, 2, 8)
g.values()                                # [3, 5, 7, 9, 11, 13, 15, 17]
g.total(2)                                # 968
g.power_sum(2, 5, 1)                      # 27   terms 2..4

cube = mo.OmniSegment("AP", 3, 2, dim=3, side=2)   # 2 x 2 x 2 grid, 8 values
cube.total(2)                             # 968
```

Families are `"AP"`, `"GP"`, `"HP"` and `"GEO"` (with `shape=` and `geo_dim=`).

## 7. Many segments: MultiOmni

Real data is rarely one progression. `MultiOmni` stores it as segments plus a few exceptions.

```python
vals = [5, 8, 11, 14, 17, 40, 80, 160, 320, 7]
m = mo.MultiOmni.from_values(vals)
m.segs        # AP(5, +3, 5 terms), GP(40, x2, 4 terms), AP(7, 1 term)

m.range_sum(2, 9, p=3)                    # 37448988  same as summing vals[2:9] cubed
m.total()                                 # 662
m.kth_smallest(4)                         # 14
m.median_low()                            # 14
m.count_le(100)                           # 8
m.index_of(160)                           # 7
m[6]                                      # 80
```

A range sum takes three steps: the left part segment, running totals over whole segments,
and the right part segment.

Split until everything is exact (the omni tree):

```python
r, depth = mo.MultiOmni.refit([5, 8, 11, 14, 17, 20, 24, 26], b=2)
r.segs        # AP(5,+3,4), AP(17,+3,2), AP(24,+2,2)
depth         # 3
r.total()     # 125
```

Save and load (the JavaScript library reads the same JSON):

```python
import json
text = json.dumps(m.to_dict())
m2 = mo.MultiOmni.from_dict(json.loads(text))
```

## 8. Irregular reports to daily values

```python
days, values, segs = mo.irregular_to_daily([0, 3, 7], [10, 40, 100])
# days   [1, 2, 3, 4, 5, 6, 7]
# values [60/7, 10, 80/7, 90/7, 100/7, 110/7, 120/7]   gap totals stay exactly 30 and 60
```

`fit_ap(values)` and `piecewise_fit(values)` fit AP pieces to noisy data, keeping the totals of
powers 1 and 2 exact.

---

## 9. Hybrid data structures

```python
A = mo.OmniArray.from_values(list(range(0, 1000, 3)))   # 334 values, 1 segment
A[10] = 7                                 # point update, kept as an exception
A.range_sum(5, 50, 2)                     # 362704

S = mo.OmniStack()
S.push_run("AP", 0, 1, 10**12)            # a trillion values in one run
S.pop_many(5, 1)                          # 4999999999985   sum of the top 5
len(S)                                    # 999999999995

Q = mo.OmniQueue()                        # the same idea, first in first out
L = mo.OmniLinkedList([g])                # nodes are whole segments

mo.box_sum(1, [2, 3], [0, 0], [3, 4], 2)  # 842   sum over a 3 x 4 box of (1 + 2i + 3j)**2

mo.grid_counts(3, 3)                      # (27, 54)  nodes and edges of a 3x3x3 grid
mo.grid_dist((0, 0, 0), (2, 3, 1))        # 6
mo.grid_paths((0, 0), (3, 4))             # 35   shortest paths, no BFS
```

`OmniTensor(shape, tile, params)` handles tiled grids in any dimension, and `OmniGridChain`
joins grid blocks.

## 10. Exact or estimate?

```python
mo.guarantee("ap_power_sum")   # 'exact'
mo.guarantee("hp_sum")         # 'estimate: relative error about 1e-12 (digamma / Hurwitz zeta)'
mo.GUARANTEES                  # the full table
mo.WHERE_NORMAL_WINS           # when a plain list, prefix array or hash set is the better choice
```

In short: these structures win when data follows patterns (fewer stored numbers, exact answers,
fast range questions). For random data, single lookups or graphs that are not grids, normal
structures are better.

## 11. Running the tests

```
pip install pytest
python -m pytest              # every formula checked against brute force, about 104,000 checks
MO_SEED=7 python -m pytest    # again with another random seed
```
