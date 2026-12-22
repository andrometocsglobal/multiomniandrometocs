# multiomniandrometocs (Python)

Kumaran Kanniappan's omnidimensional formulas for the four families (AP, GP, HP and geometry),
multi-omnidimensional segments, and hybrid data structures and algorithms built on them.
Pure Python 3.10+, no dependencies. Step-by-step examples are in [USAGE.md](https://github.com/andrometocsglobal/multiomniandrometocs/blob/main/USAGE.md). A JavaScript/TypeScript library with the same API shape
(camelCase names) and the same JSON format lives next to this one.

```python
import multiomniandrometocs as mo

mo.ap_omni_sum(3, 2, n=2, d=3, p=2)        # 968, exact: sum of (3 + 2t)^2 over X = 2^3 terms
mo.gp_omni_sum(2, 3, n=2, d=2)              # exact GP sum over X = n^d terms
mo.hp_sum(1, 1, 10**9)                      # ESTIMATE (float), constant work
mo.hp_sum_exact(1, 1, 50)                   # exact Fraction, O(n) work
mo.shape_volume("simplex", 3, 2.0)          # geometry: V(d) = k(d) * s^d

# multi-omni: raw values -> segments + exceptions, then closed-form answers
m = mo.MultiOmni.from_values([5, 8, 11, 14, 17, 40, 80, 160, 320])
m.range_sum(2, 9, p=3)                      # left piece + running totals + right piece
m.kth_smallest(4); m.count_le(100); m.index_of(160)
```

## The four families

| Family | Term | Sums | Notes |
|---|---|---|---|
| AP | a + h t | `ap_sum`, `ap_power_sum` (Faulhaber), `ap_midpoint_power_sum` (midpoint form), `ap_power_sum_ladder` (finite-difference ladder), `ap_omni_sum` (X = n^d) | all exact |
| GP | a r^t | `gp_sum`, `gp_power_sum`, `gp_product`, `gp_omni_sum`, `gp_omni_product` | exact for rationals |
| HP | 1 / (a + h t) | `hp_sum` (digamma / Hurwitz zeta), `harmonic_approx` (Euler-Maclaurin), `hp_sum_exact`, `harmonic_exact` | no closed form: fast answers are estimates, exact answers cost O(n) |
| Geometry | k(d) s^d for ball, cube, simplex, cross-polytope | `shape_volume`, `shape_faces`, `geometry_power_sum`, `ball_volume_exact_parts` | exact for cube and cross-polytope, float for ball (pi) and simplex (square root) |

The omnidimensional bridge: `omni_count(n, d) = n**d`, `coords_to_index`, `index_to_coords`.

## Multi-omni

`OmniSegment(family, a, h, length, dim=..., side=..., shape=..., geo_dim=...)` is one closed-form
run. `MultiOmni(segments, exceptions)` joins K segments plus E stray values.

- `range_sum(i, j, p)`: three steps (left piece, running totals over whole segments, right piece).
- Pad and clip on a grid: `grid_total - pad_total + clip_total` (`pad_clip_total`).
- `refit(values, b)`: the recursive leftover refit (omni tree) that splits until every leaf is exact.
- `irregular_to_daily`, `fit_ap`, `piecewise_fit`: irregular reports turned into daily AP pieces whose
  totals of powers 1 and 2 stay exact.

## Hybrid data structures and algorithms

| Structure | What it does in closed form |
|---|---|
| `OmniArray` | segments + Fenwick tree over segment totals: get O(log K), range power-sum O(log K + p^2), point set O(log K) |
| `OmniStack`, `OmniQueue` | runs of any family: `push_run` and `pop_many(m, p)` in O(1) per run |
| `OmniLinkedList` | nodes are whole segments |
| `box_sum`, `OmniTensor` | power sums over boxes of affine tiles in any dimension |
| `grid_counts`, `grid_dist`, `grid_paths`, `OmniGridChain` | counts, distances and shortest-path counts on grids without BFS |
| order statistics | `count_le`, `kth_smallest`, `median_low`, `index_of` by searching monotone runs |

## Exact versus estimate

Every public function is listed in `mo.GUARANTEES` (`mo.guarantee("hp_sum")`). Exact answers are
`int` or `Fraction` (floats given as input are read exactly). Estimates are `float`:
HP sums (relative error about 1e-12), ball and simplex geometry, and the fitted daily values.
Inside a `MultiOmni`, estimates are added up exactly before rounding, so one huge estimate never
swamps a small one.

## Where normal structures still win

See `mo.WHERE_NORMAL_WINS`. In short: random or noisy data (K close to N, nothing to compress),
a single lookup, single push/pop (list and deque are in C), many scattered range updates (lazy
segment tree), arbitrary membership tests (hash set), graphs that are not grids, and HP sums
when you need exact answers.

One measured example (1,000,000 values in 50 AP runs, 2,000 random range sums of squares,
CPython 3.13): `MultiOmni.range_sum` took about 7 microseconds per query and stores 50 segments;
a built prefix-sum array took about 0.5 microseconds but stores 1,000,001 numbers; a plain loop
took about 10 milliseconds. Building the segments from raw values took about 0.7 seconds.

## JSON interchange

`segment.to_dict()`, `OmniSegment.from_dict(...)`, `MultiOmni.to_dict()` and `MultiOmni.from_dict(...)`
use plain JSON. Numbers are strings, and fractions are written `"p/q"`, so values survive exactly.
The JavaScript library reads and writes the same format.

## Tests

```
python3 -m pytest          # checks every formula against brute force on random inputs
MO_SEED=7 python3 -m pytest   # the same with another random seed
```

## License

Apache License 2.0. See the LICENSE file.
