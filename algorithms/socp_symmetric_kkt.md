# Experimental symmetric SOCP KKT

The [SOCP chapter](socp.md) introduces the dual equation and the
scaling. Here the elimination is arranged so that the off-diagonal blocks of
the Newton matrix are transposes. A scalar illustration is
$\begin{pmatrix}1&1\\1&-1\end{pmatrix}$, which has eigenvalues
$\sqrt2$ and $-\sqrt2$. Symmetry alone does not allow Cholesky, hence the
interest in an LDL factorization for this system.

The sparse SOCP solver has an opt-in backend selected by the **presence** of
`GMB_SOCP_LDL`. It is disabled by default. It applies to nonnegative cones
and SOC blocks of at most 32 coordinates, the existing NT scaling limit.
Larger SOC blocks retain the existing path. This does not change the SDP
solver or implement a homogeneous embedding.

The default NT/LU speedup from the second-order corrector is described in
[socp_mehrotra_correction.md](socp_mehrotra_correction.md). It does not promote
this experimental backend; QD retains its prior centering-only corrector.

## Linear equations

With residuals `rd = c + E'y - G'lambda`, `rp = Ex-d`, and
`rg = Gx+h-s`, the direct NT direction satisfies

```
E dx                         = -rp
E' dy - G' dlambda           = -rd
ds                           = rg + G dx
ds + Q(w) dlambda            = -Q(w)lambda + sigma*mu*Q(w)s^{-1}
```

`Q(w)` is the SOC Jordan quadratic representation; on a nonnegative
coordinate it is `s/lambda`. Eliminating `ds` gives the symmetric system

```
[ 0   E'   -G'  ] [ dx      ]   [ -rd                                  ]
[ E   0     0   ] [ dy      ] = [ -rp                                  ]
[-G   0   -Q(w) ] [ dlambda ]   [ rg + Q(w)(lambda - sigma*mu*s^{-1})    ]
```

This is an NT system, not the nonsymmetric unscaled arrow system used by
the legacy LU fallback. The old matrix cannot simply be handed to LDL.
The direct path also avoids constructing a numerical inverse of `Q(w)`.
Near a cone boundary, that inverse and the original matrix need not be
mutually accurate enough to serve as independent numerical oracles.

## Factorization and acceptance

`SocpKkt` retains the CSC pattern, locations of the changing cone entries,
ordering, elimination tree, factor storage and solve/refinement buffers.
Only cone values and numerical factors change between iterations.
The predictor and corrector share the same numerical factors.
The nonnegative orthant contributes one stored value per coordinate.
Each Lorentz block stores its own square matrix, so its storage is
independent of the size of the orthant. The dense equality workspace
belongs to the normal-equation direction and is allocated on its first use.

`SpQd` applies symmetric max-entry equilibration and a signed diagonal
shift of `1e-10` in equilibrated coordinates: positive on primal variables,
negative on equality and cone variables. Fixed scalar pivots are accepted
only with the expected sign. This backend is intended for quasi-definite
systems, not arbitrary symmetric indefinite matrices.

Every solve is checked against the **unregularized** symmetric matrix.
The maximum residual divided by `1 + max(abs(rhs))` must be at most `1e-8`.
The residual accumulation retains the rounding error of each product
and sum. This matters when large terms cancel in a row of the KKT matrix.
Up to four correction solves are allowed, stopping on stagnation. Failure
leaves the caller's RHS unchanged. A rejected IPM direction disables this
backend for that solve and restarts the same iteration through the legacy
engine, before modifying the iterate. Scaling or factorization refusal also
retains the legacy path. Final publication uses the existing IPM stopping
criteria and public solution checks; tolerances are unchanged.

### Wide Lorentz blocks

`GMB_SOCP_LDL_WIDE=1` enables a separate experimental route for
large, equality-heavy sparse models. A Lorentz block with
$w=(w_0,\bar w)$, $r=\|\bar w\|_2$ and $\rho=w_0^2-r^2$ has

$$
Q(w)=\rho I+2r(w_0+r)e_+e_+^T-2r(w_0-r)e_-e_-^T,
\qquad e_\pm=(1,\pm\bar w/r)/\sqrt{2}.
$$

When $r=0$, only the diagonal remains. The two rank-one terms
become two signed border columns, ordered after the sparse core.
The storage for a block of dimension $m$ is $O(m)$.
Eliminating the border recovers the original Newton equations.
The direction gate checks the unregularized residual after this
elimination. Krylov refinement reuses the LDL factor when ordinary
refinement stalls.

In the second-order corrector, $W=Q(\sqrt w)$ and $Q(w)=W^2$.
The wide branch forms the contribution to the Newton right-hand
side using $Wq$ directly. This avoids forming $W^{-1}q$ and then
multiplying it by $Q(w)$ near the cone boundary. At publication,
the solver can snap near-active singleton bounds with a positive
multiplier and reconstruct their zero-cost affine cone copies.
An equality or bound can contribute a signed error to the measured
complementarity. In the original CBF coordinates, stationarity implies

$$
c^Tx+b^Ty = x^Tz + (Ax+b)^Ty .
$$

The gap on the left can be small even when the two products on the
right are individually large. The wide route checks both products
and keeps a polished candidate when the primal and complementarity
checks pass. If the candidate fails, the interior-point method
continues from the original iterate.
[Measurements and reproduction](../docs/mittelmann.md#wide-cone-augmented-kkt)

### Fixed-axis rotated epigraphs

If a private rotated-cone block has one fixed axis `a > 0`, its
other axis `t` bounds a squared norm. If the objective increases
with `t`, the smallest admissible value is optimal at fixed `v`.

$$
2at\geq\|v\|_2^2
\quad\Longrightarrow\quad
t_*(v)=\frac{\|v\|_2^2}{2a}.
$$

If one tail coordinate of a parent is a positive multiple of a
child epigraph with one affine tail, eliminating the child gives
a fourth power in the parent's objective. The implementation
recognizes these affine equalities and singleton bounds in the
sparse input. It checks that cone coordinates have private
definitions and that every zero-cost epigraph has exactly one
parent. The reduced problem is a box-constrained convex sum
of weighted squares and fourth powers of affine expressions.

Let `r` be an affine residual with coefficient vector `v` and
positive weight `w`. A squared term contributes `2w vvᵀ` to the
Hessian, and a fourth power contributes `12wr² vvᵀ`. Primal applies
these rank-one terms directly to vectors in diagonally preconditioned
conjugate gradients. At each Newton step it excludes active
coordinates whose descent direction points out of the box,
projects the trial point onto the box,
and backtracks against the reduced objective.

For example, one child can impose `u ≥ x²`, and a parent can impose
`t ≥ (x − 3/4)² + u² + (v − 2)²` with `x,v ∈ [0,1]`. The
reduced derivative in `x` is `2(x − 3/4) + 4x³`, which vanishes
at `x = 1/2`. The other coordinate reaches its upper bound
`v = 1`. The lifted point has `u = 1/4` and objective `t = 9/8`.

In `socp.c`, `socp_reduce_epigraphs` reconstructs the primal
epigraphs from children to parents and propagates the dual weights
in the reverse order. It checks stationarity, cone feasibility,
gap and complementarity in the original affine system before
copying the candidate to the caller. Selecting the reduction
depends on the affine structure at any cone width. If the pattern
or certificate fails, the sparse interior-point method continues
with its usual KKT selection. T368 checks the worked example,
dispatch on an input with small cones only, and refusal of a
negative child coefficient.
[Large SOCP results](../BENCHMARKS.md#riduzione-degli-epigrafi-ruotati)

## Evidence and limits

T284 checks sparse LDL against known points and dense LU, including numerical
refactorization with structural zeros, changed scaling, and fixed border columns.
T285 checks all
equations of independently assembled symmetric systems and rejection of
invalid data. T286 checks public primal/dual feasibility, objective and gap
on coupled SOCs, unequal costs and rotated cones, against the legacy solver.

The initial inverse-based integration failed its residual gate and was
slower; it was replaced rather than accepted with a looser tolerance.
In the first 31 alternating before/after pairs, at `-O2`, SOCP 120 changed
from 1.566 to 1.185 ms and SOCP 200 from 2.820 to 1.087 ms. These are
targeted measurements, not a refreshed canonical benchmark table or proof
of parity with Clarabel.

On checkpoint `5f7c3c1`, both default and opt-in full suites pass 5168 checks.
The opt-in full ASan+UBSan run passed 5162 and failed six numerical checks,
four in T244 and two in T197, without an ASan/UBSan diagnostic; they also
failed with `socp.c` and `linalg.c` rebuilt from `2a71577`, so they did not
originate in this backend. Their cause is rounding-dependence: the same
checks fail at `-O0`/`-O1` and without vectorised or fused sums.

T286 itself exposed one more case when built without FMA
(`-ffp-contract=off`): its **legacy-route** run of the 60 coupled cones
diverged, because the R+/SOC ratio test returned negative steps once a
coordinate had rounded below zero. With that fixed (`step_len` returns 0),
the T244 fix in `sdp.c` (augmented R+ block when a direction misses its own
primal rows) and the T83 tolerance derived from the objective error, the
opt-in ASan+UBSan suite passes 5166/5168: only T197 (opt-in HSD, issue #11)
remains, on the builds listed in the README. ASan alone passes 5168/0.

A follow-up review corrects another ratio-test defect: for a linear SOC
boundary equation `B*a+C <= 0`, an upper step bound exists when `B>0`.
T287 covers inward/outward directions with exact known steps, quadratic
crossings and the rounded-negative R+ guard. The full O2 suite now passes
5176 checks with both backends; full ASan+UBSan runs pass 5174 and fail
only the two T197 checks with either backend, without sanitizer diagnostics.
See the independent validation and remaining
HSD diagnosis in [the regression analysis](../docs/sanitizer-regression-analysis.md).

A separate 31-pair confirmation gives SOCP 120: 1.736 → 1.307 ms and SOCP
200: 3.151 → 1.125 ms. A contemporaneous 21-run comparison against Clarabel
0.11.1, including its solver construction, gives 1.357 vs 0.582 ms on SOCP
120 and 1.138 vs 0.864 ms on SOCP 200. The corresponding Clarabel solve-only
medians are 0.292 and 0.565 ms. Primal's maximum measured row/cone violations
on SOCP 200 are 2.62e-10/2.60e-10, measured dual violations are zero, and the
absolute objective gap is below 1.7e-8. These results concern this family;
they do not establish general parity. Default routing remains unchanged.
