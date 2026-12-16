# Quadratic programming

**Implementation files**. `ipm.c`, `primal_std.c`, `primal_optimize.c`,
`primal_quad.c`, and `stdform.c`.

## Learning objectives and prerequisites

After this chapter you can:

- state a convex QP, derive its optimality conditions and its Newton system,
  and explain why the Hessian must be positive semidefinite;
- derive the elimination of one private slack per row and reconstruct the
  eliminated components;
- say which of PRIMAL's QP engines runs for a given model and what each costs;
- say how a convex quadratic *constraint* is rewritten, and what PRIMAL does
  with a QP whose Hessian is not convex.

Prerequisites: [interior point for LP](interior_point.md) (this chapter changes
only the linear algebra of that iteration), eigenvalues of symmetric matrices,
[problem formulations](problem_formulations.md).

## The convex QP and its optimality conditions

$$
\min_x\ \tfrac12x^\top Qx+c^\top x\quad\text{s.t.}\quad Ax=b,\ x\ge0,
\qquad Q=Q^\top\succeq0 .
$$

The objective is convex exactly when $Q\succeq0$: its Hessian is $Q$ and a
function is convex iff its Hessian is positive semidefinite everywhere. For a
convex problem the KKT conditions are necessary and sufficient. With multipliers
$y$ for $Ax=b$ and $z\ge0$ for $x\ge0$,

$$
Qx+c-A^\top y-z=0,\qquad Ax=b,\qquad x_jz_j=0,\qquad x,z\ge0 .
$$

If $Q$ is *not* positive semidefinite a KKT point need not be a minimizer. The
last section shows what PRIMAL does with such a model.

## The Newton system

The interior-point iteration of [the LP chapter](interior_point.md) is unchanged
except for the dual residual, $r_d=Qx+c-A^\top y-z$, and the linear system.
Linearizing the first KKT equation and eliminating $\Delta z=X^{-1}(q-Z\Delta x)$
as before gives, with $D=X^{-1}Z$ and $M=Q+D$,

$$
M\,\Delta x-A^\top\Delta y=u,\qquad A\,\Delta x=-r_p,\qquad
u=X^{-1}q-r_d ,
$$

where $q=-x\odot z$ for the predictor and
$q=\sigma\mu\mathbf1-x\odot z-\Delta x_a\odot\Delta z_a$ for the corrector. Then
$\Delta z=Q\Delta x-A^\top\Delta y+r_d$. $M$ is positive definite whenever
$Q\succeq0$ and $x,z>0$.

**What PRIMAL regularizes.** The sparse engine (`ipm_solve_qp_csc`) uses
$D_{jj}=(z_j+d_d)/(x_j+d_p)$ with $d_p=\delta(1+\bar x)$, $d_d=\delta(1+\bar z)$ and
$\delta=10^{-6}$ at the start, and replaces the second equation by
$A\Delta x+\delta\Delta y=-r_p$. Once the primal residual and gap pass their
tolerances, the sparse engine tries $\delta=\max(10^{-12},\min(10^{-6},\mu))$
to reduce the perturbation in the final stationarity steps.
PRIMAL uses the exact diagonal $D_{jj}=z_j/x_j$ on the large sparse
augmented route and on smaller systems whose private bound elimination
halves the primal dimension. It chooses the dual shift using the objective coefficient
scale in standard form,

$$
s=\max\left(1,\lVert c\rVert_\infty,\max_{i,j}|Q_{ij}|\right),
\qquad \delta=\max(10^{-12},10^{-9}/s).
$$

Multiplying the objective by a positive constant multiplies the dual
multipliers by the same constant. Reducing the shift as the objective
scale grows limits the perturbation $\delta\Delta y$ in the equality
equations. Before accepting an optimum, PRIMAL also evaluates the primal
and dual objectives. A small complementarity product alone can miss the
gap when the residual of an equality carries a large multiplier. With
conventional regularization, each standard-form row must also pass its
own feasibility check, scaled by one plus the magnitude of its right-hand
side. On large sparse QPs, the original-coordinate postsolve can zero a
small inactive bound price when doing so restores the requested objective
gap and the change in stationarity stays within the dual tolerance.
The dense engine (`ipm_solve_std`) factors the augmented matrix
$\begin{pmatrix}-(Q+D+\delta I)&A^\top\\A&-\delta I\end{pmatrix}$ with
$\delta=10^{-8}$ (raised by a factor of 100 if the factorization fails). The two
engines solve slightly different regularized systems.

**Three ways to solve the sparse system.**

1. *Schur complement.* Factor $M$ by Cholesky, form $W=M^{-1}A^\top$ and
   $K=AW+\delta I$ ($m\times m$), factor $K$, then
   $\Delta y=K^{-1}(-r_p-AM^{-1}u)$ and $\Delta x=M^{-1}u+W\Delta y$.
   If $Q$ has a dense block of at least 32 columns and at most 512
   (at least 80% of its lower triangle nonzero) `qp_chol_dense_block` factors
   that block densely.
2. *Condensing private slacks*, below, when every row has a private slack column.
3. *Factoring the augmented system directly* when both $Q$ and $A$ are sparse.

## Direct factorization of the sparse KKT system

Multiply the regularized equality equation by $-1$ to obtain a symmetric
system on the primal direction and the equality multipliers.

$$
\begin{pmatrix}
M & -A^\top\\
-A & -\delta I
\end{pmatrix}
\begin{pmatrix}\Delta x\\ \Delta y\end{pmatrix}
=
\begin{pmatrix}u\\r_p\end{pmatrix}.
$$

Here $M=Q+D$ is positive definite and $-\delta I$ is negative definite.
Eliminating $\Delta x$ gives the negative definite Schur complement
$-A M^{-1} A^\top-\delta I$. This block structure permits a
symmetric $LDL^\top$ factorization with scalar pivots. The implementation
uses a fill-reducing permutation and scales the rows and columns together
before numerical factorization.

The nonzero pattern comes from $Q$, $A$ and the diagonals. It stays fixed
as the barrier changes $D$ and $\delta$, so PRIMAL computes the ordering
and symbolic factorization once per solve. The elimination tree tells
which earlier columns contribute to each pivot. PRIMAL records those
columns in update order and reuses the lists at every numerical refactor.
Each iteration factors the updated values once, then uses that factor
for both right-hand sides.
For a sparse $Q$, even a sparse $A$ can give a dense $A M^{-1} A^\top$.
The augmented form saves the work of forming $M^{-1}A^\top$ and lets the
fill in the factor determine the cost of triangular solves.

`qp_direct_init` and `qp_direct_solve` in [`ipm.c`](../ipm.c) use
`spqd_*` for standard forms with $n\ge48$, at most $8n$ stored Hessian
entries and $10m$ entries in $A$, and either $m+n\le1000$ or $m>600$.
The route applies when private-slack condensation is unavailable. For
$m>600$, PRIMAL uses an approximate degree ordering on a quotient graph.
Each eliminated neighbourhood is kept as one shared clique. On graphs
with more than 4,096 vertices an indexed min-heap maintains the estimated
degrees. It breaks ties by vertex index, as the scan does on smaller
graphs. Removing a pivot or updating one heap key takes $O(\log N)$ time
for $N$ live vertices. The work to update the graph depends on the
cliques involved in each elimination. The symbolic
factorization finds contiguous runs at the ends of columns so the numerical
factorization can update these entries with sequential memory access.
In the sparse iteration, separate primal and dual steps can inject an
error into stationarity. If the two step sizes are $\alpha_p$ and
$\alpha_d$, the next residual contains $(\alpha_p-\alpha_d)Q\Delta x$
in addition to the decayed residual. If progress stalls or a Newton solve
fails, PRIMAL can restart from the initial point with one common step
size and the exact complementarity diagonal when the augmented factor
is available. On the retry, moderately sized sparse systems can use the
augmented factor after a first attempt with the Schur complement. Large
augmented systems can keep an equality shift of at least $10^{-8}$ on
the retry. If that trajectory also stalls or its Newton system fails,
the solver can keep the common step and start again at $x=z=\mathbf{1}$,
$y=0$. This point is strictly positive even when the least-squares
start puts some variables close to the boundary of the orthant. Each
restart uses the remaining iteration and time budgets with the same
stopping tolerances. Test T358 constructs a sparse QP with a known
KKT point and checks recovery within 120 iterations.
For an augmented system with at most 3,000 rows, the solver can try
the orthant center once more with an equality shift of at least
$10^{-8}$ if the preceding attempt stalls. The larger shift stabilizes
the direction solve. Acceptance still uses the original model.
When the automatic sparse route stalls with some iteration budget
left, PRIMAL can rebuild the standard form without row and column
equilibration and retry. Above 2,500 total rows and columns, it can
use this alternative before a fourth equilibrated attempt. Each
sparse iteration is charged to the same budget and both forms use
the task deadline and tolerance. This matters because equilibration
changes the KKT conditioning and the starting point even though
both forms represent the same QP.

The sparse IPM also checks primal row feasibility in the units of the
original model. For an inequality it removes the slack contribution
from the standard-form residual and looks only at the excess on the
constrained side. For an equality it checks the absolute residual.
The stopping threshold in scaled row units is the requested primal
tolerance times the original row scale and $1+|b_i|$, where $b_i$ is
the original bound. This check accounts for both equilibration and
the changes to the right-hand side from variable shifts. Test T360
checks a scaled equality whose original residual exceeded the tolerance
at the earlier stopping point.

Once a sparse candidate passes the standard-form stopping test, PRIMAL
recovers its primal point and prices in the original coordinates.
If bound tightening introduced a stronger bound, the postsolve can
transfer its price to the row that implied it. Evaluation uses that
same transfer and the same recovered prices as the result published by
the API. It visits implied bounds in [reverse row order](presolve.md#redundant-rows-and-bound-tightening)
so a later row can pass its price contribution to an earlier implication.
For the minimization form with signed prices $y$ and $z$,
negative prices act on lower sides and positive prices act on upper
sides. For each finite side associated with a price, let $b_i$ and
$\ell_j$ denote the corresponding row and variable bound. With the
common objective constant omitted, the dual objective is

$$
d=-\frac12 x^TQx-\sum_i y_i b_i-\sum_j z_j\ell_j .
$$

The original check measures the gap against $1+\max(|p|,|d|)$,
where $p=\frac12x^TQx+c^Tx$. It also checks bound feasibility,
prices on absent sides and the products of prices with their slacks.
If any check exceeds the requested tolerance, the IPM continues
within its remaining budget. Test T364 checks that a rejected
candidate triggers another iteration and a fresh check.

### Unrestricted variables in sparse QPs

For a diagonal convex QP whose original variables are all free,
the sparse IPM can keep a single column per unrestricted variable.
Only nonnegative columns, such as inequality slacks, contribute to
the barrier and the fraction-to-boundary step. An unrestricted column
instead satisfies its stationarity equation with zero bound price.
Its entry of the complementarity diagonal is zero, with a small
factorization shift for zero curvature. The original KKT check
uses the task Hessian. Keeping one column avoids the redundant pair
of opposite columns from the substitution $x_j=x_j^+-x_j^-$.
Test T366 checks negative unrestricted values and their prices.

### Feasibility projection and conic recovery

When a nearly stationary candidate mainly misses the original
equalities, PRIMAL can correct the primal point. Let $B$ be the
row-scaled matrix of original equalities and $d$ their scaled
right-hand side. One correction solves

$$
(BB^T+\delta I)w=d-Bx,\qquad x\gets x+B^Tw .
$$

The positive shift keeps the solve defined for dependent rows.
PRIMAL recomputes the residual between corrections. It reconstructs
the variable prices and accepts the projected point only when the
original bounds, stationarity, complementarity and gap meet the task
tolerances. A small correction to $Bx$ can still affect the objective
gap when equality prices have large magnitudes.

If a small sparse QP stalls and its Hessian is dense on a limited
support, PRIMAL can use the [rotated-cone encoding](qcqp_encoding.md)
of its quadratic objective.
The SOCP consumes the remaining Newton iterations and uses the same
deadline. Its solution is mapped back and checked against the original
QP before publication. Test T367 checks the shared iteration budget
and deadline.

The solver checks each direction in the regularized equations. It reuses the
factor for one refinement with conventional regularization and up to five
with exact complementarity. If a pivot fails with exact complementarity,
it tries signed diagonal shifts of $10^{-12}$, $10^{-10}$ and $10^{-8}$ in
the equilibrated coordinates. The direction check still uses the matrix
before these extra shifts. If the
factor or direction checks fail, PRIMAL recomputes both directions with
the Schur complement when its dense workspaces fit the 1 GiB limit for
large sparse QPs. Test `T342` checks
the primal solution, equality and bound multipliers, and objective
on coupled quadratic pairs. Test `T353` extends the check to standard
forms with 960 and 2,400 rows, covering both pivot selectors. It also
multiplies the 960-row objective by $10^5$ and checks the same
primal optimum and the rescaled multipliers.

### Compacting bounds and reusing the pattern at startup

The QP standard form assigns slack columns to inequalities and upper
variable bounds. An equality needs only its row. For the direct factor,
PRIMAL additionally looks for rows with exactly two coefficients. One
column must appear only in that row and have no off-diagonal Hessian
entries. When at least 16 rows qualify, the factor drops their private
slacks and multipliers. The solver reconstructs those pairs for the
direction and checks the full original Newton equations.

For a qualifying row, let $a$ be the slack coefficient, $\beta$ the
coefficient of the remaining variable, and $m_s$ the slack diagonal
in $M$. Eliminating this pair uses the same two-by-two solve as
below, with $B_i p=\beta\Delta x_j$. It contributes just
$\beta^2 m_s/(a^2+\delta m_s)$ to the $j$-th diagonal of $M$.
The other equality rows remain in the sparse factor. On `CVXQP1_S`,
50 empty equality slots disappear from the standard form, and
condensation reduces the factor from 350 to 150 rows and columns.

For the initial least-squares point, the same sparsity pattern can
be factored with $M=I$ and $\delta=10^{-9}$. With zero first right-hand
side and second right-hand side $r$, eliminating the direction gives
$(AA^\top+\delta I)\Delta y=-r$. PRIMAL uses this for the starting
primal fit and the initial equality multipliers. If either start solve
fails its residual check, startup uses the existing normal equations.
[Measured result](../BENCHMARKS.md#verifica-cvxqp1_s-del-2026-11-29)

## Condensing one private slack per row

After standard-form conversion an inequality row contains a **private slack**:
a column with one entry in $A$ and a diagonal entry in $Q$ (zero in the
objective, so $M$ carries only $D$ there). Order the variables so that the
structural ones come first and let $B$ be the structural part of $A$, so that
$A=[B\;\mathrm{diag}(a)]$ with the private slacks aligned to the rows.
Let $p$ be the structural step, $s$ the private steps, and $m_i$ the diagonal of
$M$ at private slack $i$. The equations for slack $i$ are

$$
m_is_i-a_i\Delta y_i=u_i,\qquad
a_is_i+\delta\Delta y_i=-r_{p,i}-B_ip .
$$

Solving this $2\times2$ system for $(s_i,\Delta y_i)$ with
$q_i=a_i^2+\delta m_i$:

$$
s_i=\frac{a_i(-r_{p,i}-B_ip)+\delta u_i}{q_i},\qquad
\Delta y_i=\frac{m_i(-r_{p,i}-B_ip)-a_iu_i}{q_i}.
$$

Substituting $\Delta y$ into the structural equation $M_{\rm struct}p-B^\top\Delta y=u_{\rm struct}$
leaves a system in $p$ alone,

$$
(M_{\rm struct}+B^\top\mathrm{diag}(w)B)p
=u_{\rm struct}+B^\top\!\left(-w\odot r_p-(a/q)\odot u_{\rm private}\right),
\qquad w_i=\frac{m_i}{q_i},
$$

whose matrix is positive definite when $M_{\rm struct}\succ0$ and every $w_i>0$.
`qp_factor_condensed` forms it densely (adding $w_i\,B_i^\top B_i$ row by row,
$O(\sum_ik_i^2)$ work) and factors it by dense Cholesky, $O(d^3)$ for $d$
structural variables; `qp_solve_condensed` solves and reconstructs $s$ and $\Delta y$.

**The residual check.** The reduced step is used only after the *original*
regularized equations, $M\Delta x-A^\top\Delta y=u$ and $A\Delta x+\delta\Delta y=-r_p$,
hold for the reconstructed vector: row residuals at most $10^{-9}(1+|r_{p,i}|)$ and
the stationarity residual at most $10^{-9}\max(1,\|u\|_\infty)$. If either fails, or a weight
$w_i$ is not positive and finite, that iteration uses the Schur complement route above.

**Eligibility** (in `ipm_solve_qp_csc`): the Hessian block test above (extent between 32
and 512, at least 80% of its lower triangle nonzero), with extent e d=n-m \le512
and for each row the *last* nonzero in its CSR row is a column of index $\ge d$, with a
single nonzero in $A$ and a single (diagonal) nonzero in $Q$, while the entry
before it is structural.

## Worked example 1: a condensed direction

Take $M_{\rm struct}=2$, one row with $m_1=3$, $B_1=1$, $a_1=1$, $r_p=1$,
$u=(u_{\rm struct},u_{\rm private})=(4,2)$ and, for hand calculation, $\delta=0$.
Then $q_1=a_1^2=1$ and $w_1=m_1/q_1=3$, and the reduced equation is

$$
(2+3\cdot1)\,p=4+1\cdot(-3\cdot1-\tfrac11\cdot2)=-1\ \Rightarrow\ p=-\tfrac15 .
$$

Then $s=1\cdot(-1+\tfrac15)=-\tfrac45$ and $\Delta y=3(-1+\tfrac15)-1\cdot2=-\tfrac{22}{5}$.
**Check in the original equations.** Structural:
$2p-B\Delta y=-\tfrac25+\tfrac{22}{5}=4=u_{\rm struct}$. Private:
$m_1s-a_1\Delta y=-\tfrac{12}{5}+\tfrac{22}{5}=2=u_{\rm private}$. Row:
$Bp+a_1s=-\tfrac15-\tfrac45=-1=-r_p$. All three hold.

## Worked example 2: a QP with an active constraint

$$
\min\ \tfrac12(x_1^2+x_2^2)\quad\text{s.t.}\quad x_1+x_2\ge2,\ x_1\le3 .
$$

Here $Q=I$, $c=0$. The unconstrained minimizer $(0,0)$ violates the row, so the
row is active at the optimum. Stationarity of the Lagrangian with multiplier
$\lambda\ge0$ for the row gives $(x_1,x_2)=\lambda(1,1)$, and $x_1+x_2=2$ gives
$\lambda=1$ and $x=(1,1)$ with objective 1. **KKT by substitution:** the
gradient $(1,1)$ equals $\lambda\cdot(1,1)$ with $\lambda=1\ge0$, the row holds with
equality, $x_1=1<3$ so the bound is inactive (multiplier 0), and the objective is
convex because $Q=I\succeq0$. `PRIMAL_optimize` returns exactly this: $x=(1,1)$,
objective 1, and the reported multiplier of the row has magnitude 1 (it prints
$y=-1$ for a row active at its lower bound; sign conventions are in the
[API guide](../docs/api.md)). Its route is the dense interior point,
$n=2\le150$.

![Contours of a convex QP and its active constraint](figures/qp_contours.svg)

*Figure: circular level sets of $f=\tfrac12(x_1^2+x_2^2)$ (dashed; the solid one
is $f=1$), the feasible region (shaded: above the line $x_1+x_2=2$ and left of
$x_1=3$), and the optimum $(1,1)$. The level set $f=1$ touches the line there,
the first contact between the contours and the feasible region. At the optimum
the negative gradient $(-1,-1)$ points out of the feasible region and is
parallel to the row normal $(1,1)$ with multiplier 1. The constraint $x_1=3$
is inactive. Analytic figure produced by
[`figures/make_figures.c`](figures/make_figures.c) at `1f2ddee`, which checks the
optimum, the objective and the multiplier against PRIMAL.*

## Diagonal QPs with few active constraints

For positive diagonal $Q$ with entries $q_j$, a nonnegative variable
with no linear cost can be eliminated from the equality-constrained
Lagrangian coordinate by coordinate. If $a_j$ is column $j$ of $A$
and the Lagrangian includes $-y^T(Ax-b)$, then

$$
x_j(y)=\frac{\max(0,a_j^T y)}{q_j},
\qquad
\phi(y)=\frac12\sum_j\frac{\max(0,a_j^T y)^2}{q_j}-b^Ty .
$$

Minimizing the convex function $\phi$ solves the dual. Its gradient
is $Ax(y)-b$. A Newton system uses the matrix
$\sum_{j:\,a_j^T y\ge0} a_j a_j^T/q_j$. At a switching point where
$a_j^Ty=0$, the implementation takes the curvature from the positive
side. A backtracking step controls the objective decrease when a
coordinate switches on or off. PRIMAL computes the change from the
directional derivative and the curvature term, which avoids cancellation
when the objective is large and successive values round to the same number.
For $m$ equalities, building the Newton matrix costs $O(nm^2)$ and
factoring it costs $O(m^3)$.

For example, with $Q=I$ and rows $x_1-x_3=2$ and $x_2-x_3=3$, the
dual solution is $y=(2,3)$. Its three column products are $2$, $3$
and $-5$. They give $x=(2,3,0)$ and a lower-bound multiplier of $5$
on the third coordinate. The primal and dual objectives agree at $6.5$.

For free variables and a pool of one-sided rows, orient all rows as
$Gx\ge h$. With the unconstrained minimizer $x_0=-Q^{-1}c$, a vector
of nonnegative row prices $u$ gives $x=x_0+Q^{-1}G^Tu$. Restrict the
dual quadratic to a working set $W$ and solve

$$
(G_WQ^{-1}G_W^T)u_W=h_W-G_Wx_0 .
$$

If a price would become negative, move toward the trial prices only
as far as the first zero and remove that row. Otherwise form $x$ and
scan all original rows for the greatest violation. Add that row to
the working set and repeat. With $k$ retained rows and $m$ total
rows the main costs are $O(nk^2+k^3)$ for the solve and $O(mn)$ for
the row scan. A singular active system or an exhausted iteration
budget returns control to the general QP solver.

`qp_min_norm_equalities` and `qp_free_diagonal_rows` in
[`primal_quad.c`](../primal_quad.c) implement these two paths.
They certify their candidates against the original task before
publishing. Tests T362 and T363 check primal points, prices and
objective agreement on both paths.

## Convex regression with second-difference constraints

Let $t_j$ be observations and $w_j>0$ their weights. The fitted values
$x$ at consecutive, equally spaced coordinates must have nondecreasing
slopes. This leads to a diagonal QP with second-difference constraints.

$$
\min_x\ \frac12\sum_j w_j(x_j-t_j)^2,\qquad
(Bx)_i=x_i-2x_{i+1}+x_{i+2}\ge 0.
$$

PRIMAL recognizes this shape from a positive diagonal Hessian, one
scaled second-difference inequality at each position, and free
coordinates or two fixed final coordinates.
Its implementation in `qp_convex_fit` lets the original rows have either
bound convention and any order. If $W$ denotes the diagonal matrix of
weights, the dual Hessian $BW^{-1}B^	op$ has bandwidth two. A short
predictor-corrector solve on the nonnegative dual variables estimates
which inequalities will bind.

On the estimated face, each inactive row identifies a knot. Between
knots, zero second differences make $x$ linear, so its values are
interpolated from the two adjacent knots. The weighted least-squares
matrix for the knot values is tridiagonal because at most two knots
affect any one observation. Once the primal fit is known, the interior
gradient equations on each segment give a tridiagonal Dirichlet problem
for the original row prices. For example, fitting $(0,1,0)$ with unit
weights yields $(1/3,1/3,1/3)$ and a normalized lower-row price of $1/3$.
The active row has zero curvature, and $x-t=B^	op(1/3)$.

Two fixed final values set the slope and intercept of the final active
segment. The previous knots are fitted with that segment's left endpoint
held fixed. Stationarity at the junction gives the first row price of
the fixed segment, and the remaining prices follow by the second-difference
recurrence. The solver checks any initial lower bound against the fitted
point and uses the general QP route if that bound needs to change the
fit. Test T359 checks the final coordinates and their bound prices.

An inactive row with negative curvature enters the working set. If a
price would have the wrong sign, a ratio test removes the first row
whose multiplier reaches zero. Each banded Newton step and each face
solve uses linear storage and work in the number of coordinates.
PRIMAL rechecks the solution in the original task before publication.
Test `T357` verifies the fit, objective, and row prices on a weighted
example. [LISWET results](../BENCHMARKS.md#campagna-mittelmann-sui-138-qp)

## Quadratic objectives with absolute-value penalties

Suppose a model uses an auxiliary variable $t_j$ with positive linear
cost $d_j$ and rows $t_j\ge k_jx_j$ and $t_j\ge-k_jx_j$, with $k_j>0$.
When these are the only constraints on $t_j$ apart from $t_j\ge0$, its
optimal value for any fixed $x_j$ is $k_j|x_j|$. Substituting it gives
the equivalent reduced QP with an absolute-value penalty.

$$
\min_{l\le x\le u}\ \tfrac12x^\top Hx+c^\top x+
\sum_j w_j|x_j|,\qquad a^\top x=b,\qquad w_j=d_jk_j.
$$

In `qp_absolute_epigraph`, PRIMAL detects this structure from coefficients
and bounds. It checks that $H$ is positive definite, then splits the smooth
equality-constrained problem from the box and penalty using the
alternating direction method of multipliers (ADMM). For penalty $\rho>0$, set $B=H+\rho I$ and let $z$ and $d$ denote the current
box iterate and scaled splitting multiplier. The smooth update is

$$
u=B^{-1}(\rho(z-d)-c),\qquad v=B^{-1}a,\qquad
x=u-v\,\frac{a^\top u-b}{a^\top v}.
$$

With relaxation $\theta=1.6$, the second update acts coordinate by
coordinate on $s=\theta x+(1-\theta)z+d$.

$$
z_j^+=\min\{u_j^{\mathrm{box}},\max\{l_j,
\mathrm{sign}(s_j)\max(|s_j|-w_j/\rho,0)\}\},\qquad d^+=s-z^+.
$$

Here $u_j^{\mathrm{box}}$ is the original upper bound. Soft thresholding is
the proximal map of the absolute value. Clipping adds the box constraint
because the one-dimensional objective decreases toward the soft-threshold
minimizer and increases away from it. The dense factor of $B$ costs
$O(n^3)$ to build and $O(n^2)$ memory. It is reused for the $O(n^2)$
triangular solves in each iteration.

Periodically, PRIMAL fixes the zero and bound coordinates identified by
the box iterate, then solves an equality-constrained QP on the remaining
coordinates with each sign fixed. It reconstructs the original auxiliary
variables and their row prices. For example, when $x_j>0$ the row
$t_j\ge k_jx_j$ carries all the auxiliary cost and the row
$t_j\ge-k_jx_j$ carries zero. At $x_j=0$, the cost can be split between
the two rows to match the required subgradient. The route publishes an
optimum only when the original task passes its checks and falls back
to the general QP solver when the structure or certificate fails.

For a two-variable example, take $H=I$, $c=(-4,3)$, unit penalty
weights, bounds $[-3,3]$ and $x_1+x_2=0$. Substituting $x=(s,-s)$ gives
$s^2-7s+2|s|$. On the positive branch the derivative $2s-5$ vanishes at
$s=2.5$, within the box. The solution uses $t=(2.5,2.5)$ and both
epigraphs carry unit prices on their active sides.

Test `T356` checks both signs, a zero coordinate, an active upper bound,
and the recovered prices. [EXDATA measurements](../BENCHMARKS.md#qp-di-grandi-dimensioni)

## Working sets for QPs on a simplex

Suppose the only constrained row is $a^\top x=r$, with $a_j>0$,
$r>0$ and $x\ge0$. The change of variables $u_j=a_j x_j$ puts $u$
on a simplex with sum $r$. Any upper bound $x_j\le U_j$ is implied
by that simplex when $a_j U_j\ge r$. The objective in $u$ has
Hessian $H_{ij}=Q_{ij}/(a_i a_j)$ and linear coefficients $g_j=c_j/a_j$.

The working set $F$ holds the coordinates that may be positive. On
this face, solve $H_{FF}v=-g_F$ and $H_{FF}w=\mathbf 1$. The row
multiplier determines the restricted minimizer:

$$
u_F=v+\lambda w,
\qquad \lambda=\frac{r-\mathbf 1^\top v}{\mathbf 1^\top w}.
$$

If a coordinate would become negative, move only as far as the first
zero and remove that coordinate. Otherwise check the gradient
$Hu+g$ outside $F$. An inactive coordinate whose gradient is below
$\lambda$ can reduce the objective, so it enters the working set.
If all inactive gradients are at least $\lambda$, the simplex KKT
conditions hold. PRIMAL extends the Cholesky factor by one row at
an insertion. A removal preserves the factor rows before the removed
coordinate and recomputes the tail. The direct route checks positive
definiteness before starting the working set.

### Dualizing a diagonal QP with a flat variable

The same simplex method can solve a larger QP when free variables $x$
have positive diagonal curvature $D$, one variable $z\ge0$ has cost
$-\eta z$ with $\eta>0$, and the rows have the form
$a_i z+G_i x\le b_i$ with $a_i>0$. With nonnegative row multipliers
$y$, minimizing the Lagrangian over $x$ gives
$x=-D^{-1}(c+G^\top y)$. Minimizing it over $z\ge0$ requires
$a^\top y\ge\eta$. On the face where $a^\top y=\eta$, set
$u_i=a_i y_i$, $\bar G_i=G_i/a_i$ and $\bar b_i=b_i/a_i$.
The dual on that face is the simplex minimization

$$
\min_{u\ge0,\,\mathbf 1^\top u=\eta}
\quad
\tfrac12 u^\top(\bar G D^{-1}\bar G^\top)u
+(\bar b+\bar G D^{-1}c)^\top u .
$$

The gradient on the positive support has the common value
$\lambda=\bar b_i-\bar G_i x$. This recovers $z=\lambda$. For
example, with free $x_1,x_2$, rows $z+x_i\le1$, $D=I$ and $\eta=1$,
the simplex solution is $u=(1/2,1/2)$. Thus $x_i=-1/2$, $z=3/2$,
and the original objective is $-5/4$. If the recovered $z$ is
negative, the face cannot supply this primal solution.

`qp_working_set` in [`primal_quad.c`](../primal_quad.c) tries these
routes in automatic mode with presolve. It limits the simplex to
128 coordinates, and tries the dual reduction when the original QP
has at least twice as many variables as constrained rows. The solver
checks the reconstructed primal and dual residuals and relative gap
in the original units. The ordinary QP route handles a rejected
candidate or iteration limit. Test `T344` checks both routes, both
objective senses for the weighted simplex, and a dual face that
must fall back.
[Maros–Mészáros measurements](../BENCHMARKS.md#verifica-primal1-e-dual1-del-2026-11-29)

### Diagonal QPs with inequalities and bounds

For a small QP with positive diagonal $D$ and inequality rows, write
each finite constraint side or variable bound as a row $G_i x\le b_i$.
The lower side uses the negative row. Eliminating $x$ now gives
$x=-D^{-1}(c+G^\top y)$ and the dual minimization

$$
\min_{y\ge0}\quad \tfrac12 y^\top H y+g^\top y,
\qquad H=G D^{-1}G^\top,\quad g=b+G D^{-1}c .
$$

The working set can start at $y=0$. There is no sum constraint, so
the restricted solve is $H_{FF}y_F=-g_F$ and an entry can join
when its gradient is negative. $H$ is a Gram matrix and can be
singular. If an entering row $G_i$ is a combination
$\alpha^\top G_F$, the vector with $d_i=1$ and $d_F=-\alpha$ has
$H d=0$. PRIMAL verifies the dependence and $g^\top d<0$,
then moves along $d$ until the first old multiplier reaches zero.
This exchanges two rows while keeping $y\ge0$.

Test `T345` uses lower bounds $x_1,x_2\ge1$ and the tighter row
$0.4(x_1+x_2)\ge0.9$. The two lower bounds enter first, and the
tighter row is dependent on them. The optimum is
$x_1=x_2=1.125$. The route supports at most 32 primal variables
and 128 inequality sides. It verifies the recovered point in the
original model and falls back to the regular QP solver if the
working set cannot supply a verified point.
[HS118 measurement](../BENCHMARKS.md#verifica-hs118-del-2026-11-29)

## PRIMAL implementation

### Routing

`std_route_method` (`primal_std.c`) sends a model with a quadratic objective to

- the **sparse QP engine** `ipm_solve_qp_csc` if $n>150$ and the caller
  did not select a simplex optimizer. For $m>600$, the route requires default
  correctors and at most $8n$ stored Hessian entries and $10m$ entries in $A$.
  If the Hessian fills more than 30% of its lower triangle, method 3 hands
  the model to the dense engine (`solve_std_routed_impl`);
- the **dense engine** `ipm_solve_std` otherwise (method 1).

Inside the dense route, the solver can try the sparse engine first when the
corrector count has its default value and the caller selected no simplex
optimizer. `small_qp_sparse_kkt` admits standard forms with 48 to 150 columns and
at most 150 rows when $A$ has at most $10m$ entries and $Q$ has at most $8n$
entries and at most 30% density in its stored triangle. A small Hessian block
can leave enough sparsity in the augmented system for this to pay off, as on
`QAFIRO`. `small_qp_condensable` handles the private-slack pattern described above
for $n\le150$ and $d=n-m\ge32$, with a Hessian block of extent at least 32 and at
least 80% density in its lower triangle. If neither test applies or the sparse
attempt stalls, the dense engine solves the QP.

Other details: the dense engine can eliminate zero-Hessian columns with at most
one equality entry before factoring (`qp_kkt_reduce`, for $n\ge16$ and a quadratic
objective), checks the reconstructed solution with the same $10^{-9}$ test, and falls
back to the full factorization. The default tolerances for a QP are the QO set
(`PRIMAL_DPAR_INTPNT_QO_TOL_*`), distinct from the LP set. `T304` checks an
analytic bounded QP at two sizes and compares routes; `T273` a separable QP on
the sparse engine; `T9`, `T13`, `T29` and `T71` small cases and cross-validation.

### Convex QCQP: rewriting into rotated cones

A convex quadratic *row* is not solved by these engines. `quad_encode_task`
(`primal_quad.c`) rewrites each quadratic entity exactly. For a symmetric $Q$
with eigendecomposition $Q=V\Lambda V^\top$ (dense Jacobi,
`dmat_eig_jacobi`) and eigenvalues $\lambda_r>10^{-10}$,

$$
\tfrac12x^\top Qx=\tfrac12\sum_r(\sqrt{\lambda_r}\,v_r^\top x)^2=\tfrac12\sum_rz_r^2 ,
\qquad z_r=\sqrt{\lambda_r}\,v_r^\top x .
$$

PRIMAL adds a variable $z_r$ and an equality $z_r-\sqrt{\lambda_r}v_r^\top x=0$ for each
retained eigenvalue, an auxiliary $u\ge0$ with the row's linear part extended by $u$,
and the rotated cone $2u\cdot1\ge\sum_rz_r^2$ over $(u,\,1,\,z_1,\dots,z_R)$, where the
$1$ is one shared variable fixed at 1. The rotated cone is exactly
$u\ge\tfrac12\sum z_r^2$. An objective $\min\tfrac12x^\top Qx$ becomes $\min u$; a
row $\tfrac12x^\top Qx+\dots\le b$ becomes $u+\dots\le b$. The sign needed is: positive
semidefinite for a minimized objective and for a $\le$ row, negative semidefinite for a
maximized objective and for a $\ge$ row. A violation larger than
$\varepsilon_{\mathrm{psd}}\max(1,\max_r|\lambda_r|)$ causes the encoder to
return an argument error without a solution. The parameter
`PRIMAL_DPAR_SEMIDEFINITE_TOL_APPROX` sets $\varepsilon_{\mathrm{psd}}$ with default $10^{-10}$.
The rank cutoff drops eigenvalues with magnitude below $10^{-10}$. Test `T87`
checks rejection and near-flat cases. The encoded task is solved by the conic route
([SOCP](socp.md)). Cost: one dense $n\times n$ eigendecomposition per
quadratic entity, $O(n^3)$ per Jacobi sweep.

A pure QP is *not* sent through this encoder by default: a comment in `primal_optimize.c` records the dense route as 40 to 180 times
faster on the `qp_*` benchmark (n = 50: 0.0016 s dense against 0.061 s conic), and
`GMB_QP_CONIC` makes the encoder opt-in for $n\le400$. A QP with cones, or any
quadratic row, always uses it ([problem formulations](problem_formulations.md)).
`T48` and `T49` check quadratic rows of both signs.

## Costs and failure modes

- **Dense factor** on $d$ structural variables: $O(d^3)$ work and $O(d^2)$ storage.
  Forming the update costs about $\sum_iO(k_i^2)$ for $k_i$ nonzeros in structural row
  $i$. The saving depends on how many slacks disappear and on the cost of the Schur
  matrix it replaces.
- **Small denominators.** A very small $q_i$ or a cancellation during the
  reconstruction can make the reduced direction unusable; that is why the residual
  check exists and why the fallback is automatic.
- **Not convex.** The interior-point QP routes do not test $Q\succeq0$. Measured at
  `1f2ddee`: minimizing $-\tfrac12x^2+x$ on $[0,2]$ (a concave function, minimum
  value 0 at $x=0$ and $x=2$) returns `OPTIMAL` at $x=1$ with objective $0.5$, the
  *maximum*, because $x=1$ satisfies the KKT conditions. For $-\tfrac12x^2+cx$ with
  $c=0.2$ and $0.6$ the answer is the global minimizer $x=2$, and for $c=1.4$ it is
  $x\approx0$ (the global minimizer); the outcome is a property of the
  stationary point reached, not a verified global optimum. Model convexity is the
  caller's responsibility on this route; the QCQP encoder is the only place PRIMAL
  checks it.
- **Iteration cap and stalls** are reported as for the LP
  ([interior point](interior_point.md)).

## Exercise

Replace the objective of example 2 by $\tfrac12(x_1^2+4x_2^2)$, keeping the
constraints. Find the optimum and the multiplier from the KKT conditions.

*Answer.* The row is active: $(x_1,4x_2)=\lambda(1,1)$ gives $x_1=\lambda$,
$x_2=\lambda/4$, and $x_1+x_2=2$ gives $\lambda=1.6$, $x=(1.6,0.4)$,
objective $\tfrac12(2.56+0.64)=1.6$; $x_1=1.6<3$ so the bound is inactive.
`PRIMAL_optimize` returns $x=(1.6,0.4)$, objective 1.6 and $|y|=1.6$.

## References

- J. Nocedal and S. J. Wright, [*Numerical Optimization*](https://doi.org/10.1007/978-0-387-40065-5), 2nd ed., Springer, 2006, chapter 16 (quadratic programming; section 16.6 for the interior-point method).
- S. Boyd and L. Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/), Cambridge University Press, 2004, chapters 4 and 10.
- S. J. Wright, [*Primal–Dual Interior-Point Methods*](https://doi.org/10.1137/1.9781611971453), SIAM, 1997.
- R. J. Vanderbei, [Symmetric quasidefinite matrices](https://doi.org/10.1137/0805005), *SIAM Journal on Optimization* 5(1):100–113, 1995.
