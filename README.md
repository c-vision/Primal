# PrimalSolver

PrimalSolver aims to be an open-source alternative to MOSEK for convex and
mixed-integer optimization. Its portable C99 core uses only `libc` and `libm`
and is available through a C API, Python, Julia, and a command-line interface.
Modeling interfaces include CVXPY, JuMP, YALMIP and AMPL.

One solver covers **LP, convex QP and QCQP, SOCP, SDP, exponential and power
cones, MILP, MIQP, and mixed-integer conic problems**, including models with
both integer variables and positive-semidefinite constraints. It combines
continuous conic optimization with simplex and integer search. Continuous
solutions expose primal and dual quantities for checking accuracy. Integer
solves report feasible incumbents and optimality status.

[![Sponsor](https://img.shields.io/badge/Sponsor-❤-ea4aaa)](https://github.com/sponsors/c-vision)
[![PyPI](https://img.shields.io/pypi/v/primalsolver)](https://pypi.org/project/primalsolver/)
[![build](https://github.com/c-vision/Primal/actions/workflows/ci.yml/badge.svg)](https://github.com/c-vision/Primal/actions/workflows/ci.yml)
[![julia](https://github.com/c-vision/Primal/actions/workflows/julia.yml/badge.svg)](https://github.com/c-vision/Primal/actions/workflows/julia.yml)

## What it solves

- **LP, QP** — presolve, then simplex for LP or a Mehrotra interior
  point for LP and convex QP. Sparse QPs can reuse an augmented KKT
  factorization for the predictor and corrector. A working-set method
  handles QPs on a simplex and small diagonal QPs with bounds and inequalities.
  [Sparse KKT](algorithms/quadratic_programming.md#direct-factorization-of-the-sparse-kkt-system) ·
  [Simplex QPs](algorithms/quadratic_programming.md#working-sets-for-qps-on-a-simplex)
- **MILP, MIQP** — branch & bound with cutting planes, strong branching,
  probing and primal heuristics. For some integer covers with shared
  capacity, Primal can certify the exact optimum using a cost cutoff
  and an aggregate bound on free stock. In binary minimax models with
  paired error slacks, a search over binary assignments supplies an incumbent
  and a dual simplex proof can exclude every smaller radius.
  SOS2 branching preserves adjacent pairs across the weight split.
  [Integer covers](algorithms/mixed_integer_optimization.md#shared-capacity-integer-covers) ·
  [Binary minimax](algorithms/mixed_integer_optimization.md#binary-minimax-search-and-cutoff-proof) ·
  [SOS branching](algorithms/mixed_integer_optimization.md#branching-rule)
- **SOCP** — primal-dual conic interior point with Nesterov–Todd scaling.
  Primal can eliminate rotated epigraphs with one fixed positive member
  per block, including cases with up to four equalities on the tails.
- **SDP** — Nesterov–Todd interior point on PSD blocks. For a single block
  with fixed diagonal and compatible objective signs, Primal constructs
  the primal and dual solution directly. It can also dualize an affine
  matrix inequality to remove entrywise linking rows. For two small,
  imbalanced PSD blocks, it equilibrates the blocks before dualizing.
  Presolve can detect infeasibility from exact zero diagonal constraints.
  Specialized log-det barriers solve free-diagonal and small affine SDPs
  in the original scalar coordinates. For some graph theta problems,
  an independent set and a clique partition certify the optimum directly.
  Some binary moment formulations also admit a rank-one dual certificate.
  Certain 2×2 PSD blocks with shared diagonals reduce to a small LP.
  [Graph theta](algorithms/semidefinite_programming.md#clique-certificates-for-graph-theta-problems) ·
  [Binary moments](algorithms/semidefinite_programming.md#rank-one-certificates-for-binary-moment-sdps)
- **Exponential and power cones** — native interior point with closed-form
  barriers. Mixed SOC and primal exponential models, and larger models with
  only primal exponential cones, can use a higher-order corrector and a
  sparse KKT solve. For exponential epigraphs with fixed positive scales and
  affine arguments in up to 64 free variables, Primal can use Newton's
  method on the reduced problem, including a single rotated quadratic
  penalty. Positive weighted sums of fixed-scale epigraphs can also be
  reduced to log-sum-exp constraints, with affine upper inequalities kept
  in the reduced Newton system. For a weighted
  exponential sum of private hinge losses, Primal eliminates the losses
  from the Newton system and verifies the reconstructed conic solution.
  For certain weighted
  power-cone loss models, a penalty bound permits a reduction to LP.
- **Mixed-integer conic** — branch and bound with conic relaxations.
  For cardinality-constrained portfolios with separate SOC, EXP and PSD
  risk blocks, Primal can certify a global bound from the individual blocks.
  The solver also certifies small binary selection problems with affine
  PSD constraints.
  [Portfolio algorithm](algorithms/mixed_integer_optimization.md#cardinality-constrained-portfolios-with-separate-risk-blocks) ·
  [Binary PSD selection](algorithms/mixed_integer_optimization.md#binary-selection-in-affine-psd-constraints).
- **QCQP** — quadratic constraints encoded exactly as rotated quadratic cones.
- **Modeling** — affine conic constraints (ACC), disjunctive constraints
  (DJC), SOS1/SOS2, semi-continuous and semi-integer variables.

## Certificates

Every answer comes with its evidence: the primal and dual points, so you can
check feasibility, complementarity and the duality gap yourself; a Farkas
vector when the model is infeasible; a recession direction when it is
unbounded. A certificate status is never reported without the vector that
proves it. [Details](algorithms/certificates.md).

## Example

```c
#include <math.h>
#include "primal.h"

int main(void) {
    PRIMALenv_t env;  PRIMALtask_t task;
    PRIMAL_makeenv(&env, NULL);
    PRIMAL_maketask(env, 0, 0, &task);
    PRIMAL_appendvars(task, 2);
    PRIMAL_appendcons(task, 2);

    for (int j = 0; j < 2; j++)                   /* x, y >= 0 */
        PRIMAL_putvarbound(task, j, PRIMAL_BK_LO, 0.0, INFINITY);
    PRIMAL_putcj(task, 0, 2.0);                    /* min 2x + 3y */
    PRIMAL_putcj(task, 1, 3.0);
    PRIMAL_putobjsense(task, PRIMAL_OPTIMIZE_MINIMIZE);

    PRIMAL_putarow(task, 0, 2, (int[]){0,1}, (double[]){1, 1});   /* x + y >= 1 */
    PRIMAL_putconbound(task, 0, PRIMAL_BK_LO, 1.0, INFINITY);
    PRIMAL_putarow(task, 1, 2, (int[]){0,1}, (double[]){1,-1});   /* x - y <= 0 */
    PRIMAL_putconbound(task, 1, PRIMAL_BK_UP, -INFINITY, 0.0);

    if (PRIMAL_optimize(task) != PRIMAL_RES_OK) return 1;

    double x[2], obj;
    PRIMAL_getxx(task, PRIMAL_SOL_BAS, x);
    PRIMAL_getprimalobj(task, PRIMAL_SOL_BAS, &obj);
    printf("x = %.6f, y = %.6f, obj = %.6f\n", x[0], x[1], obj);  /* 0.5 0.5 2.5 */

    PRIMAL_deletetask(&task);
    PRIMAL_deleteenv(&env);
    return 0;
}
```

171 runnable examples live under `examples/c/`, each checking its own result.

## Command line

`make` also builds `out/primal`, a command-line solver that reads a model file,
solves it and prints the solution. The algorithm is chosen from what the model
contains, so the same command solves every problem class.

```
Maximize
 obj: 3 x0 + 2 x1
Subject To
 c0: x0 + x1 <= 4
 c1: x0 + 3 x1 <= 6
Bounds
 x0 <= 3
 x1 <= 3
End
```

```sh
make
./out/primal diet.lp
```

It detects MPS, CPLEX LP, OPF and CBF files automatically. For MPS files
with embedded blanks in names, the reader can retry using fixed columns. Run
`./out/primal --help` for the options. Ready-to-run inputs for every problem
class are in [`examples/lp/`](examples/lp/README.md).

## Python

On PyPI as [**`primalsolver`**](https://pypi.org/project/primalsolver/), no
compiler needed:

```sh
pip install primalsolver
python -c "import primalsolver; print(primalsolver.version())"
```

Wheels for macOS, Linux and Windows are on PyPI. Examples are in
[`examples/python/`](examples/python/README.md).

### CVXPY

The optional adapter is available in `primalsolver` 0.1.11 and supports
CVXPY 1.9 on Python 3.11 or later.

```sh
pip install "primalsolver[cvxpy]>=0.1.11"
```

```python
import cvxpy as cp
from primalsolver.cvxpy import PrimalSolver

x = cp.Variable()
problem = cp.Problem(cp.Minimize(cp.square(x - 4)), [x <= 2])
problem.solve(solver=PrimalSolver(), tol_feas=1e-8, tol_gap=1e-8)
```

The adapter exposes LP, convex QP, SOC, exponential, three-dimensional
power and continuous PSD cones, plus mixed-integer models without PSD
constraints. It restores dual multipliers for continuous optima and
returns a feasible incumbent at a solver limit when one is available.
For sums of unit-scale exponential epigraphs with positive weights and
an isotropic quadratic penalty, the adapter can use the reduced Newton
solver and checks the recovered duals in the original CVXPY model.
[Adapter options](https://github.com/c-vision/primalsolver#use-primal-from-cvxpy) ·
[End-to-end benchmark](BENCHMARKS.md#cvxpy-end-to-end)

## Julia

The package **`PrimalSolver`** lives in [`julia/`](julia/) and is also a
[JuMP](https://jump.dev) solver. Install it next to JuMP with Julia 1.10 or
later — no C compiler and no checkout, the prebuilt library comes from
`PrimalSolver_jll`:

```julia
using Pkg
Pkg.add(["JuMP", "PrimalSolver"])
```

```julia
using JuMP, PrimalSolver

model = Model(PrimalSolver.Optimizer)
@variable(model, 0 <= x <= 3.5)
@variable(model, y >= 0)
@constraint(model, c, x + y <= 4)
@objective(model, Max, 3x + 2y)
optimize!(model)
value(x), value(y), objective_value(model), shadow_price(c)   # (3.5, 0.5, 11.5, 2.0)
```

It accepts linear and convex quadratic objectives, linear constraints, binary
and integer variables, and the second-order, rotated second-order, exponential
and power cones. The 0.1.8 wrapper also accepts real positive semidefinite
constraints on continuous models and returns matrix duals. JuMP's bridges
can reformulate additional model forms. Solver parameters are set
with `set_attribute(model, "PRIMAL_IPAR_INTPNT_MAX_ITERATIONS", 500)` (any
`PRIMAL_IPAR_*` / `PRIMAL_DPAR_*` of `primal.h`). Examples are in
[`examples/julia/`](examples/julia/). To work on the package against a local C
build, see [`julia/README.md`](julia/README.md).

## YALMIP

Use `optimize(F, objective, sdpsettings('solver','primal'))` with the native
MEX gateway. The adapter handles LP, convex QP, MILP, SOCP and real SDP.
[Build and register the YALMIP adapter](integrations/yalmip/README.md).

## AMPL

Use `option solver './out/ampl/primalampl';` to solve with the AMPL MP driver.
It accepts LP, convex QP and QCQP, integer variables, and MP reductions for second-order
and exponential cone models. [Build and use the AMPL driver](integrations/ampl/README.md).

## Build

```sh
make               # library, command line and test suite
make test          # test suite
make run-samples   # run the 171 examples
make clean         # remove out/
```

Everything the build produces goes to `out/`. It builds with `gcc` or `clang` on
Linux, macOS and the BSDs; on Windows use MinGW
([how to build on Windows](docs/windows.md)).

## Solver capabilities

| | PrimalSolver | MOSEK | Gurobi | HiGHS | Clarabel | SCS |
|---|---|---|---|---|---|---|
| LP / QP | yes | yes | yes | yes | yes | yes |
| SOCP | yes | yes | yes | — | yes | yes |
| SDP | yes | yes | — | — | yes | yes, first-order |
| Native exp / power cones | yes | yes | — | — | yes | yes, first-order |
| MILP | yes | yes | yes | yes | — | — |
| Convex MIQP | yes | yes | yes | — | — | — |
| Mixed-integer conic | yes | yes, excluding SDP | quadratic cones via MIQCP | — | — | — |
| Mixed-integer SDP | yes | — | — | — | — | — |
| LP methods | simplex + IPM | simplex + IPM | simplex + IPM | simplex + IPM | interior point | first-order |
| Licence | Apache-2.0 | commercial | commercial | MIT | Apache-2.0 | MIT |

Primal covers Clarabel's main continuous problem classes and also supports
integer decisions, simplex, and discrete modeling constructs. The API uses
the environment and task model familiar to MOSEK users. See the supported
features and numerical methods in the [algorithm guide](algorithms/README.md).
[MOSEK problem classes](https://docs.mosek.com/latest/pythonapi/prob-def.html) ·
[MOSEK LP optimizers](https://docs.mosek.com/latest/pythonapi/solving-linear.html) ·
[Clarabel capabilities](https://clarabel.org/stable/) ·
[HiGHS capabilities](https://highs.dev/)

## Benchmarks

[Large QP benchmarks](#large-qp-benchmarks) · [Mittelmann QP corpus](#mittelmann-qp-corpus) · [Mittelmann Large SOCP](#mittelmann-large-socp)

Measured on Apple Silicon (arm64), macOS 27.2.1, with Apple clang 21.0.0 and
C99 `-O2`, on **2026-11-19**. Times are in seconds. **Bold** marks the lowest
median in each row. Every cell comes from the same session: the median of 15
runs of `bench/bench_all.py` (`tools/bench_repeat.py --runs 15`), and the
aggregator verified that every objective is identical across the 15. Primal
residuals and relative gap were within `1e-8`. The reference columns drift with
the machine by about 10% between sessions — HiGHS and SCIP do not share the
Primal code, so a shift there is the host, not us — and a few rows are won by
less than 10%: read the order within a row, not the absolute value across
tables.

<div>

| instance | class | vars x cons | nnz | Primal (s) | HiGHS (s) | Clarabel (s) | SCS (s) | SCIP (s) | obj |
|---|---|---|---|---|---|---|---|---|---|
| lp_50x25 | lp | 50 x 25 | 171 | **0.000138** | 0.0014452 | 0.0001687 | N/A | N/A | 64.1886 |
| lp_100x50 | lp | 100 x 50 | 576 | **0.000568** | 0.0015196 | 0.0006134 | N/A | N/A | 121.946 |
| lp_200x100 | lp | 200 x 100 | 2120 | **0.001139** | 0.0032946 | 0.0020054 | N/A | N/A | 284.367 |
| lp_400x200 | lp | 400 x 200 | 8026 | **0.005075** | 0.0114544 | 0.0106674 | N/A | N/A | 546.481 |
| qp_50x25 | qp | 50 x 25 | 1445 | **0.00034** | N/A | 0.0003636 | N/A | N/A | 12.8014 |
| qp_100x50 | qp | 100 x 50 | 5631 | **0.001299** | N/A | 0.0020746 | N/A | N/A | 26.4052 |
| qp_200x100 | qp | 200 x 100 | 22212 | **0.005674** | N/A | 0.00668 | N/A | N/A | 55.9929 |
| milp_40x20 | milp | 40 x 20 | 139 | **0.043884** | N/A | N/A | N/A | 0.1355436 | 143.955 |
| milp_60x30 | milp | 60 x 30 | 260 | **0.090254** | N/A | N/A | N/A | 0.2418019 | 200.846 |
| milp_80x40 | milp | 80 x 40 | 460 | **0.196321** | N/A | N/A | N/A | 0.9413622 | 277.019 |
| socp_40 | socp | 60 x 1 | - | **0.000069** | N/A | 0.0000912 | 0.000265 | N/A | 0.707107 |
| socp_120 | socp | 180 x 1 | - | **0.000172** | N/A | 0.000208 | 0.0006825 | N/A | 0.707107 |
| socp_200 | socp | 300 x 1 | - | **0.000266** | N/A | 0.0003956 | 0.0010498 | N/A | 0.707107 |
| sdp_4 | sdp | 4 x 4 | - | **0.000007** | N/A | 0.0001345 | 0.0001691 | N/A | -9.83233 |
| sdp_5 | sdp | 5 x 5 | - | **0.000008** | N/A | 0.0001226 | 0.0001803 | N/A | -4.79948 |
| sdp_6 | sdp | 6 x 6 | - | **0.00001** | N/A | 0.000152 | 0.0002013 | N/A | -10.2438 |
| sdp_7 | sdp | 7 x 7 | - | **0.000013** | N/A | 0.0002342 | 0.0003712 | N/A | -8.18613 |
| sdp_8 | sdp | 8 x 8 | - | **0.000012** | N/A | 0.0004059 | 0.0004301 | N/A | -22.165 |
| sdp_9 | sdp | 9 x 9 | - | **0.000014** | N/A | 0.0005474 | 0.0003368 | N/A | -17.0048 |
| sdp_10 | sdp | 10 x 10 | - | **0.000015** | N/A | 0.0007234 | 0.0006403 | N/A | -31.7195 |
| sdp_11 | sdp | 11 x 11 | - | **0.000019** | N/A | 0.0010424 | 0.0014954 | N/A | -20.5753 |
| sdp_12 | sdp | 12 x 12 | - | **0.000018** | N/A | 0.001674 | 0.0008633 | N/A | -44.5174 |
| sdp_13 | sdp | 13 x 13 | - | **0.000024** | N/A | 0.0018503 | 0.0009397 | N/A | -38.7212 |
| sdp_14 | sdp | 14 x 14 | - | **0.000026** | N/A | 0.0019185 | 0.0009463 | N/A | -74.2121 |
| sdp_15 | sdp | 15 x 15 | - | **0.000028** | N/A | 0.0022253 | 0.0013447 | N/A | -51.0706 |
| sdp_16 | sdp | 16 x 16 | - | **0.000031** | N/A | 0.0030726 | 0.0014801 | N/A | -69.7722 |
| sdp_17 | sdp | 17 x 17 | - | **0.000037** | N/A | 0.0038465 | 0.0018549 | N/A | -38.8839 |
| sdp_18 | sdp | 18 x 18 | - | **0.000043** | N/A | 0.0039952 | 0.0022638 | N/A | -78.2696 |
| sdp_19 | sdp | 19 x 19 | - | **0.000045** | N/A | 0.0039709 | 0.0020052 | N/A | -123.432 |
| sdp_20 | sdp | 20 x 20 | - | **0.000059** | N/A | 0.0057177 | 0.0025415 | N/A | -140.192 |
| sdp_21 | sdp | 21 x 21 | - | **0.000057** | N/A | 0.0080453 | 0.0040277 | N/A | -93.0904 |
| sdp_22 | sdp | 22 x 22 | - | **0.000068** | N/A | 0.0094083 | 0.0087225 | N/A | -149.613 |

</div>

`N/A` means not measured by this harness, not necessarily unsupported. SDP
sizes denote the PSD matrix order. SOCP models have `n+n/2` scalar variables.
For SOCP/SDP, `obj` is the analytic reference value.
Primal timings cover `PRIMAL_optimize`; Clarabel timings exclude solver
construction, while the SCS calls include setup. Default tolerances differ,
and objective agreement alone does not establish equal solution accuracy.

The SDP rows use fixed-diagonal models with compatible objective signs.
See the [benchmark methodology](docs/benchmarks.md) for reference versions,
accuracy checks and reproduction.

### Mixed SOC and exponential cones

Each regression model uses one rotated quadratic cone for the quadratic
penalty and one primal exponential cone per observation. Sizes give
observations × features.

| Instance | Primal (ms) | Clarabel (ms) | ratio |
|---|---:|---:|---:|
| 20×4 | **0.017** | 0.188 | 0.09× |
| 40×8 | **0.025** | 0.457 | 0.05× |
| 80×12 | **0.042** | 2.195 | 0.02× |

Measured on 2026-11-19 with `bench/pexp_bench.py --runs 21` (one interleaved
series; each cell is the median of 21 solves).
`bench/pexp_bench.c` generates the instances from a fixed seed. The runner
checks the known objectives (`18.718151648415301`, `47.09337729630259`,
`81.84315908327622`), the residuals and the relative gap at `1e-8`.
Primal timings cover `PRIMAL_optimize`. Clarabel 0.11.1 runs at one thread
and includes solver construction. See the
[reduced Newton derivation](algorithms/exponential_cone.md#adding-a-rotated-quadratic-penalty).

### SOC, exponential, and mixed cone matrix

Measured on **2026-11-19** with the same generated instances in both solvers
(`d=8`, link density `0.50`, one replica). The SOC instances consist of
independent rotated cones with a fixed positive member in each block. EXP
instances have fixed positive scales and affine arguments. Mixed instances
have one rotated SOC in addition to the listed exponential blocks.
Times are the medians of **21 runs with debug tracing disabled** — the trace is
written from inside the solve and inflates the measured milliseconds — while
the route and the iteration count come from one traced run
(`bench/pexp_matrix.py --only family --runs 21`). Primal timings cover
`PRIMAL_optimize`. Clarabel 0.11.1 uses one thread, includes solver
construction and runs with `1e-9` feasibility and gap tolerances. Primal uses
`1e-8` tolerances. The largest public relative gap was `2.5e-10`, and the
runner checks every objective against the Clarabel reference at `1e-6`.

| Family | Blocks | Primal (ms) | Clarabel (ms) | Primal / Clarabel |
|---|---:|---:|---:|---:|
| SOC | 10 | **0.023** | 0.259 | 0.09× |
| SOC | 20 | **0.034** | 0.636 | 0.05× |
| SOC | 40 | **0.051** | 1.096 | 0.05× |
| SOC | 80 | **0.080** | 2.211 | 0.04× |
| EXP | 10 | **0.023** | 0.143 | 0.16× |
| EXP | 20 | **0.026** | 0.207 | 0.13× |
| EXP | 40 | **0.026** | 0.328 | 0.08× |
| EXP | 80 | **0.040** | 0.598 | 0.07× |
| Mixed | 10 | **0.022** | 0.109 | 0.20× |
| Mixed | 20 | **0.026** | 0.170 | 0.15× |
| Mixed | 40 | **0.028** | 0.353 | 0.08× |
| Mixed | 80 | **0.040** | 0.826 | 0.05× |

The [matrix benchmark](bench/pexp_matrix.py) generates the instances and
checks objective agreement. [Detailed measurements](BENCHMARKS.md#matrice-soc-exp)
include solver routes and iteration counts.

With 240 exponential blocks, 48 free coordinates, one rotated SOC and link
density `0.25`, Primal takes **0.241 ms** (median of 21 runs) and Clarabel
**5.186 ms** (median of 5; measured 2026-11-19, same protocol). The
[wider cone benchmark](BENCHMARKS.md#wide-cone-benchmarks)
includes sizes up to 64 free coordinates.

### Mittelmann QP pilot

The [pilot runner](docs/mittelmann.md) uses the archived Maros–Mészáros QPS
files. It cross-checks the parsed models and verifies objectives and KKT
residuals on the original data at `1e-8`. The 12 s pilot verified six
of the seven QPs. Primal now also verifies `CVXQP1_L` in all three
repeats under the 60 s budget.
[Pilot results](BENCHMARKS.md#pilota-qp-mittelmann) ·
[Large QP benchmarks](#large-qp-benchmarks)

### Mittelmann Large SOCP

The **2026-12-16** default-path pilot compares Primal with Clarabel 0.11.1 on the five
instances with the most columns in the Mittelmann Large SOCP table.
Both solvers use one thread and tolerances of `1e-8`. The independent
check measures each result on the original CBF. Clarabel verifies
**2 of 5** optima and Primal verifies **0 of 5** under the pilot limits.

| Instance | CBF variables × rows | Primal status | Clarabel solve (s) | Clarabel status | Max Clarabel KKT error |
|---|---:|---|---:|---|---:|
| db-joint-soerensen | 1,478,669 × 1,978,142 | 90 s deadline | 46.220 | NumericalError | — |
| chainsing-50000-1 | 649,976 × 499,982 | 90 s deadline | 1.605 | verified optimum | `3.85e-09` |
| db-plate-yield-line | 330,508 × 502,278 | 90 s deadline | 7.419 | Solved, KKT outside tolerance | `1.39e-03` |
| chainsing-50000-2 | 499,985 × 399,988 | 8 GiB limit | 4.123 | verified optimum | `8.38e-09` |
| chainsing-50000-3 | 349,991 × 299,992 | 8 GiB limit | 2.698 | AlmostSolved, KKT outside tolerance | `7.21e-08` |

Primal loads all five models in 0.12–1.21 s. The reported limits were
reached during optimization. Profiling `chainsing-50000-3` located the
bottleneck in the sparse LU factorization. Clarabel setup times and peak
memory for both solvers are in the [full results](BENCHMARKS.md#pilota-large-socp-mittelmann).
[Reproduce the pilot](docs/mittelmann.md#large-socp)

On **2026-12-19**, the optional `--wide-kkt` path recognizes the rotated
epigraphs in all three chainsing instances. It solves a reduced convex
problem and reconstructs the primal and dual vectors on the original CBF.
Each solver ran three times in alternating order with one thread.
Times are medians, RSS is the maximum, and verification uses `1e-8`,
a 60 s wall limit and an 8 GiB budget per process.

| Instance | Primal solve (s) | Primal wall (s) | Primal RSS (GiB) | Max Primal verification error | Clarabel solve (s) | Verified runs, Primal / Clarabel |
|---|---:|---:|---:|---:|---:|---:|
| chainsing-50000-1 | **0.088** | 1.632 | 0.50 | `1.17e-12` | 1.642 | 3/3 · 3/3 |
| chainsing-50000-2 | 0.069 | 1.222 | 0.42 | `5.33e-13` | 4.259 | 3/3 · 3/3 |
| chainsing-50000-3 | 0.052 | 0.811 | 0.32 | `2.34e-12` | 2.621 | 3/3 · 0/3 |

[Full results](BENCHMARKS.md#riduzione-degli-epigrafi-ruotati) ·
[Reproduce the comparison](docs/mittelmann.md#wide-cone-augmented-kkt)

### Public instance sets

#### Large SOCP benchmark

Both solvers verified the original CBF at `1e-8` in all three paired
runs. The objectives agree within `5.44e-10` relative error.

| Instance | Primal solve (s) | Clarabel solve (s) | Primal / Clarabel wall (s) |
|---|---:|---:|---:|
| chainsing-50000-1 | **0.088** | 1.642 | **1.632** / 2.649 |

[Large SOCP results](BENCHMARKS.md#riduzione-degli-epigrafi-ruotati)

#### Large QP benchmarks

On the original large QPS instances, both solvers use one thread,
tolerance `1e-8`, a 60 s process deadline, and an 8 GiB RSS budget.
Wall time includes loading and solution verification. BOYD2, CVXQP1_L,
CONT-300 and EXDATA report medians of three verified Primal runs.
[Large QP results](BENCHMARKS.md#qp-di-grandi-dimensioni)

| instance | vars x cons | Primal wall (s) | HiGHS | Largest Primal KKT error | Verified objective |
|---|---:|---:|---|---:|---:|
| CVXQP1_L | 10000 x 5000 | 20.91 | 60 s deadline | 3.54e-10 | 108704799.953147 |
| CONT-201 | 40397 x 40198 | 13.13 | 60 s deadline | 1.68e-9 | 0.1924833710 |
| BOYD2 | 93263 x 186531 | 25.71 | 60 s deadline | 3.26e-11 | 21.2567670039 |
| CONT-300 | 90597 x 90298 | 59.30 | 60 s deadline | 2.33e-9 | 0.1915122927 |
| EXDATA | 3000 x 3001 | 1.80 | KKT outside tolerance | 2.03e-13 | -141.8434321893 |

#### Mittelmann QP corpus

The campaign and follow-ups through 2026-12-15 cover all 138 original
Maros–Mészáros QPS files. Primal verifies **138 of 138** optima with its
default routing and HiGHS verifies **30** at `1e-8`. The final four
instances, QCAPRI, QGFRDXPN, STADAT1 and STADAT3, each passed three
serial runs with a 60 s deadline and an 8 GiB memory limit.
The table lists the **24** cases where both solvers passed the original
KKT checks and Primal was faster in each of three alternating runs.
[All 138 results and protocol](BENCHMARKS.md#campagna-mittelmann-sui-138-qp)

| instance | vars x cons | Primal median solve (ms) | HiGHS median solve (ms) | Largest Primal KKT error |
|---|---:|---:|---:|---:|
| CVXQP1_M | 1000 x 500 | **29.042** | 40.533 | `5.25e-10` |
| CVXQP1_S | 100 x 50 | **0.47325** | 0.93333 | `6.71e-12` |
| CVXQP2_L | 10000 x 2500 | **14375** | 26738 | `1.79e-10` |
| CVXQP2_M | 1000 x 250 | **24.189** | 28.107 | `1.63e-10` |
| CVXQP2_S | 100 x 25 | **0.40942** | 0.75783 | `3.98e-10` |
| CVXQP3_M | 1000 x 750 | **45.286** | 57.457 | `1.53e-10` |
| CVXQP3_S | 100 x 75 | **0.67888** | 1.03579 | `6.65e-13` |
| DUAL1 | 85 x 1 | **0.27204** | 1.1444 | `1.49e-14` |
| DUAL2 | 96 x 1 | **0.61346** | 1.5555 | `1.40e-14` |
| DUAL3 | 111 x 1 | **1.0662** | 1.7742 | `2.44e-14` |
| DUAL4 | 75 x 1 | **0.20867** | 1.13 | `9.40e-15` |
| DUALC1 | 9 x 215 | **0.23487** | 0.66133 | `1.39e-10` |
| DUALC2 | 7 x 229 | **0.15671** | 0.59696 | `1.62e-09` |
| DUALC5 | 8 x 278 | **0.091583** | 0.58775 | `4.07e-09` |
| DUALC8 | 8 x 503 | **0.20471** | 0.96329 | `9.54e-10` |
| PRIMAL1 | 325 x 85 | **0.32746** | 11.724 | `1.21e-14` |
| PRIMAL2 | 649 x 96 | **0.67262** | 27.065 | `1.03e-14` |
| PRIMAL3 | 745 x 111 | **1.2917** | 75.892 | `1.50e-14` |
| QPCBLEND | 83 x 74 | **1.0353** | 1.5437 | `4.34e-09` |
| QSCORPIO | 358 x 388 | **0.86692** | 1.95 | `3.30e-09` |
| QSHIP04L | 2118 x 402 | **27.767** | 35.980 | `1.34e-11` |
| QSHIP08S | 2387 x 778 | **25.375** | 49.065 | `1.31e-10` |
| QSHIP12S | 2763 x 1151 | **25.804** | 62.368 | `3.75e-12` |
| STCQP1 | 4097 x 2052 | **28.977** | 25972 | `3.09e-10` |

#### Other public instances

As of 2026-12-05, the table covers **49 verified wins across 49 public
instances**. The reference column shows the fastest solver in the
repeated comparison that reached the same verified objective or
infeasibility verdict.
The benchmark report identifies comparisons that use equivalent
formulations and includes their conversion time.
Primal 0.1.8 includes the solver used for the last comparison.

| instance | set | class | vars x cons | Primal median (s) | fastest reference median (s) | result |
|---|---|---|---:|---:|---:|---:|
| ex1223a | CBLIB | exp + int | 17 x 60 | **0.0110** | 0.0167 (Pajarito) | 4.57958 |
| batchdes | CBLIB | exp + int | 25 x 73 | **0.000368** | 0.024116 (Pajarito) | 167427.6571147 |
| syn05m | CBLIB | exp + int | 24 x 65 | **0.002208** | 0.059736 (Pajarito) | -837.732400898 |
| syn10m | CBLIB | exp + int | 42 x 120 | **0.023883** | 0.034542 (Pajarito) | -1267.353550002 |
| rsyn0805m | CBLIB | exp + int | 174 x 537 | **0.255289** | 0.648245 (HiGHS + outer approximation) | -1296.12060292 |
| synthes2 | CBLIB | exp + int | 16 x 47 | **0.003786** | 0.045426 (Pajarito) | 73.035312274 |
| beck751 | CBLIB | exp | 80 x 59 | **0.000040** | 0.000347 (Clarabel) | 7.50095 |
| demb761 | CBLIB | exp | 131 x 93 | **0.000076** | 0.000639 (Clarabel) | 22.310862853 |
| rijc781 | CBLIB | exp | 24 x 17 | **0.000027** | 0.000072 (Clarabel) | -4.41429 |
| gp_dave_1 | CBLIB | exp | 705 x 988 | **0.001684** | 0.006903 (Clarabel) | 5.5065265164 |
| mcp100 | SDPLIB | SDP | 100 x 5050 | **0.058056** | 0.16674 (Clarabel) | 226.15735 |
| theta1 | SDPLIB | SDP | 104 x 1275 | **0.001077** | 0.043496 (SCS) | 23 |
| control1 | SDPLIB | SDP | 21 x 70 | **0.003227** | 0.003395 (Clarabel) | 17.7846267648 |
| hinf1 | SDPLIB | SDP | 13 x 41 | **0.002085** | 0.005626 (Clarabel + QR refinement) | 2.0326007779 |
| qap5 | SDPLIB | SDP | 136 x 351 | **0.001577** | 0.012461 (SCS) | -436 |
| truss1 | SDPLIB | SDP | 6 x 19 | **0.000029** | 0.000132 (Clarabel) | -8.9999963153 |
| LogExpCR-n20-m400 | CBLIB | exp | 2022 x 1603 | **0.003069** | 0.020650 (Clarabel) | 0.01648143805 |
| HMCR-n20-m400 | CBLIB | power | 2022 x 1603 | **0.002946** | 0.015535 (Clarabel) | 0.0345743 |
| HMCR-n20-m800 | CBLIB | power | 4022 x 3203 | **0.005792** | 0.104136 (SCS) | 0.0390837 |
| p0201 | MIPLIB | MILP | 201 x 133 | **0.004542** | 0.297278 (SCIP) | 7615 |
| gt2 | MIPLIB | MILP | 188 x 29 | **0.009337** | 0.015613 (SCIP) | 21166 |
| flugpl | MIPLIB | MILP | 18 x 18 | **0.000073** | 0.005898 (SCIP) | 1201500 |
| expdesign_D_8_4 | CBLIB | exp + PSD + int | 61 x 148 | **0.000938** | 0.045817 (Pajarito) | 0.8433069245 |
| expdesign_D_12_6 | CBLIB | exp + PSD + int | 127 x 311 | **0.000454** | 0.009727 (SLSQP + branch and bound) | -0.5202490151 |
| expdesign_D_16_8 | CBLIB | exp + PSD + int | 217 x 534 | **0.002083** | 0.041816 (SLSQP + branch and bound) | 2.9313367330 |
| expdesign_A_8_4 | CBLIB | PSD + int | 29 x 134 | **0.001177** | 0.028824 (Pajarito) | 5.9368222120 |
| expdesign_E_8_4 | CBLIB | PSD + int | 26 x 50 | **0.000685** | 0.016068 (Pajarito) | -0.3440454473 |
| port_12_9_3_a_1 | CBLIB | SOC + EXP + PSD + int | 90 x 169 | **0.004568** | 17.246444 (Pajarito) | -0.0332185523 |
| port_12_9_3_b_1 | CBLIB | SOC + EXP + PSD + int | 91 x 170 | **0.003490** | 6.600786 (Pajarito) | -0.0347049507 |
| port_16_12_4_b_1 | CBLIB | SOC + EXP + PSD + int | 120 x 232 | **0.086281** | 12.288385 (Clarabel and SLSQP on risk blocks) | -0.0440155425 |
| clsq_random_32_2_a | CBLIB | PSD + int | 33 x 979 | **0.002406** | 11.626202 (Pajarito) | 7.1485454105 |
| kpart_diw.15.4.29 | CBLIB | PSD + int | 105 x 255 | **0.002577** | 0.632855 (HiGHS + set partitioning) | -95 |
| rt_2x4_3bars | CBLIB | PSD + int | 64 x 190 | **0.028783** | 12.899421 (HiGHS + PSD cuts) | 3.0811388301 |
| pk1 | MIPLIB | MILP | 86 x 45 | **23.608** | 60.814 (SCIP) | 11 |
| HS21 | Maros-Meszaros | QP | 2 x 1 | **0.0000115** | 0.00002075 (Clarabel) | 0.04 |
| HS118 | Maros-Meszaros | QP | 15 x 17 | **0.000032** | 0.000078 (Clarabel) | 664.82045 |
| QAFIRO | Maros-Meszaros | QP | 32 x 27 | **0.000106** | 0.000135 (Clarabel) | -1.5907817939 |
| CVXQP1_S | Maros-Meszaros | QP | 100 x 50 | **0.000433** | 0.000456 (Clarabel) | 11590.71812305 |
| PRIMAL1 | Maros-Meszaros | QP | 325 x 85 | **0.000311** | 0.001170 (SCS) | -0.0350129657 |
| DUAL1 | Maros-Meszaros | QP | 85 x 1 | **0.000259** | 0.000754 (SCS) | 0.0350129657 |
| afiro | Netlib | LP | 32 x 27 | **0.0000725** | 0.000091 (Clarabel) | -464.75314286 |
| adlittle | Netlib | LP | 97 x 56 | **0.0003695** | 0.000395 (Clarabel) | 225494.96319 |
| blend | Netlib | LP | 83 x 74 | **0.000393** | 0.000405 (Clarabel) | -30.81214985 |
| sc50a | Netlib | LP | 48 x 50 | **0.000131** | 0.000177 (Clarabel) | -64.57507706 |
| share2b | Netlib | LP | 79 x 96 | **0.000508** | 0.000520 (Clarabel) | -415.73224068 |
| stocfor1 | Netlib | LP | 111 x 117 | **0.000352** | 0.000617 (Clarabel) | -41131.97621944 |
| infeas_clean_10_10_1 | CBLIB | SDP | 55 x 10 | **0.000010** | 0.003661 (Clarabel) | Infeasible |
| infeas_clean_10_10_3 | CBLIB | SDP | 55 x 10 | **0.000010** | 0.003182 (Clarabel) | Infeasible |
| weak_clean_10_10_3 | CBLIB | SDP | 55 x 10 | **0.0000085** | 0.000950 (Clarabel + facial reduction) | Infeasible |

Primal timings cover `PRIMAL_optimize` on one thread, excluding file
reading. The benchmark report gives dates, tolerances, protocols and the
complete results for all 49 public instances, including reference solver
statuses.

[Public benchmark report](BENCHMARKS.md#istanze-pubbliche) ·
[CBLIB `rsyn0805m` comparison](BENCHMARKS.md#verifica-cblib-rsyn0805m-del-2026-12-05) ·
[CBLIB comparisons with equivalent formulations](BENCHMARKS.md#verifica-cblib-su-formulazioni-equivalenti-del-2026-12-04) ·
[CBLIB binary EXP comparison](BENCHMARKS.md#verifica-cblib-mip-exp-del-2026-12-03) ·
[CBLIB `batchdes` comparison](BENCHMARKS.md#verifica-cblib-batchdes-del-2026-12-03) ·
[Netlib `share2b` comparison](BENCHMARKS.md#verifica-netlib-share2b-del-2026-12-02) ·
[Netlib LP comparison](BENCHMARKS.md#verifica-netlib-lp-del-2026-12-02) ·
[MIPLIB `flugpl` comparison](BENCHMARKS.md#verifica-miplib-flugpl-del-2026-11-30) ·
[MIPLIB `gt2` comparison](BENCHMARKS.md#verifica-miplib-gt2-del-2026-11-30) ·
[CBLIB A- and E-optimal design comparison](BENCHMARKS.md#verifica-cblib-design-a-ed-e-del-2026-11-29) ·
[CBLIB `demb761` comparison](BENCHMARKS.md#verifica-cblib-demb761-del-2026-11-29) ·
[Maros–Mészáros `QAFIRO` comparison](BENCHMARKS.md#verifica-qafiro-del-2026-11-29) ·
[Maros–Mészáros small diagonal QP comparison](BENCHMARKS.md#verifica-hs118-del-2026-11-29) ·
[Maros–Mészáros `PRIMAL1` and `DUAL1` comparison](BENCHMARKS.md#verifica-primal1-e-dual1-del-2026-11-29) ·
[Maros–Mészáros `CVXQP1_S` comparison](BENCHMARKS.md#verifica-cvxqp1_s-del-2026-11-29) ·
[SDPLIB `control1` comparison](BENCHMARKS.md#verifica-sdplib-control1-del-2026-11-29) ·
[Netlib `afiro` comparison](BENCHMARKS.md#verifica-netlib-afiro-del-2026-11-28) ·
[CBLIB infeasibility certificate](BENCHMARKS.md#verifica-cblib-infeas_clean_10_10_3-del-2026-11-28) ·
[EXP and SDP comparison](BENCHMARKS.md#verifica-exp-e-sdp-del-2026-11-28) ·
[SDPLIB `qap5` comparison](BENCHMARKS.md#verifica-sdplib-qap5-del-2026-11-28) ·
[SDPLIB `truss1` comparison](BENCHMARKS.md#verifica-sdplib-truss1-del-2026-11-28) ·
[Public timeout recheck](BENCHMARKS.md#verifica-dei-timeout-pubblici-del-2026-11-26) ·
[Latest MIPLIB `pk1` result](BENCHMARKS.md#verifica-miplib-pk1-del-2026-12-04) ·
[Repeated comparisons](BENCHMARKS.md#vittorie-confermate-sulle-istanze-pubbliche) ·
[Recent CBLIB results](BENCHMARKS.md#verifica-cblib-selezione-binaria-con-psd-del-2026-11-26)

## Documentation

The [algorithm guide](algorithms/README.md) follows the numerical methods
from model formulation through solution verification. See the
[API guide](docs/api.md) and [I/O formats](docs/io-formats.md) for reference
material.

## License

Apache-2.0. All code is original; see [LICENSE](LICENSE). The examples that port
models from MOSEK's public documentation re-implement them. PrimalSolver is not
affiliated with, or endorsed by, MOSEK.
