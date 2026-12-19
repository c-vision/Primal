# Mittelmann benchmarks

## Large SOCP

The [Large SOCP table](https://plato.asu.edu/ftp/socp.html) lists 18
continuous second-order cone programs. The
[pilot manifest](../tools/mittelmann_socp_manifest.json) pins the original
CBLIB archives for the five cases with the most columns in that table.
The local results use the original CBF dimensions, which can differ from
the table after a solver adds variables to represent affine cone rows.
See the [CBLIB archive](https://cblib.zib.de/download/all/) for the data.

From the repository root, install the benchmark dependencies and build
the shared library. Use `libprimal.so` on Linux.

```sh
python -m pip install numpy scipy highspy 'clarabel==0.11.1'
make OUT=out/mittelmann/socp-build CFLAGS='-std=c99 -O2 -Wall -Wextra -Werror -pedantic' shared
python tools/mittelmann_socp.py --download \
  --library out/mittelmann/socp-build/libprimal.dylib \
  --build 'Apple clang -std=c99 -O2 -Wall -Wextra -Werror -pedantic' \
  --tol 1e-8 --limit 60 --wall-limit 90 --memory-limit-mib 8192 \
  --out out/mittelmann/large-socp/pilot
```

Use `--cases db-joint-soerensen` to reproduce the first case or `--runs 3`
to alternate the solver order across three serial repeats. The solver
limit is 60 s, with an external 90 s limit and an 8 GiB RSS budget per
worker. The logs identify the phase interrupted by a resource limit.
The runner times native CBF reading, model checks and the solve calls
separately. Clarabel setup includes assembling its conic form and
constructing the solver. Primal assembly inside `PRIMAL_optimize` is
included in its solve call. JSON records, logs and available solution
vectors stay under the selected output directory.

The worker independently reads the original CBF model
$x\in K_v,\ Ax+b\in K_c$. It checks Primal's loaded coefficients, bounds,
objective and cone membership lists. For Clarabel it maps a rotated
cone to an ordinary second-order cone with the orthogonal rotation
$(u,v,w)\mapsto((u+v)/\sqrt{2},(u-v)/\sqrt{2},w)$ and applies the
transpose rotation to recover the original dual variables.

For a minimization objective $c^Tx$, the original dual variables are
$y\in K_c^*$ and $z\in K_v^*$. The worker checks stationarity
$A^Ty+z=c$, the primal and dual cone conditions, complementarity and
the objective gap between $c^Tx$ and $-b^Ty$. It handles a maximization
by changing the sign of $c$ for the KKT check and restores the original
sense and offset for the objective reported in the table. Each scaled
error must pass at `1e-8`. A timing win requires verified optima with
matching objectives and the same winner across three alternating runs.
[Large SOCP results](../BENCHMARKS.md#pilota-large-socp-mittelmann)

### Wide-cone augmented KKT

Pass `--wide-kkt` to enable Primal's fixed-axis rotated epigraph reduction
and experimental sparse augmented KKT. The reduction is available for
any cone width. The runner sets `GMB_SOCP_LDL_WIDE=1` for the Primal worker.
The same model validation and independent KKT checks apply.

```sh
python tools/mittelmann_socp.py --download --wide-kkt \
  --cases chainsing-50000-1 chainsing-50000-2 chainsing-50000-3 \
  --solvers primal clarabel --runs 3 \
  --library out/mittelmann/socp-build/libprimal.dylib \
  --build 'Apple clang -std=c99 -O2 -Wall -Wextra -Werror -pedantic' \
  --tol 1e-8 --limit 60 --wall-limit 60 --memory-limit-mib 8192 \
  --out out/mittelmann/large-socp/epigraph
```

If reduction fails, the bordered KKT applies to sparse systems with
at least 100,000 KKT rows, 1,000 equality rows and a Lorentz block wider
than 32 coordinates. Other sparse systems use the existing sparse
interior-point method. The runner checks the primal and dual vectors in
the original CBF coordinates after each solve.
[Wide-cone results](../BENCHMARKS.md#riduzione-degli-epigrafi-ruotati)

## QP pilot

The pilot uses the archived QPS files of the Maros–Mészáros convex QP set.
The [manifest](../tools/mittelmann_qp_manifest.json) records the source URLs,
SHA-256 checksums, published BPMPD objectives and all 138 instance names in
the order of the authors' catalogue. The three archives contain 76 CUTE,
46 Brunel and 16 miscellaneous instances. The original archive member bytes
are copied to a `.mps` path for readers that dispatch on the extension.
The data stay in `out/`. [Authors' data and catalogue](https://www.doc.ic.ac.uk/~im/)

The pinned [Mittelmann table](https://plato.asu.edu/ftp/qpbench.html) is dated
6 October 2026. Its CPU runs use a 4.20 GHz Intel i7-7700K with 32 GB RAM on
64-bit Linux, solver defaults, and a one-hour cutoff. The local pilot uses
one thread, `1e-8` solver tolerances and a shorter process deadline. Use its
measurements to compare the two solvers on the pilot host. The original
archive page makes the files available for download. The repository ships
only the manifest and runner.

## Run the pilot

Use Python 3.11 or later and install NumPy, SciPy and HiGHS 1.15.1 in the
benchmark environment. Use the repository root as the working directory.

```sh
python -m pip install numpy scipy 'highspy==1.15.1'
make OUT=out/mittelmann/build CFLAGS='-std=c99 -O2 -Wall -Wextra -Werror -pedantic' shared

python tools/mittelmann_qp.py --download \
  --library out/mittelmann/build/libprimal.dylib \
  --build 'Apple clang -std=c99 -O2 -Wall -Wextra -Werror -pedantic' \
  --out out/mittelmann/pilot --wall-limit 12 --runs 3
```

On Linux use `libprimal.so` and record the actual compiler in `--build`.
`--assets` selects a directory with the pinned QPS archives for offline use. The
runner rejects files with a different checksum. `--cases PRIMAL1` selects
one instance. `--all` selects the whole collection. Run the same command
again to pick up completed per-instance records and continue with the
missing runs. A new output directory lets you rerun with a different budget
or build. `--limit` optionally sets a solver-internal limit. The pilot uses
the process deadline because a time limit parameter changes PRIMAL's QP
algorithm selection.

The runner launches an isolated process per solve and alternates the order
of the solvers across repeats. `results.csv` and `results.json` record
parsing, setup and solve times, process wall time, verdict and checksums.
`run.json` records the build, machine, versions and settings. The runner
captures per-process peak resident memory, including timed-out processes.
Use `--memory-limit-mib 8192` to stop a worker whose resident memory
exceeds 8 GiB. The runner samples RSS up to every 10 ms on macOS and Linux,
so a fast allocation can overshoot before termination. The final peak
also invalidates any completed run above budget. A stopped process reports
`memory_limit` or `wall_timeout` and the last phase it entered, when available.
Each solve saves its logs and available primal and dual vectors. Native solve
time covers `PRIMAL_optimize`. HiGHS solve time covers `Highs.run`. The PRIMAL
model cross-check is timed separately. RSS includes the Python worker and
its sparse verification data.

## Large QP pilot

Use the same library, compiler flags and pinned archives as above.
The runner records which phase was interrupted if a worker runs out of
time or memory.

```sh
python tools/mittelmann_qp.py --cases CONT-201 BOYD2 \
  --library out/mittelmann/build/libprimal.dylib \
  --build 'Apple clang -std=c99 -O2 -Wall -Wextra -Werror -pedantic' \
  --out out/mittelmann/large-qp --wall-limit 60 --memory-limit-mib 8192
```

For the repeated `CVXQP1_L` measurement, use `--cases CVXQP1_L` and
`--solvers primal --runs 3` with the same budgets. Run the HiGHS check
once with `--solvers highs --runs 1` in a separate output directory.

## Full QP corpus

Use the pinned archives and build described above. Run `--all` with
`--wall-limit 5 --memory-limit-mib 8192 --tol 1e-8` to identify cases
that need more time. Keep the two solvers in separate output directories
with `--solvers primal` and `--solvers highs`. For each solver, rerun
every `wall_timeout` case in a new directory with `--cases` and
`--wall-limit 60`. Use the 60 s result for each of those cases.

For `DPKLO1`, use `--cases DPKLO1 --fixed-mps` with the PRIMAL library
and the same limits. The fixed-format reader preserves the numeric RHS
names. Both workers check exact agreement between the loaded models
before solving, including when HiGHS returns a parser warning.

Select cases where both solvers return a verified optimum and their
objectives agree to `1e-8` relative to the larger magnitude plus one.
Run those cases with both solvers in the same process supervisor,
`--runs 3`, a 60 s wall limit and no concurrent benchmark workers.
The runner alternates solver order and records the duration of the
solve call. Report a timing win when all six solves pass validation
and the same solver is faster in all three pairs.

The final four QPs use the standard verification command and default
routing. The example below uses the shared library build for macOS.

```sh
python3 tools/mittelmann_qp.py --cases QCAPRI QGFRDXPN STADAT1 STADAT3 \
  --solvers primal --library out/libprimal.dylib --build 'Release -O2' \
  --tol 1e-8 --runs 3 --limit 60 --wall-limit 60 --memory-limit-mib 8192 \
  --out out/mittelmann/final-qp
```

### Optional conic check

The conic encoding of the quadratic objective is available as an
explicit check for small QPs. The runner applies the same original
model and KKT validation, with a process deadline and memory budget.
Run QCAPRI with this command after preparing the benchmark assets.

```sh
python3 tools/mittelmann_qp.py --cases QCAPRI --solvers primal \
  --primal-qp-conic --library out/libprimal.dylib --build 'Release -O2' \
  --tol 1e-8 --runs 3 --wall-limit 60 --memory-limit-mib 8192 \
  --out out/mittelmann/qcapri-conic
```

The conic engine uses the process deadline. Report its result
separately from the default QP route, which also uses an internal
solver time limit in the full campaign.

## What the verifier checks

HiGHS reads the original QPS independently. For PRIMAL the verifier aligns
rows and columns by name and compares the objective sense and constant,
linear costs, sparse constraint matrix, symmetric Hessian and all bounds.
PRIMAL retains the objective's `N` row as a free row. The verification checks
that extra rows are free and have zero dual price within tolerance.

For QFORPLAN, run with `--fixed-mps` so HiGHS preserves the embedded
blanks in its fixed-width row and column names. PRIMAL retries fixed
columns when its free-format reader rejects such input. The verifier
compares all coefficients and bounds on the original file.

For HUES-MOD, HUESTIS, KSIP and LASER, use
`--cases HUES-MOD HUESTIS KSIP LASER --fixed-mps --preserve-coefficients --solvers primal`.
The worker reads the original constraint and Hessian coefficients from
the fixed columns independently. It accepts a difference from HiGHS
only for nonzero coefficients of magnitude at most $10^{-9}$ that HiGHS
omitted. It compares the resulting matrices, costs and bounds exactly
with those loaded by PRIMAL before measuring a solve. Each record gives
the number of restored entries in each matrix. The Hessian count includes
both halves of off-diagonal entries. These runs measure coverage of the
original QPS. A HiGHS timing on a filtered matrix would represent a
different optimization problem.

For each candidate optimum, the Python worker recomputes the original
objective and KKT conditions with sparse matrix products. In the signed
multipliers $y$ (rows) and $z$ (variable bounds), a positive multiplier acts
on a lower bound. Stationarity is $Qx+c-A^Ty-z=0$. Each primal violation is
scaled by $1+|b|$ for the violated bound. Stationarity is scaled by one plus
the maximum infinity norm of its four terms. The relative gap and
complementarity use the objective scale with the common constant removed.
Solver status and acceptance are recorded separately. An infeasible status
is accepted only with a row certificate whose separating margin can be
recomputed from the original rows and bounds. BPMPD objectives are recorded
as catalogue references at their printed precision.

The targeted runner checks cover an analytic QP, a validated infeasibility
certificate, exact recovery of a filtered fixed-column coefficient, a read
error, a process deadline and an exceeded RSS budget.

```sh
python tools/test_mittelmann_qp.py out/mittelmann/build/libprimal.dylib
```
