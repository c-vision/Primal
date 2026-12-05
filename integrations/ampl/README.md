# PRIMAL from AMPL

`primalampl` is an AMPL MP solver driver. AMPL sends the model as an `.nl`
file, MP reformulates it for the driver, and the driver returns the solution
and solve status to AMPL in a `.sol` file.

## Build

Use CMake, a C++17 compiler and an [AMPL MP checkout](https://github.com/ampl/mp).
From the PRIMAL repository root:

```sh
make lib
mkdir -p out

git clone https://github.com/ampl/mp.git out/ampl-mp
git -C out/ampl-mp checkout 3ae1c3c0c0db758e868d882c92059b925f038957
cmake -S integrations/ampl -B out/ampl \
  -DMP_SOURCE_DIR="$PWD/out/ampl-mp" -DCMAKE_BUILD_TYPE=Release
cmake --build out/ampl --target primalampl --parallel
```

Set `-DPRIMAL_LIBRARY` to the library path if you built PRIMAL in another
output directory. Run `out/ampl/primalampl -v` to see the linked version.

## Solve

Start AMPL in the repository root and run:

```ampl
option solver './out/ampl/primalampl';
option primalampl_options 'lim:time=30';
var x >= 0;
subject to floor: x >= 2;
minimize cost: x + 7;
solve;
display x, cost, floor.dual;
```

The solution is `x = 2`, `cost = 9`, with a row dual of `1`. AMPL presolve
can remove constraints before the driver sees them. Set `option presolve 0;`
to inspect the driver's own treatment of these rows.

The driver accepts linear and convex quadratic objectives, linear rows,
convex quadratic inequalities,
integer and binary variables, and MP reductions for second-order, rotated
second-order and exponential cones. It supports a single objective.
Continuous optima include duals for linear and quadratic rows. Cone multipliers and
infeasibility certificates are unavailable through the driver. Set `lim:time`
in seconds to bound the native solve.

## Verify

With `amplpy` and the AMPL base module installed, run:

```sh
python integrations/ampl/smoke.py out/ampl/primalampl
```

The smoke test checks solution values, objective constants, row duals for
both objective senses, convex quadratic inequalities, integer solutions, SOC,
rotated SOC and exponential constraints. It also checks the AMPL status for infeasible
and unbounded models.
