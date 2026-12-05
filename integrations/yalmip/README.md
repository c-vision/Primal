# PRIMAL from YALMIP

The adapter provides `optimize(F, objective, sdpsettings('solver','primal'))`
with a native MEX gateway. It accepts linear and convex quadratic objectives,
linear rows, integer and binary variables, second-order cones and real
semidefinite constraints. It returns duals for continuous optima in the
original YALMIP row and cone order.

YALMIP discovers solvers through `solvers/definesolvers.m`. The installer adds
one entry to a YALMIP checkout you select. Use a user-writable checkout and
repeat registration after replacing it with a new revision. The installer
can be called repeatedly on the same checkout.

## Build the gateway

From the PRIMAL repository root, build a position-independent static library:

```sh
make OUT=out/yalmip-native \
  CFLAGS='-std=c99 -O2 -Wall -Wextra -pedantic -fPIC' lib
mkdir -p out/yalmip
```

In MATLAB on macOS or Linux, start in the PRIMAL root with a configured C++
MEX compiler (`mex -setup C++`):

```matlab
root = pwd;
mex('-R2017b', ['-I', root], fullfile(root, 'integrations', 'yalmip', 'primal_mex.cpp'), ...
    fullfile(root, 'out', 'yalmip-native', 'libprimal.a'), '-lm', '-lpthread', ...
    '-outdir', fullfile(root, 'out', 'yalmip'));
```

For GNU Octave, use its development tools from the PRIMAL root:

```sh
mkoctfile --mex -std=c++17 -I. integrations/yalmip/primal_mex.cpp \
  out/yalmip-native/libprimal.a -lm -pthread -o out/yalmip/primal_mex
```

## Register and solve

Start MATLAB or Octave in the PRIMAL root. Point `yalmip_root` to your
[YALMIP checkout](https://github.com/yalmip/YALMIP):

```matlab
yalmip_root = '/path/to/YALMIP';
addpath(genpath(yalmip_root));
addpath(fullfile(pwd, 'integrations', 'yalmip'), fullfile(pwd, 'out', 'yalmip'));
install_primal_yalmip(yalmip_root);

x = sdpvar(1, 1);
floor_constraint = (x >= 2);
diagnostics = optimize(floor_constraint, x + 7, sdpsettings('solver', 'primal'));
assert(diagnostics.problem == 0);
disp([value(x), dual(floor_constraint)]);  % [2, 1]
```

Run `smoke_primal_yalmip` to check the model classes and solution recovery.
The adapter was verified with GNU Octave 8.4 and YALMIP revision
`0a646b220aedd7b24913aa0e1b716f21a4b747d0`. Direct exponential and power cone
loading and mixed-integer duals are outside the current adapter surface.
