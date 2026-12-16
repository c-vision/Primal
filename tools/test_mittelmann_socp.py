"""Check original-model verification for rotated CBF cones with known optima."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from mittelmann_qp import run_supervised
from mittelmann_socp_worker import read_cbf, verify


ROTATED_VAR = """VER
3
OBJSENSE
MIN
VAR
3 1
QR 3
CON
2 1
L= 2
OBJACOORD
1
0 1
ACOORD
2
0 1 1
1 2 1
BCOORD
2
0 -1
1 -1
"""

ROTATED_CON = """VER
3
OBJSENSE
MAX
VAR
1 1
F 1
CON
6 4
QR 3
L- 1
L+ 1
F 1
OBJACOORD
1
0 -1
OBJBCOORD
10
ACOORD
5
3 0 1
0 0 0.25
5 0 4
0 0 0.75
4 0 1
BCOORD
4
2 1
1 0.25
3 -2
1 0.75
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    options = parser.parse_args()
    worker = Path(__file__).with_name("mittelmann_socp_worker.py")
    root = Path("out/mittelmann")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        scratch = Path(directory)
        for name, fixture, optimum in (
            ("rotated-var", ROTATED_VAR, 0.5),
            ("rotated-con", ROTATED_CON, 9.5),
        ):
            path = scratch/(name+".cbf")
            path.write_text(fixture)
            model = read_cbf(path)
            for solver in ("primal", "clarabel"):
                base = scratch/f"{name}-{solver}"
                vectors = base.with_suffix(".npz")
                cmd = [sys.executable, str(worker), solver, str(path), str(vectors),
                       "--tol", "1e-8", "--limit", "5"]
                if solver == "primal":
                    cmd.extend(("--library", str(options.library)))
                result = run_supervised(cmd, base, 10, 1024)
                assert result["accepted"], (name, solver, result)
                assert abs(result["objective"]-optimum) <= 1e-8, result
                with np.load(vectors) as point:
                    infeasible = point["x"].copy()
                    infeasible[0] = 0.4
                    assert not verify(model, infeasible, point["y"], point["z"],
                                      optimum, 1e-8)["accepted"]
        bad = scratch/"bad.cbf"
        for fixture in (ROTATED_VAR.replace("QR 3", "QRA 3"),
                        ROTATED_VAR.removesuffix("1 -1\n")):
            bad.write_text(fixture)
            try:
                read_cbf(bad)
            except ValueError:
                continue
            raise AssertionError("Invalid CBF was accepted")
    print("SOCP runner checks passed")


if __name__ == "__main__":
    main()
