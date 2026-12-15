"""Exercise the runner with tiny models and a worker that exceeds its RSS budget."""

import argparse
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from mittelmann_qp import run_worker


FEASIBLE = """NAME          TESTQP
ROWS
 N  COST
 G  LOW
COLUMNS
    X         COST      -4           LOW       1
RHS
    RHS1      COST      -10          LOW       -1
QUADOBJ
    X         X         2
ENDATA
"""
INFEASIBLE = """NAME          TESTLP
ROWS
 N  COST
 G  LOW
 L  UP
COLUMNS
    X         COST      1            LOW       1
    X         UP        1
RHS
    RHS1      LOW       2            UP        1
BOUNDS
 FR BND1      X
ENDATA
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    root = Path("out/mittelmann")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        scratch = Path(scratch)

        def run(solver, name, model, deadline=5, memory_limit_mib=None, **read_options):
            base = scratch / f"{name}-{solver}"
            source = scratch / f"{name}.mps"
            source.write_text(model)
            result = run_worker(solver, source, base, library=args.library.resolve(strict=True),
                                tol=1e-8, limit=3, wall_limit=deadline,
                                memory_limit_mib=memory_limit_mib, **read_options)
            return result

        for solver in ("primal", "highs"):
            # The exact optimum is x=0 and f(x)=10. Use a fixed variable to
            # test objective reporting and KKT separately from convergence.
            fixed = FEASIBLE.replace("QUADOBJ", "BOUNDS\n FX BND1      X         0\nQUADOBJ")
            optimal = run(solver, "optimal", fixed)
            assert optimal["status"] == "optimal" and optimal["accepted"], optimal
            assert abs(optimal["objective"] - 10) <= 1e-8, optimal
            infeasible = run(solver, "infeasible", INFEASIBLE)
            assert infeasible["status"] == "infeasible" and infeasible["accepted"], infeasible
            invalid = run(solver, "invalid", "invalid model\n")
            assert invalid["status"] == "read_error" and not invalid["accepted"], invalid
            timeout = run(solver, "timeout", fixed, deadline=1e-6)
            assert timeout["status"] == "wall_timeout" and not timeout["accepted"], timeout
            print(f"{solver}: optimum, infeasibility certificate, read error and wall timeout passed")

        fixed = FEASIBLE.replace(
            "    X         COST      -4           LOW       1",
            f"    {'X':8}  {'COST':8}  {'-4':12}   {'LOW':8}  1e-12",
        ).replace(
            "    RHS1      COST      -10          LOW       -1",
            f"    {'RHS1':8}  {'COST':8}  {'-10':12}   {'LOW':8}  -1",
        ).replace("QUADOBJ", "BOUNDS\n FX BND1      X         0\nQUADOBJ")
        filtered = run("primal", "filtered", fixed, fixed_mps=True)
        assert filtered["status"] == "validation_error" and "mismatch in A" in filtered["detail"], filtered
        restored = run("primal", "restored", fixed, fixed_mps=True, preserve_coefficients=True)
        assert restored["accepted"] and restored["restored_a_nnz"] == 1, restored
        print("fixed QPS: original small coefficient restored and verified")

        if sys.platform == "darwin" or sys.platform.startswith("linux"):
            worker = scratch / "allocate.py"
            worker.write_text(
                "import sys, time\n"
                "print('phase: solve', file=sys.stderr, flush=True)\n"
                "data = bytearray(96 * 1024**2)\n"
                "for i in range(0, len(data), 4096): data[i] = 1\n"
                "time.sleep(10)\n"
            )
            with patch("mittelmann_qp.WORKER", worker):
                memory = run("primal", "memory", FEASIBLE, memory_limit_mib=64)
            assert memory["status"] == "memory_limit" and not memory["accepted"], memory
            assert memory["peak_rss_bytes"] > 64 * 1024**2 and memory["phase"] == "solve", memory
            print("worker: resident memory budget and interrupted phase passed")


if __name__ == "__main__":
    main()
