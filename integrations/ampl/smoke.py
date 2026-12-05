"""Exercise the AMPL .nl/.sol round trip with analytic solutions."""

import argparse
import math
from pathlib import Path

from amplpy import AMPL, modules


def solve(driver, source, status="solved"):
    ampl = AMPL()
    ampl.eval(source)
    ampl.option["presolve"] = 0
    ampl.option["solver"] = str(driver)
    ampl.solve(verbose=False)
    assert ampl.solve_result == status, (ampl.solve_result, ampl.solve_result_num)
    return ampl


def near(actual, expected):
    assert math.isclose(actual, expected, abs_tol=1e-6, rel_tol=1e-6), (actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path, help="Path to the primalampl executable")
    args = parser.parse_args()
    driver = args.driver.resolve(strict=True)
    modules.load()

    lp = solve(driver, "var x >= 0; minimize cost: x + 7; subject to floor: x >= 2;")
    near(lp.get_value("x"), 2)
    near(lp.get_value("cost"), 9)
    near(lp.get_value("floor.dual"), 1)

    maximum = solve(driver, "var x >= 0; maximize obj: 3*x; subject to cap: x <= 2;")
    near(maximum.get_value("cap.dual"), 3)

    qp = solve(driver, "var x; var y; minimize cost: x^2 + x*y + y^2 - 3*x - 3*y + 4;")
    near(qp.get_value("x"), 1)
    near(qp.get_value("y"), 1)
    near(qp.get_value("cost"), 1)

    qcqp = solve(driver, "var x; var y; maximize gain: x; subject to fix_y: y = 1; "
                         "subject to energy: x^2 + 2*x*y + 2*y^2 <= 5;")
    near(qcqp.get_value("x"), 1)
    near(qcqp.get_value("energy.dual"), 0.25)

    mip = solve(driver, "var x binary; var y binary; maximize gain: 2*x + y; "
                        "subject to budget: x + y <= 1.5;")
    near(mip.get_value("x"), 1)
    near(mip.get_value("y"), 0)
    near(mip.get_value("gain"), 2)

    soc = solve(driver, "var x; var y; var t >= 0; minimize cost: t; "
                        "subject to fix_x: x = 1; subject to fix_y: y = 2; "
                        "subject to cone: x^2 + y^2 <= t^2;")
    near(soc.get_value("t"), math.sqrt(5))

    rsoc = solve(driver, "var x; var u >= 0; var t >= 0; minimize cost: t; "
                         "subject to fix_x: x = 2; subject to fix_u: u = 1; "
                         "subject to cone: x^2 <= 2*u*t;")
    near(rsoc.get_value("t"), 2)

    exp = solve(driver, "var x; var t; minimize cost: t; "
                        "subject to fix_x: x = 1; subject to epi: exp(x) <= t;")
    near(exp.get_value("t"), math.e)

    solve(driver, "var x; minimize obj: x; subject to lo: x >= 2; subject to hi: x <= 1;",
          "infeasible")
    solve(driver, "var x >= 0; minimize obj: -x;", "unbounded")
    print("AMPL smoke tests passed")


if __name__ == "__main__":
    main()
