"""One Maros–Mészáros solve and independent checks on the original QPS."""

import argparse
import ctypes as C
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import highspy
import numpy as np
import scipy.sparse as sp


@dataclass
class QP:
    A: sp.csc_matrix
    Q: sp.csc_matrix
    c: np.ndarray
    offset: float
    row_lower: np.ndarray
    row_upper: np.ndarray
    col_lower: np.ndarray
    col_upper: np.ndarray
    row_names: list
    col_names: list


def symmetric(triangle):
    return (triangle + triangle.T - sp.diags(triangle.diagonal())).tocsc()


def read_highs(path, *, fixed_mps=False):
    highs = highspy.Highs()
    highs.silent()
    if fixed_mps and highs.setOptionValue("mps_parser_type_free", False) != highspy.HighsStatus.kOk:
        raise ValueError("HiGHS rejected fixed-format MPS reading")
    start = time.perf_counter()
    status = highs.readModel(str(path))
    elapsed = time.perf_counter() - start
    # Fixed-format QPS can warn about its quadratic section. The caller
    # compares the entire loaded model with PRIMAL before solving it.
    if status != highspy.HighsStatus.kOk and not (fixed_mps and status == highspy.HighsStatus.kWarning):
        raise ValueError(f"HiGHS reading original QPS returned {status}")
    model = highs.getModel()
    lp, hess = model.lp_, model.hessian_
    if lp.sense_ != highspy.ObjSense.kMinimize or any(
        kind != highspy.HighsVarType.kContinuous for kind in lp.integrality_
    ):
        raise ValueError("The runner expects a continuous minimization problem")
    m, n = lp.num_row_, lp.num_col_
    a = lp.a_matrix_
    packed = (a.value_, a.index_, a.start_)
    if a.format_ == highspy.MatrixFormat.kColwise:
        A = sp.csc_matrix(packed, shape=(m, n))
    elif a.format_ == highspy.MatrixFormat.kRowwise:
        A = sp.csr_matrix(packed, shape=(m, n)).tocsc()
    else:
        raise ValueError(f"Unsupported matrix format {a.format_}")
    Q = sp.csc_matrix((n, n))
    if hess.dim_:
        if hess.format_ != highspy.HessianFormat.kTriangular:
            raise ValueError(f"Unsupported Hessian format {hess.format_}")
        Q = symmetric(sp.csc_matrix((hess.value_, hess.index_, hess.start_), shape=(n, n)))
    qp = QP(A, Q, np.asarray(lp.col_cost_), lp.offset_, np.asarray(lp.row_lower_),
            np.asarray(lp.row_upper_), np.asarray(lp.col_lower_), np.asarray(lp.col_upper_),
            lp.row_names_, lp.col_names_)
    return highs, qp, elapsed


def restore_fixed_coefficients(path, qp):
    """Read the fixed-column A/Q independently of the solver-side filter."""
    rows = {name: i for i, name in enumerate(qp.row_names)}
    cols = {name: j for j, name in enumerate(qp.col_names)}
    sections = {"ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "QUADOBJ"}
    section, objective = "", None
    a, q = [], []
    m, n = qp.A.shape
    cost = np.zeros(n)
    with path.open() as source:
        for line in source:
            if not line.strip() or line.startswith("*"):
                continue
            if not line[0].isspace():
                section = line.split()[0]
                if section == "ENDATA":
                    break
                if section not in sections and section != "NAME":
                    raise ValueError(f"Unsupported fixed QPS section {section}")
                continue
            if section == "ROWS" and line[1:3].strip() == "N":
                if objective is not None:
                    raise ValueError("Expected a single fixed QPS objective row")
                objective = line[4:12].strip()
            if section not in ("COLUMNS", "QUADOBJ"):
                continue
            col = line[4:12].strip()
            if col not in cols:
                raise ValueError(f"Unknown fixed QPS column {col!r}")
            j = cols[col]
            for name_field, value_field in ((slice(14, 22), slice(24, 36)),
                                            (slice(39, 47), slice(49, 61))):
                name, value = line[name_field].strip(), line[value_field].strip()
                if not name and not value:
                    continue
                v = float(value.replace("D", "E").replace("d", "e"))
                if not math.isfinite(v):
                    raise ValueError("Nonfinite fixed QPS coefficient")
                if section == "QUADOBJ" and name in cols:
                    q.append((cols[name], j, v))
                elif section == "COLUMNS" and name == objective:
                    cost[j] += v
                elif section == "COLUMNS" and name in rows:
                    a.append((rows[name], j, v))
                else:
                    raise ValueError(f"Unknown fixed QPS row or Hessian index {name!r}")

    def matrix(terms, shape):
        if not terms:
            return sp.csc_matrix(shape)
        i, j, values = zip(*terms)
        return sp.csc_matrix((values, (i, j)), shape=shape)

    if objective is None or section != "ENDATA" or not np.array_equal(cost, qp.c):
        raise ValueError("Fixed QPS objective or file terminator does not match")
    counts = {}
    for key, original in (("A", matrix(a, (m, n))), ("Q", symmetric(matrix(q, (n, n))))):
        original.eliminate_zeros()
        filtered = getattr(qp, key)
        dropped = (original - filtered).tocoo()
        if (np.any(abs(dropped.data) > 1e-9)
                or (dropped.nnz and np.any(np.asarray(filtered[dropped.row, dropped.col])))):
            raise ValueError(f"Fixed QPS differs in {key} beyond HiGHS coefficient filtering")
        counts[f"restored_{key.lower()}_nnz"] = dropped.nnz
        setattr(qp, key, original)
    return counts


INT, REAL, HANDLE = C.c_int, C.c_double, C.c_void_p
IP, RP, HP = C.POINTER(INT), C.POINTER(REAL), C.POINTER(HANDLE)
INTS = np.ctypeslib.ndpointer(dtype=np.intc, ndim=1, flags="C_CONTIGUOUS")
REALS = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")


class PrimalTask:
    def __init__(self, path):
        self.lib = C.CDLL(str(path))
        self.env, self.task = HANDLE(), HANDLE()

    def api(self, name, types, *args, check=True):
        fn = getattr(self.lib, "PRIMAL_" + name)
        fn.argtypes = types
        fn.restype = INT
        rc = fn(*args)
        if check and rc:
            raise ValueError(f"PRIMAL_{name} returned {rc}")
        return rc

    def call(self, name, types=(), *args, check=True):
        return self.api(name, (HANDLE, *types), self.task, *args, check=check)

    def __enter__(self):
        self.api("makeenv", (HP, HANDLE), C.byref(self.env), None)
        try:
            self.api("maketask", (HANDLE, INT, INT, HP), self.env, 0, 0, C.byref(self.task))
        except Exception:
            self.api("deleteenv", (HP,), C.byref(self.env))
            raise
        return self

    def __exit__(self, *exc):
        self.api("deletetask", (HP,), C.byref(self.task))
        self.api("deleteenv", (HP,), C.byref(self.env))

    def scalar(self, name, kind=INT, status=False):
        out = kind()
        if status:
            self.call(name, (INT, C.POINTER(kind)), 0, C.byref(out))  # PRIMAL_SOL_ITR
        else:
            self.call(name, (C.POINTER(kind),), C.byref(out))
        return out.value

    def bounds(self, kind, size):
        keys = np.empty(size, dtype=np.intc)
        lower, upper = np.empty(size), np.empty(size)
        self.call(f"get{kind}boundslice", (INT, INT, INTS, REALS, REALS),
                  0, size, keys, lower, upper)
        lower[np.isin(keys, (1, 3))] = -np.inf  # UP or FR
        upper[np.isin(keys, (0, 3))] = np.inf   # LO or FR
        return lower, upper

    def names(self, kind, size):
        name = C.c_char_p()
        out = []
        for i in range(size):
            self.call(f"get{kind}nameidx", (INT, C.POINTER(C.c_char_p)), i, C.byref(name))
            out.append(name.value.decode() if name.value else "")
        return out

    def model(self):
        m, n = self.scalar("getnumcon"), self.scalar("getnumvar")
        if self.scalar("getobjsense") != 0:
            raise ValueError("PRIMAL did not read a minimization problem")
        c = np.empty(n)
        self.call("getcslice", (INT, INT, REALS), 0, n, c)
        terms = []
        for count_getter in ("getnumanz", "getnumqobjnz"):
            count = self.scalar(count_getter)
            row, col = np.empty(count, dtype=np.intc), np.empty(count, dtype=np.intc)
            val = np.empty(count)
            if count and count_getter == "getnumanz":
                self.call("getatrip", (C.c_longlong, INTS, INTS, REALS), count, row, col, val)
            elif count:
                numret = INT()
                self.call("getqobj", (INTS, INTS, REALS, INT, IP), row, col, val,
                          count, C.byref(numret))
                if numret.value != count:
                    raise ValueError("Hessian entry count changed")
                row, col = np.maximum(row, col), np.minimum(row, col)
            terms.append((val, (row, col)))
        A = sp.csc_matrix(terms[0], shape=(m, n))
        Q = symmetric(sp.csc_matrix(terms[1], shape=(n, n)))
        return QP(A, Q, c, self.scalar("getcfix", REAL), *self.bounds("con", m),
                  *self.bounds("var", n), self.names("con", m), self.names("var", n))

    def solution(self, name, size):
        out = np.empty(size)
        self.call(name, (INT, INT, INT, REALS), 0, 0, size, out)
        return out

    def ray(self, size):
        y = np.empty(size)
        return None if self.call("getdualray", (REALS,), y, check=False) else y


def verify_model(reference, loaded):
    row_indices = {name: i for i, name in enumerate(loaded.row_names)}
    col_indices = {name: j for j, name in enumerate(loaded.col_names)}
    if set(reference.col_names) != set(col_indices) or not set(reference.row_names) <= row_indices.keys():
        raise ValueError("Model reader mismatch in row or column names")
    # The native MPS reader retains the N row of the objective as a free row.
    extra = np.array([row_indices[name] for name in row_indices.keys() - set(reference.row_names)],
                     dtype=np.intp)
    if np.any(np.isfinite(loaded.row_lower[extra]) | np.isfinite(loaded.row_upper[extra])):
        raise ValueError("Model reader added a constrained row")
    rows = np.array([row_indices[name] for name in reference.row_names], dtype=np.intp)
    cols = np.array([col_indices[name] for name in reference.col_names], dtype=np.intp)
    for key, actual in (("offset", loaded.offset), ("c", loaded.c[cols]),
                        ("row_lower", loaded.row_lower[rows]), ("row_upper", loaded.row_upper[rows]),
                        ("col_lower", loaded.col_lower[cols]), ("col_upper", loaded.col_upper[cols])):
        if not np.array_equal(getattr(reference, key), actual):
            raise ValueError(f"Model reader mismatch in {key}")
    for key, actual in (("A", loaded.A[rows, :][:, cols]), ("Q", loaded.Q[cols, :][:, cols])):
        if (getattr(reference, key) != actual).nnz:
            raise ValueError(f"Model reader mismatch in {key}")
    return rows, cols, extra


def infnorm(x):
    return float(np.max(np.abs(x), initial=0.0))


def side_checks(activity, prices, lower, upper):
    """Dual uses positive prices for lower bounds and negative for upper."""
    primal, dual, comp, contribution = 0.0, 0.0, 0.0, 0.0
    for sense, bound in ((1, lower), (-1, upper)):
        present = np.isfinite(bound)
        magnitude = np.maximum(sense * prices, 0)
        slack = sense * (activity[present] - bound[present])
        primal = max(primal, infnorm(np.minimum(slack, 0) / (1 + abs(bound[present]))))
        dual = max(dual, infnorm(magnitude[~present]))
        comp = max(comp, infnorm(slack * magnitude[present]))
        contribution += float(np.dot(prices[present] * (magnitude[present] > 0), bound[present]))
    return primal, dual, comp, contribution


def verify_solution(qp, x, y, z, reported, tolerance):
    m, n = qp.A.shape
    if [x.shape, y.shape, z.shape] != [(n,), (m,), (n,)] or not all(
        np.all(np.isfinite(v)) for v in (x, y, z)
    ):
        raise ValueError("Invalid primal or dual vector")
    Ax, Qx, ATy = qp.A @ x, qp.Q @ x, qp.A.T @ y
    rp, rd, rc, row_support = side_checks(Ax, y, qp.row_lower, qp.row_upper)
    cp, cd, cc, col_support = side_checks(x, z, qp.col_lower, qp.col_upper)
    half_q = 0.5 * float(x @ Qx)
    objective = qp.offset + float(qp.c @ x) + half_q
    bound = qp.offset - half_q + row_support + col_support
    objective_scale = 1 + max(abs(objective), abs(bound))
    # Exclude the common objective constant from the accuracy scale.
    gap_scale = 1 + max(abs(objective - qp.offset), abs(bound - qp.offset))
    residuals = dict(
        primal_residual=max(rp, cp),
        dual_residual=max(rd, cd, infnorm(Qx + qp.c - ATy - z)) /
        (1 + max(infnorm(Qx), infnorm(qp.c), infnorm(ATy), infnorm(z))),
        complementarity=max(rc, cc) / gap_scale,
        gap=abs(objective - bound) / gap_scale,
        objective_error=abs(objective - reported) / objective_scale,
    )
    if not all(math.isfinite(v) for v in (objective, bound, *residuals.values())):
        raise ValueError("Nonfinite objective or KKT check")
    return dict(objective=objective, dual_objective=bound, **residuals,
                accepted=max(residuals.values()) <= tolerance)


def certificate_margin(qp, ray):
    if ray is None or ray.shape != qp.row_lower.shape or not np.all(np.isfinite(ray)):
        return None

    def infimum(c, lower, upper):
        active = c != 0
        bounds = np.where(c[active] > 0, lower[active], upper[active])
        return float(c[active] @ bounds) if np.all(np.isfinite(bounds)) else -math.inf

    scale = infnorm(ray)
    if scale == 0:
        return None
    ray = ray / scale
    gap = max(
        infimum(sign * ray, qp.row_lower, qp.row_upper)
        + infimum(-sign * (qp.A.T @ ray), qp.col_lower, qp.col_upper)
        for sign in (-1, 1)
    )
    return gap if math.isfinite(gap) else None


def solve_primal(options, qp, result, vectors):
    start = time.perf_counter()
    with PrimalTask(options.library) as native:
        ver = [INT() for _ in range(3)]
        native.api("getversion", (IP, IP, IP), *(C.byref(v) for v in ver))
        result["version"] = ".".join(str(v.value) for v in ver)
        created = time.perf_counter() - start
        print("phase: primal_read", file=sys.stderr, flush=True)
        start = time.perf_counter()
        rc = native.call("readdata", (C.c_char_p,), os.fsencode(options.model), check=False)
        result["parse_s"] = time.perf_counter() - start
        if rc:
            result.update(status="read_error", return_code=rc)
            return
        print("phase: model_check", file=sys.stderr, flush=True)
        start = time.perf_counter()
        loaded = native.model()
        rows, cols, extra = verify_model(qp, loaded)
        m, n = loaded.A.shape
        result.update(native_n=n, native_m=m)
        del loaded
        result["model_check_s"] = time.perf_counter() - start
        start = time.perf_counter()
        for key in ("PFEAS", "DFEAS", "REL_GAP"):
            name = f"PRIMAL_DPAR_INTPNT_QO_TOL_{key}".encode()
            native.call("putnadouparam", (C.c_char_p, REAL), name, options.tol)
        if options.limit is not None:
            native.call("putnadouparam", (C.c_char_p, REAL),
                        b"PRIMAL_DPAR_OPTIMIZER_MAX_TIME", options.limit)
        native.call("putnaintparam", (C.c_char_p, INT), b"PRIMAL_IPAR_NUM_THREADS", 1)
        result["setup_s"] = created + time.perf_counter() - start
        print("phase: solve", file=sys.stderr, flush=True)
        start = time.perf_counter()
        rc = native.call("optimize", check=False)
        result["solve_s"] = time.perf_counter() - start
        print("phase: solution_check", file=sys.stderr, flush=True)
        result["return_code"] = rc
        sol, pro = native.scalar("getsolsta", status=True), native.scalar("getprosta", status=True)
        result.update(solsta=sol, prosta=pro)
        if rc == 0 and sol == 1:
            x = native.solution("getxxslice", n)[cols]
            row_duals = -native.solution("getyslice", m)
            if infnorm(row_duals[extra]) > options.tol:
                raise ValueError("Nonzero price on an extra free row")
            y = row_duals[rows]
            z = (-native.solution("getslxslice", n) - native.solution("getsuxslice", n))[cols]
            vectors.update(x=x, y=y, z=z)
            result["status"] = "optimal"
            result.update(verify_solution(qp, x, y, z,
                                          native.scalar("getprimalobj", REAL, status=True),
                                          options.tol))
        elif rc == 1002 or pro == 4:
            ray = native.ray(m)
            if ray is not None and np.all(ray[extra] == 0):
                ray = ray[rows]
                vectors["dual_ray"] = ray
            else:
                ray = None
            result["status"] = "infeasible"
            result["certificate_margin"] = certificate_margin(qp, ray)
            result["accepted"] = (result["certificate_margin"] or 0) > options.tol
        else:
            result["status"] = {1003: "unbounded", 1004: "allocation_error",
                                1007: "iteration_limit", 1008: "time_limit"}.get(rc, "solver_error")


def solve_highs(options, qp, highs, parse_s, result, vectors):
    result["version"], result["parse_s"] = highs.version(), parse_s
    start = time.perf_counter()
    if options.limit is not None and highs.setOptionValue("time_limit", options.limit) != highspy.HighsStatus.kOk:
        raise ValueError(f"HiGHS rejected time_limit={options.limit}")
    for name, value in (("threads", 1), ("primal_feasibility_tolerance", options.tol),
                        ("dual_feasibility_tolerance", options.tol),
                        ("optimality_tolerance", options.tol),
                        ("kkt_tolerance", options.tol)):
        if highs.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise ValueError(f"HiGHS rejected {name}={value}")
    result["setup_s"] = time.perf_counter() - start
    print("phase: solve", file=sys.stderr, flush=True)
    start = time.perf_counter()
    rc = highs.run()
    result["solve_s"] = time.perf_counter() - start
    print("phase: solution_check", file=sys.stderr, flush=True)
    result["return_code"] = int(rc)
    model_status = highs.getModelStatus()
    result["native_status"] = highs.modelStatusToString(model_status)
    statuses = highspy.HighsModelStatus
    result["status"] = {statuses.kOptimal: "optimal", statuses.kInfeasible: "infeasible",
                        statuses.kUnbounded: "unbounded", statuses.kTimeLimit: "time_limit",
                        statuses.kUnboundedOrInfeasible: "infeasible_or_unbounded",
                        statuses.kIterationLimit: "iteration_limit"}.get(model_status, "solver_error")
    if model_status == statuses.kOptimal:
        sol = highs.getSolution()
        x, y, z = (np.asarray(v) for v in (sol.col_value, sol.row_dual, sol.col_dual))
        vectors.update(x=x, y=y, z=z)
        result.update(verify_solution(qp, x, y, z, highs.getObjectiveValue(), options.tol))
    elif model_status == statuses.kInfeasible:
        rc, exists, y = highs.getDualRay()
        ray = np.asarray(y) if rc == highspy.HighsStatus.kOk and exists else None
        if ray is not None:
            vectors["dual_ray"] = ray
        result["certificate_margin"] = certificate_margin(qp, ray)
        result["accepted"] = (result["certificate_margin"] or 0) > options.tol


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("solver", choices=("primal", "highs"))
    arg.add_argument("model", type=Path)
    arg.add_argument("vectors", type=Path)
    arg.add_argument("--library", type=Path)
    arg.add_argument("--limit", type=float)
    arg.add_argument("--tol", type=float, required=True)
    arg.add_argument("--fixed-mps", action="store_true")
    arg.add_argument("--preserve-coefficients", action="store_true")
    options = arg.parse_args()
    if options.fixed_mps and (options.library is None or not options.library.is_file()):
        arg.error("--fixed-mps requires a PRIMAL library for model comparison")
    if options.preserve_coefficients and (not options.fixed_mps or options.solver != "primal"):
        arg.error("--preserve-coefficients applies to fixed-format PRIMAL runs")
    result = dict(accepted=False)
    vectors = {}
    print("phase: reference_read", file=sys.stderr, flush=True)
    try:
        highs, qp, parse_s = read_highs(options.model, fixed_mps=options.fixed_mps)
        if options.preserve_coefficients:
            result.update(restore_fixed_coefficients(options.model, qp))
    except ValueError as error:
        result.update(status="read_error", detail=str(error))
    else:
        result.update(n=qp.A.shape[1], m=qp.A.shape[0], offset=qp.offset)
        try:
            if options.solver == "primal":
                del highs  # keep only the original sparse data for verification
                solve_primal(options, qp, result, vectors)
            else:
                if options.fixed_mps:
                    print("phase: model_check", file=sys.stderr, flush=True)
                    start = time.perf_counter()
                    with PrimalTask(options.library) as native:
                        native.call("readdata", (C.c_char_p,), os.fsencode(options.model))
                        verify_model(qp, native.model())
                    result["model_check_s"] = time.perf_counter() - start
                solve_highs(options, qp, highs, parse_s, result, vectors)
        except (ValueError, RuntimeError) as error:
            result.update(status="validation_error", detail=str(error))
    if vectors:
        np.savez(options.vectors, **vectors)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
