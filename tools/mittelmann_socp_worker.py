"""Solve and independently verify the continuous linear/SOC subset of CBF."""

import argparse
import ctypes as C
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from mittelmann_qp_worker import INT, INTS, REAL, REALS, PrimalTask

GROUP = np.dtype([("kind", "S16"), ("size", "i4")])
COORD = np.dtype([("row", "i4"), ("col", "i4"), ("value", "f8")])
VECTOR = np.dtype([("index", "i4"), ("value", "f8")])
KINDS = (b"F", b"L=", b"L+", b"L-", b"Q", b"QR")


def phase(name, progress=None):
    print("phase: " + name, file=sys.stderr, flush=True)
    if progress:
        print("progress: " + json.dumps(progress), file=sys.stderr, flush=True)


@dataclass
class Domains:
    size: int
    groups: np.ndarray

    @property
    def starts(self):
        sizes = self.groups["size"]
        return np.cumsum(sizes, dtype=np.intp)-sizes

    @property
    def kind(self):
        return np.repeat(self.groups["kind"], self.groups["size"])

    def cones(self):
        for (kind, size), start in zip(self.groups, self.starts):
            if kind in (b"Q", b"QR"):
                yield kind, int(size), int(start)


@dataclass
class Cbf:
    sense: int
    c: np.ndarray
    offset: float
    A: sparse.csc_matrix
    b: np.ndarray
    var: Domains
    con: Domains


def read_cbf(path):
    # Reuse NumPy's C-level text conversion in bounded batches. Never retain
    # the individual coordinate lines as Python strings.
    def records(source, count, dtype):
        if count < 0:
            raise ValueError("Negative CBF section size")
        output = np.empty(count, dtype=dtype)
        for start in range(0, count, 1_000_000):
            end = min(count, start + 1_000_000)
            block = np.loadtxt(source, dtype=dtype, ndmin=1, max_rows=end-start)
            if len(block) != end-start:
                raise ValueError("Truncated CBF section")
            output[start:end] = block
        return output

    def fields(source):
        for line in source:
            value = line.partition("#")[0].strip()
            if value:
                return value.split()
        raise ValueError("Unexpected end of CBF section")

    def vector(terms, count):
        if np.any((terms["index"] < 0) | (terms["index"] >= count)):
            raise ValueError("CBF vector index out of range")
        values = np.zeros(count)
        np.add.at(values, terms["index"], terms["value"])
        return values

    data = {}
    with path.open() as source:
        for line in source:
            key = line.partition("#")[0].strip()
            if not key:
                continue
            if key in data:
                raise ValueError(f"Duplicate CBF section {key}")
            if key in ("VER", "OBJSENSE", "OBJBCOORD"):
                data[key], = fields(source)
            elif key in ("VAR", "CON"):
                dim, count = map(int, fields(source))
                groups = records(source, count, GROUP)
                sizes = groups["size"]
                types = groups["kind"]
                if (dim < 0 or np.any(sizes <= 0) or sizes.sum() != dim
                        or not np.isin(types, KINDS).all()
                        or np.any((types == b"QR") & (sizes < 2))):
                    raise ValueError(f"Invalid CBF domains in {key}")
                data[key] = Domains(dim, groups)
            elif key in ("ACOORD", "BCOORD", "OBJACOORD"):
                count, = map(int, fields(source))
                data[key] = records(source, count, COORD if key == "ACOORD" else VECTOR)
                if not np.isfinite(data[key]["value"]).all():
                    raise ValueError(f"Nonfinite CBF coefficient in {key}")
            elif key in ("INT", "PSDVAR", "PSDCON"):
                if fields(source) != ["0"]:
                    raise ValueError(f"Unsupported nonempty CBF section {key}")
                data[key] = 0
            else:
                raise ValueError(f"Unsupported CBF section {key}")
    if not {"VER", "OBJSENSE", "VAR", "CON"} <= data.keys():
        raise ValueError("Missing required CBF section")
    if data["VER"] not in ("1", "2", "3", "4") or data["OBJSENSE"] not in ("MIN", "MAX"):
        raise ValueError("Unsupported CBF version or objective sense")
    var, con = data["VAR"], data["CON"]
    a = data.pop("ACOORD", np.empty(0, COORD))
    A = sparse.csc_matrix((a["value"], (a["row"], a["col"])), shape=(con.size, var.size))
    A.eliminate_zeros()
    c = vector(data.get("OBJACOORD", np.empty(0, VECTOR)), var.size)
    b = vector(data.get("BCOORD", np.empty(0, VECTOR)), con.size)
    offset = float(data.get("OBJBCOORD", 0))
    if not math.isfinite(offset):
        raise ValueError("Nonfinite objective offset")
    return Cbf(1 if data["OBJSENSE"] == "MIN" else -1, c, offset, A, b, var, con)


def domain_map(dom, clarabel):
    """T maps original domains into Clarabel domains, dropping only free rows."""
    kinds = dom.kind
    used = kinds != b"F"
    columns = np.flatnonzero(used)
    count = len(columns)
    target = np.cumsum(used, dtype=np.intp)-1
    rotate = dom.starts[dom.groups["kind"] == b"QR"]
    first = target[rotate]
    second = first+1
    diag = np.where(kinds[used] == b"L-", -1.0, 1.0)
    root = 1/math.sqrt(2)
    diag[first], diag[second] = root, -root
    T = sparse.csc_matrix((np.r_[diag, np.full(2*len(first), root)],
                          (np.r_[np.arange(count), first, second],
                           np.r_[columns, rotate+1, rotate])), shape=(count, dom.size))
    cones = []
    pending_kind, pending_size = b"", 0
    constructors = {
        b"L=": clarabel.ZeroConeT, b"L+": clarabel.NonnegativeConeT,
        b"Q": clarabel.SecondOrderConeT, b"QR": clarabel.SecondOrderConeT,
    }
    for kind, size in dom.groups:
        if kind == b"F":
            continue
        if kind == b"L-":
            kind = b"L+"
        size = int(size)
        if kind == pending_kind and kind in (b"L=", b"L+"):
            pending_size += size
        else:
            if pending_size:
                cones.append(constructors[pending_kind](pending_size))
            pending_kind, pending_size = kind, size
    if pending_size:
        cones.append(constructors[pending_kind](pending_size))
    return T, cones


def infnorm(a):
    return float(np.max(np.abs(a), initial=0.0))


def cone_residual(values, dom, *, dual=False, scale=1.0):
    """Original scalar residuals and SOC/rotated SOC membership violations."""
    kinds = dom.kind
    scale = np.broadcast_to(scale, values.shape)
    fixed = kinds == (b"F" if dual else b"L=")
    positive = kinds == b"L+"
    negative = kinds == b"L-"
    error = max(infnorm(values[fixed]/scale[fixed]),
                infnorm(np.minimum(values[positive], 0)/scale[positive]),
                infnorm(np.maximum(values[negative], 0)/scale[negative]))
    types, sizes = dom.groups["kind"], dom.groups["size"]
    q = (types == b"Q") | (types == b"QR")
    if not q.any():
        return error
    starts = dom.starts
    rot = starts[types == b"QR"]
    v = values.copy()
    root = 1/math.sqrt(2)
    v[rot], v[rot+1] = root*(v[rot]+v[rot+1]), root*(v[rot]-v[rot+1])
    heads = v[starts[q]].copy()
    v[starts[q]] = 0
    tails = np.hypot.reduceat(v, starts)[q]
    return max(error, infnorm(np.maximum(tails-heads, 0)/(1+np.maximum(tails, abs(heads)))))


def verify(model, x, y, z, reported, tolerance):
    if not all(np.isfinite(v).all() for v in (x, y, z)):
        raise ValueError("Nonfinite primal or dual iterate")
    Ax, ATy = model.A @ x, model.A.T @ y
    activity = Ax + model.b
    c = model.sense*model.c
    pobj, dobj = float(c @ x), -float(model.b @ y)
    dual_scale = 1 + max(infnorm(c), infnorm(ATy), infnorm(z))
    gap_scale = 1 + max(abs(pobj), abs(dobj))
    residuals = dict(
        primal_residual=max(cone_residual(x, model.var, scale=1+abs(x)),
                            cone_residual(activity, model.con, scale=1+np.maximum(abs(Ax), abs(model.b)))),
        dual_residual=max(infnorm(c-ATy-z)/dual_scale,
                          cone_residual(y, model.con, dual=True, scale=dual_scale),
                          cone_residual(z, model.var, dual=True, scale=dual_scale)),
        complementarity=max(abs(float(x @ z)), abs(float(activity @ y)))/gap_scale,
        gap=abs(pobj-dobj)/gap_scale,
    )
    objective = model.offset + model.sense*pobj
    residuals["objective_error"] = abs(objective-reported)/(1+max(abs(objective), abs(reported)))
    if not all(math.isfinite(v) for v in (*residuals.values(), objective, dobj)):
        raise ValueError("Nonfinite objective or residual")
    return dict(objective=objective, dual_objective=model.offset+model.sense*dobj,
                **residuals, accepted=max(residuals.values()) <= tolerance)


def solve_clarabel(model, options, result):
    import clarabel

    phase("setup", result)
    start = time.perf_counter()
    R, row_cones = domain_map(model.con, clarabel)
    X, var_cones = domain_map(model.var, clarabel)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = options.tol
    settings.time_limit = options.limit
    solver = clarabel.DefaultSolver(sparse.csc_matrix((model.var.size,)*2), model.sense*model.c,
                                    -sparse.vstack((R @ model.A, X), format="csc"),
                                    np.r_[R @ model.b, np.zeros(X.shape[0])],
                                    row_cones+var_cones, settings)
    result.update(version=clarabel.__version__, setup_s=time.perf_counter()-start)
    phase("solve", result)
    start = time.perf_counter()
    sol = solver.solve()
    result.update(solve_s=time.perf_counter()-start, status=str(sol.status),
                  iterations=sol.iterations)
    if sol.status in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
        phase("solution_check", result)
        x = np.asarray(sol.x)
        dual = np.asarray(sol.z)
        y, z = R.T @ dual[:R.shape[0]], X.T @ dual[R.shape[0]:]
        result.update(verify(model, x, y, z, model.offset+model.sense*sol.obj_val, options.tol))
        return x, y, z
    return None


def native_bounds(domains, offset, *, rows):
    kinds = domains.kind
    eq = (kinds == b"L=") | (rows & np.isin(kinds, (b"Q", b"QR")))
    lo = np.where(eq | (kinds == b"L+"), offset, -np.inf)
    hi = np.where(eq | (kinds == b"L-"), offset, np.inf)
    return lo, hi


def check_native(native, model):
    m, n = model.A.shape
    aux = np.flatnonzero(np.isin(model.con.kind, (b"Q", b"QR")))
    if (native.scalar("getnumcon") != m or native.scalar("getnumvar") != n+len(aux)
            or native.scalar("getobjsense") != (0 if model.sense == 1 else 1)
            or native.scalar("getcfix", REAL) != model.offset):
        raise ValueError("Native CBF dimensions, sense or offset differ")
    cost = np.empty(n+len(aux))
    native.call("getcslice", (INT, INT, REALS), 0, len(cost), cost)
    if not np.array_equal(cost[:n], model.c) or np.any(cost[n:]):
        raise ValueError("Native CBF objective differs")
    for kind, length, expected in (
        ("con", m, native_bounds(model.con, -model.b, rows=True)),
        ("var", n+len(aux), tuple(np.r_[side, np.full(len(aux), bound)] for side, bound in
                                 zip(native_bounds(model.var, 0, rows=False), (-np.inf, np.inf)))),
    ):
        if not all(np.array_equal(a, b) for a, b in zip(native.bounds(kind, length), expected)):
            raise ValueError(f"Native CBF {kind} bounds differ")
    count = native.scalar("getnumanz")
    i, j, a = np.empty(count, np.intc), np.empty(count, np.intc), np.empty(count)
    native.call("getatrip", (C.c_longlong, INTS, INTS, REALS), count, i, j, a)
    matrix = sparse.csc_matrix((a, (i, j)), shape=(m, len(cost)))
    if (matrix[:, :n] != model.A).nnz:
        raise ValueError("Native CBF constraint coefficients differ")
    tail = matrix[:, n:].tocsc()
    if not (np.array_equal(tail.indptr, np.arange(len(aux)+1))
            and np.array_equal(tail.indices, aux) and (tail.data == -1).all()):
        raise ValueError("Native CBF cone links differ")
    ncones, index, next_aux = native.scalar("getnumcone"), 0, n
    for dom in (model.var, model.con):
        for kind, size, start in dom.cones():
            if dom is model.con:
                start = next_aux
                next_aux += size
            ct, k = INT(), INT()
            members = np.empty(size, np.intc)
            if index >= ncones:
                raise ValueError("Native CBF cone count differs")
            count = INT()
            native.call("getnumconemem", (INT, C.POINTER(INT)), index, C.byref(count))
            if count.value != size:
                raise ValueError("Native CBF cone dimension differs")
            native.call("getcone", (INT, C.POINTER(INT), C.POINTER(INT), INTS),
                        index, C.byref(ct), C.byref(k), members)
            if ct.value != (0 if kind == b"Q" else 1) or not np.array_equal(members, np.arange(start, start+size)):
                raise ValueError("Native CBF cone members differ")
            index += 1
    if index != ncones:
        raise ValueError("Native CBF cone count differs")


def solve_primal(options, result):
    with PrimalTask(options.library) as native:
        phase("native_read")
        start = time.perf_counter()
        rc = native.call("readdata", (C.c_char_p,), os.fsencode(options.model), check=False)
        result["native_read_s"] = time.perf_counter()-start
        if rc:
            result.update(status="read_error", return_code=rc)
            return None
        phase("reference_read", result)
        model = read_model(options, result)
        phase("model_check", result)
        start = time.perf_counter()
        check_native(native, model)
        result["model_check_s"] = time.perf_counter()-start
        phase("setup", result)
        for key in ("PFEAS", "DFEAS", "REL_GAP"):
            name = f"PRIMAL_DPAR_INTPNT_CO_TOL_{key}".encode()
            native.call("putnadouparam", (C.c_char_p, REAL), name, options.tol)
        native.call("putnadouparam", (C.c_char_p, REAL), b"PRIMAL_DPAR_OPTIMIZER_MAX_TIME", options.limit)
        native.call("putnaintparam", (C.c_char_p, INT), b"PRIMAL_IPAR_NUM_THREADS", 1)
        ver = [INT() for _ in range(3)]
        native.api("getversion", (C.POINTER(INT),)*3, *(C.byref(v) for v in ver))
        result["version"] = ".".join(str(v.value) for v in ver)
        phase("solve", result)
        start = time.perf_counter()
        rc = native.call("optimize", check=False)
        result.update(solve_s=time.perf_counter()-start, return_code=rc)
        solsta = native.scalar("getsolsta", status=True)
        result["solsta"] = solsta
        if rc or solsta != 1:
            result["status"] = {1007: "iteration_limit", 1008: "time_limit",
                                1002: "infeasible", 1003: "unbounded", 1004: "allocation_error"}.get(
                                    rc, "solver_error" if rc else "no_optimum")
            return None
        phase("solution_check", result)
        m, n = model.A.shape
        x = native.solution("getxxslice", native.scalar("getnumvar"))[:n]
        y = -model.sense*native.solution("getyslice", m)
        # A CBF variable belongs to exactly one domain. Its full dual is
        # recovered from stationarity, including on cone members.
        z = model.sense*model.c-model.A.T @ y
        result.update(status="optimal", **verify(model, x, y, z,
                      native.scalar("getprimalobj", REAL, status=True), options.tol))
        return x, y, z


def read_model(options, result):
    start = time.perf_counter()
    model = read_cbf(options.model)
    result.update(reference_read_s=time.perf_counter()-start, n=model.var.size,
                  m=model.con.size, nnz=model.A.nnz, offset=model.offset,
                  cones=sum(np.isin(dom.groups["kind"], (b"Q", b"QR")).sum().item()
                            for dom in (model.var, model.con)))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("primal", "clarabel"))
    parser.add_argument("model", type=Path)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--tol", type=float, required=True)
    parser.add_argument("--limit", type=float, required=True)
    options = parser.parse_args()
    result = dict(accepted=False)
    try:
        if options.solver == "primal":
            vectors = solve_primal(options, result)
        else:
            phase("reference_read")
            vectors = solve_clarabel(read_model(options, result), options, result)
        if vectors is not None:
            np.savez(options.vectors, x=vectors[0], y=vectors[1], z=vectors[2])
    except (ValueError, RuntimeError, MemoryError) as error:
        result.update(status="worker_error", detail=str(error), accepted=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
