#!/usr/bin/env python3
"""Run the Maros–Mészáros QP pilot on the original archived QPS files."""

import argparse
import csv
import ctypes
import errno
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile


MANIFEST = Path(__file__).with_name("mittelmann_qp_manifest.json")
WORKER = Path(__file__).with_name("mittelmann_qp_worker.py")
THREAD_ENV = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def put_json(path, data):
    write_atomic(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def prepare_assets(directory, assets, allow_download):
    directory.mkdir(parents=True, exist_ok=True)
    for name, asset in assets.items():
        path = directory / name
        if not path.exists():
            if not allow_download:
                raise ValueError(f"Missing {path}. Supply the pinned file or use --download")
            with urllib.request.urlopen(asset["url"], timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != asset["sha256"]:
                raise ValueError(f"Downloaded asset does not match the snapshot: {asset['url']}")
            write_atomic(path, data)
        if digest(path) != asset["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")


def stage_models(directory, asset_dir, selected):
    directory.mkdir(parents=True, exist_ok=True)
    archives = sorted({case["archive"] for case in selected})
    with ExitStack() as stack:
        files = {name: stack.enter_context(ZipFile(asset_dir / name)) for name in archives}
        for case in selected:
            # Both readers dispatch on .mps. Preserve the archive member bytes exactly.
            if not re.fullmatch(r"[A-Z0-9_-]+", case["name"]):
                raise ValueError(f"Invalid instance name: {case['name']}")
            source = files[case["archive"]].read(case["member"])
            if len(source) != case["bytes"]:
                raise ValueError(f"Unexpected byte count: {case['member']}")
            target = directory / (case["name"] + ".mps")
            checksum = hashlib.sha256(source).hexdigest()
            if not target.is_file() or digest(target) != checksum:
                write_atomic(target, source)
            yield case, target, checksum


def resident_memory_reader():
    if sys.platform == "darwin":
        # proc_taskinfo from <sys/proc_info.h>: six uint64_t fields
        # followed by twelve int32_t counters. The second field is RSS.
        info = ctypes.create_string_buffer(96)
        proc_pidinfo = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo
        proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                ctypes.c_void_p, ctypes.c_int]
        proc_pidinfo.restype = ctypes.c_int

        def resident_bytes(pid):
            ctypes.set_errno(0)
            size = proc_pidinfo(pid, 4, 0, info, len(info))  # PROC_PIDTASKINFO
            if size == len(info):
                return int.from_bytes(info.raw[8:16], sys.byteorder)
            error = ctypes.get_errno()
            if not size and error in (0, errno.ESRCH):
                return 0
            raise OSError(error, f"Cannot measure RSS of pid {pid}")

        return resident_bytes
    if sys.platform.startswith("linux") and Path("/proc/self/status").is_file():
        def resident_bytes(pid):
            try:
                status = Path(f"/proc/{pid}/status").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                return 0
            for line in status.splitlines():
                if line.startswith(b"VmRSS:"):
                    return int(line.split()[1]) * 1024
            # Zombies can remain in /proc without a userspace address space.
            return 0

        return resident_bytes
    raise ValueError("The RSS limit requires macOS libproc or Linux procfs")


def run_worker(solver, model, base, *, library, tol, limit, wall_limit,
               memory_limit_mib=None, fixed_mps=False, preserve_coefficients=False,
               primal_qp_conic=False):
    cmd = [sys.executable, str(WORKER.resolve()), solver, str(model),
           str(base.with_suffix(".npz")), "--tol", str(tol)]
    if limit is not None:
        cmd.extend(("--limit", str(limit)))
    if library is not None:
        cmd.extend(("--library", str(library)))
    if fixed_mps:
        cmd.append("--fixed-mps")
    if preserve_coefficients:
        cmd.append("--preserve-coefficients")
    extra_env = {"GMB_QP_CONIC": "1"} if primal_qp_conic else None
    return run_supervised(cmd, base, wall_limit, memory_limit_mib, extra_env)


def run_supervised(cmd, base, wall_limit, memory_limit_mib, extra_env=None):
    # Bench tuning and debugging flags can change native routing or tolerances.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GMB_")}
    env.update(THREAD_ENV)
    if extra_env:
        env.update(extra_env)
    resident_bytes = resident_memory_reader() if memory_limit_mib is not None else None
    memory_limit = memory_limit_mib * 1024**2 if resident_bytes is not None else None
    start = time.perf_counter()
    result = dict(accepted=False)
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdout=output, stderr=log, env=env)
        stopped = None
        try:
            while True:
                pid, wait_status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    break
                remaining = start + wall_limit - time.perf_counter()
                if resident_bytes is not None and resident_bytes(proc.pid) > memory_limit:
                    stopped = "memory_limit"
                elif remaining <= 0:
                    stopped = "wall_timeout"
                if stopped:
                    try:
                        os.kill(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, wait_status, usage = os.wait4(proc.pid, 0)
                    if os.waitstatus_to_exitcode(wait_status) != -signal.SIGKILL:
                        stopped = None
                    break
                time.sleep(min(remaining, 0.01))
        except BaseException:
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, wait_status, _ = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(wait_status)
            raise
        proc.returncode = os.waitstatus_to_exitcode(wait_status)
        result["wall_s"] = time.perf_counter() - start
        output.seek(0)
        log.seek(0)
        stdout, stderr = output.read(), log.read()
    result["process_return_code"] = proc.returncode
    peak_rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if memory_limit is not None and peak_rss > memory_limit:
        stopped = "memory_limit"
    if stopped:
        result["status"] = stopped
        phases = [line.removeprefix(b"phase: ") for line in stderr.splitlines()
                  if line.startswith(b"phase: ")]
        if phases:
            result["phase"] = phases[-1].decode("ascii", errors="replace")
    else:
        try:
            if proc.returncode:
                raise ValueError("worker exited before returning a result")
            worker_result = json.loads(stdout)
            if not isinstance(worker_result, dict) or "status" not in worker_result:
                raise ValueError("worker returned invalid JSON")
            result.update(worker_result)
        except ValueError as error:
            result.update(status="crash" if proc.returncode < 0 else "worker_error",
                          detail=str(error))
    result["peak_rss_bytes"] = peak_rss
    write_atomic(base.with_suffix(".stdout"), stdout)
    write_atomic(base.with_suffix(".stderr"), stderr)
    return result


def metadata(options):
    root = WORKER.resolve().parent.parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    return dict(
        dataset="maros-meszaros", build=options.build, revision=revision, dirty=dirty,
        host=platform.node(), system=platform.platform(), cpu=platform.processor(),
        python=platform.python_version(),
        dependencies={name: importlib.metadata.version(name) for name in ("highspy", "numpy", "scipy")},
        library_sha256=digest(options.library) if options.library is not None else None,
        manifest_sha256=digest(MANIFEST), worker_sha256=digest(WORKER),
        runner_sha256=digest(Path(__file__)),
        limit=options.limit, wall_limit=options.wall_limit, memory_limit_mib=options.memory_limit_mib,
        tolerance=options.tol, threads=1, runs=options.runs, fixed_mps=options.fixed_mps,
        preserve_coefficients=options.preserve_coefficients,
        primal_qp_conic=options.primal_qp_conic,
    )


def summarize(directory, records):
    put_json(directory / "results.json", records)
    fields = list(dict.fromkeys(key for record in records for key in record))
    path = directory / "results.csv"
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=directory, delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    totals = Counter((r["solver"], r["status"], r["accepted"]) for r in records)
    for (solver, status, accepted), count in sorted(totals.items()):
        print(f"{solver:6} {status:18} accepted={str(accepted).lower():5} {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cases", nargs="+", type=str.upper, help="Instance names in manifest")
    group.add_argument("--all", action="store_true", help="Run all 138 instances")
    parser.add_argument("--solvers", nargs="+", choices=("primal", "highs"), default=["primal", "highs"])
    parser.add_argument("--library", type=Path, help="Path to the built PRIMAL shared library")
    parser.add_argument("--build", required=True, help="Compiler, flags and build configuration")
    parser.add_argument("--assets", type=Path, default=Path("out/mittelmann/assets"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned assets")
    parser.add_argument("--limit", type=float, help="Optional solver-internal limit in seconds")
    parser.add_argument("--wall-limit", type=float, default=15, help="Process deadline in seconds")
    parser.add_argument("--memory-limit-mib", type=int, help="Stop workers above this resident memory budget")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--fixed-mps", action="store_true",
                        help="Use fixed-format MPS reading and cross-check both loaded models")
    parser.add_argument("--preserve-coefficients", action="store_true",
                        help="Restore coefficients filtered by HiGHS in fixed-format PRIMAL runs")
    parser.add_argument("--primal-qp-conic", action="store_true",
                        help="Try the conic QP encoding with an external process deadline")
    parser.add_argument("--runs", type=int, default=1)
    opt = parser.parse_args()
    if opt.preserve_coefficients and (not opt.fixed_mps or set(opt.solvers) != {"primal"}):
        parser.error("--preserve-coefficients requires --fixed-mps --solvers primal")
    if opt.primal_qp_conic and (set(opt.solvers) != {"primal"} or opt.limit is not None):
        parser.error("--primal-qp-conic requires --solvers primal and a process deadline via --wall-limit")
    limits = (opt.tol, opt.wall_limit) if opt.limit is None else (opt.tol, opt.wall_limit, opt.limit)
    if opt.runs < 1 or not all(math.isfinite(x) and x > 0 for x in limits):
        parser.error("Require positive finite limits, tolerance and at least one run")
    if opt.memory_limit_mib is not None:
        if opt.memory_limit_mib < 1:
            parser.error("Require a positive resident memory budget")
        try:
            resident_memory_reader()(os.getpid())
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if ("primal" in opt.solvers or opt.fixed_mps) and (opt.library is None or not opt.library.is_file()):
        parser.error("Supply --library with the built PRIMAL shared library")
    if opt.library:
        opt.library = opt.library.resolve(strict=True)
    manifest = json.loads(MANIFEST.read_text())
    cases = {item["name"]: item for item in manifest["instances"]}
    requested = list(cases) if opt.all else (opt.cases or manifest["pilot"])
    if set(requested) - cases.keys():
        parser.error("Unknown instances: " + ", ".join(sorted(set(requested) - cases.keys())))
    selected = [cases[name] for name in dict.fromkeys(requested)]
    archives = dict.fromkeys(case["archive"] for case in selected)
    prepare_assets(opt.assets, {name: manifest["assets"][name] for name in archives}, opt.download)
    opt.out.mkdir(parents=True, exist_ok=True)
    config = metadata(opt)
    config_path = opt.out / "run.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        parser.error("The output directory belongs to another configuration. Choose a new --out")
    put_json(config_path, config)
    result_dir = opt.out / "runs"
    result_dir.mkdir(exist_ok=True)
    for case, model, checksum in stage_models(opt.out / "models", opt.assets, selected):
        solvers = list(dict.fromkeys(opt.solvers))
        for run in range(opt.runs):
            # Rotate solver order between repeats on the same host.
            start = run % len(solvers)
            for solver in solvers[start:] + solvers[:start]:
                base = result_dir / f"{case['name']}-{run+1}-{solver}"
                record = base.with_suffix(".json")
                if record.exists() and json.loads(record.read_text())["sha256"] == checksum:
                    continue
                result = run_worker(solver, model.resolve(), base.resolve(), library=opt.library,
                                    tol=opt.tol, limit=opt.limit, wall_limit=opt.wall_limit,
                                    memory_limit_mib=opt.memory_limit_mib, fixed_mps=opt.fixed_mps,
                                    preserve_coefficients=opt.preserve_coefficients,
                                    primal_qp_conic=opt.primal_qp_conic)
                result.update(dataset=manifest["dataset"], instance=case["name"], sha256=checksum,
                              run=run+1, solver=solver, bpmpd_objective=case["bpmpd_objective"])
                if "objective" in result:
                    reference = case["bpmpd_objective"]
                    result["bpmpd_scaled_difference"] = abs(result["objective"] - reference) / (1 + abs(reference))
                put_json(record, result)
                print(f"{case['name']:12} {solver:6} {run+1:2}  {result['status']}", flush=True)
    records = [json.loads(p.read_text()) for p in sorted(result_dir.glob("*.json"))]
    summarize(opt.out, records)


if __name__ == "__main__":
    main()
