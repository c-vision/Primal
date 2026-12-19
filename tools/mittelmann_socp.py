#!/usr/bin/env python3
"""Compare PRIMAL and Clarabel on the largest CBLIB models in Mittelmann's SOCP set."""

import argparse
import gzip
import importlib.metadata
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from mittelmann_qp import digest, prepare_assets, put_json, resident_memory_reader, run_supervised

MANIFEST = Path(__file__).with_name("mittelmann_socp_manifest.json")
WORKER = Path(__file__).with_name("mittelmann_socp_worker.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", help="Use a subset of the pinned instance names")
    parser.add_argument("--solvers", choices=("primal", "clarabel"), nargs="+",
                        default=["primal", "clarabel"])
    parser.add_argument("--library", type=Path, help="PRIMAL shared library")
    parser.add_argument("--build", required=True, help="Compiler and build flags")
    parser.add_argument("--assets", type=Path, default=Path("out/mittelmann/large-socp/assets"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--limit", type=float, default=60)
    parser.add_argument("--wall-limit", type=float, default=90)
    parser.add_argument("--memory-limit-mib", type=int, default=8192)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--wide-kkt", action="store_true",
                        help="Enable Primal's rotated epigraph reduction and sparse wide-cone KKT")
    opt = parser.parse_args()
    if (min(opt.runs, opt.memory_limit_mib) < 1 or
            not all(math.isfinite(v) and v > 0 for v in (opt.tol, opt.limit, opt.wall_limit))):
        parser.error("Tolerances and resource limits must be positive and finite")
    if "primal" in opt.solvers and (not opt.library or not opt.library.is_file()):
        parser.error("Supply the built PRIMAL shared library via --library")
    if opt.wide_kkt and "primal" not in opt.solvers:
        parser.error("--wide-kkt requires Primal")
    resident_memory_reader()
    selected = json.loads(MANIFEST.read_text())["instances"]
    if opt.cases:
        unknown = set(opt.cases)-{case["name"] for case in selected}
        if unknown:
            parser.error(f"Unknown instances {sorted(unknown)}")
        selected = [case for case in selected if case["name"] in opt.cases]
    selected.sort(key=lambda entry: -entry["published_columns"])
    prepare_assets(opt.assets, {case["archive"]: case for case in selected}, opt.download)
    opt.out.mkdir(parents=True, exist_ok=True)
    library = opt.library.resolve() if opt.library else None
    solvers = list(dict.fromkeys(opt.solvers))
    root = Path(__file__).resolve().parents[1]
    config = dict(
        dataset="mittelmann-large-socp", cases=[case["name"] for case in selected], solvers=solvers,
        build=opt.build, system=platform.platform(), cpu=platform.processor(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root)),
        dependencies={name: importlib.metadata.version(name) for name in ("clarabel", "numpy", "scipy")},
        library_sha256=digest(library) if library else None,
        manifest_sha256=digest(MANIFEST), worker_sha256=digest(WORKER),
        runner_sha256=digest(Path(__file__)),
        supervisor_sha256=digest(Path(__file__).with_name("mittelmann_qp.py")),
        native_binding_sha256=digest(Path(__file__).with_name("mittelmann_qp_worker.py")),
        tolerance=opt.tol, limit=opt.limit, wall_limit=opt.wall_limit,
        memory_limit_mib=opt.memory_limit_mib, runs=opt.runs, threads=1,
    )
    if opt.wide_kkt:
        config["primal_wide_kkt"] = True
    config_path = opt.out/"run.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        parser.error("The output directory belongs to another run. Choose a new --out")
    put_json(config_path, config)
    models, records = opt.out/"models", opt.out/"runs"
    models.mkdir(exist_ok=True)
    records.mkdir(exist_ok=True)
    all_results = []
    for case in selected:
        name = case["name"]
        target = models/(name+".cbf")
        scratch = target.with_suffix(".tmp")
        try:
            with gzip.open(opt.assets/case["archive"], "rb") as source, scratch.open("wb") as out:
                shutil.copyfileobj(source, out, 1024**2)
            scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
        checksum = digest(target)
        for run in range(opt.runs):
            order = run % len(solvers)
            for solver in solvers[order:] + solvers[:order]:
                base = records/f"{name}-{run+1}-{solver}"
                record = base.with_suffix(".json")
                if record.is_file() and json.loads(record.read_text())["sha256"] == checksum:
                    result = json.loads(record.read_text())
                else:
                    cmd = [sys.executable, str(WORKER.resolve()), solver, str(target.resolve()),
                           str(base.with_suffix(".npz").resolve()), "--tol", str(opt.tol),
                           "--limit", str(opt.limit)]
                    if solver == "primal":
                        cmd.extend(("--library", str(library)))
                    extra_env = {"GMB_SOCP_LDL_WIDE": "1"} if opt.wide_kkt and solver == "primal" else None
                    result = run_supervised(cmd, base, opt.wall_limit, opt.memory_limit_mib, extra_env)
                    last_phase = None
                    for line in base.with_suffix(".stderr").read_text(errors="replace").splitlines():
                        if line.startswith("phase: "):
                            last_phase = line.removeprefix("phase: ")
                        elif line.startswith("progress: "):
                            for key, value in json.loads(line.removeprefix("progress: ")).items():
                                result.setdefault(key, value)
                    if last_phase and not result["accepted"]:
                        result.setdefault("phase", last_phase)
                    result.update(instance=name, solver=solver, run=run+1, sha256=checksum,
                                  published_columns=case["published_columns"])
                    put_json(record, result)
                all_results.append(result)
                print(name, solver, run+1, result["status"], result.get("phase", ""),
                      "verified" if result["accepted"] else "", flush=True)
    put_json(opt.out/"results.json", all_results)


if __name__ == "__main__":
    main()
