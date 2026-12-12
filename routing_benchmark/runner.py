"""Manifest expansion, isolated subprocess execution, timeout, and resume."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
from importlib.util import find_spec
import json
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import SCHEMA_VERSION
from .checkpoints import atomic_write_json, read_json, sha256_file, stable_hash
from .circuits import FAMILIES
from .summarize import rebuild_summary
from .third_party import THIRD_PARTY_WIDTHS


DEFAULT_SIZES = (10, 20, 30, 40, 60)
DEFAULT_ALGORITHMS = ("vf2", "glasgow")
DEFAULT_MODES = ("initial", "post")


def _case_id(case: dict) -> str:
    spec = case["circuit_spec"]
    name = spec.get("circuit_id") or spec.get("profile", {}).get("profile_id") or spec["family"]
    readable = (
        f"{case['mode']}__{name}__q{spec['size']:03d}__"
        f"{case['algorithm']}__seed{case['compiler_seed']}"
    )
    return f"{readable}__{stable_hash(case)[:12]}"


def expand_cases(config: dict) -> list[dict]:
    specs = config.get("circuit_specs")
    if specs is None:
        specs = [
            {"family": family, "size": size, "seed": config["circuit_seed"]}
            for family in config["families"] for size in config["sizes"]
        ]
    cases = []
    for spec in specs:
        for mode in config["modes"]:
            for algorithm in config["algorithms"]:
                case = {
                    "schema": SCHEMA_VERSION,
                    "mode": mode,
                    "algorithm": algorithm,
                    "circuit_spec": spec,
                    "compiler_seed": config["compiler_seed"],
                    "target_snapshot": config["target_snapshot"],
                    "target_snapshot_sha256": config["target_snapshot_sha256"],
                }
                for key in (
                    "synthetic_heavy_hex", "team_benchmark", "team_benchmark_sha256",
                    "retry_fingerprint", "validate_compilation", "clifford_target", "routing_environment",
                ):
                    if key in config:
                        case[key] = config[key]
                case["case_id"] = _case_id(case)
                cases.append(case)
    return cases


def _run_worker(command: list[str], timeout: float, environment: dict[str, str]):
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        return None, stdout, stderr, True


def parse_csv_values(value: str, cast=str) -> list:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def parse_circuit(value: str) -> tuple[str, int]:
    family, separator, width = value.partition(":")
    known_family = family in FAMILIES or family in THIRD_PARTY_WIDTHS
    if not separator or not known_family or not width.isdecimal() or int(width) < 2:
        raise argparse.ArgumentTypeError("Use a catalog family followed by :WIDTH, for example ring:128")
    if family in THIRD_PARTY_WIDTHS and int(width) != THIRD_PARTY_WIDTHS[family]:
        raise argparse.ArgumentTypeError(f"{family} has fixed width {THIRD_PARTY_WIDTHS[family]}")
    return family, int(width)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable, compile-only layout/routing benchmarks."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--target-snapshot", type=Path)
    target.add_argument("--synthetic-heavy-hex", type=int, metavar="DISTANCE")
    parser.add_argument("--clifford-target", action="store_true", help="Use a native Clifford gate set on a synthetic target for a separate equivalence control")
    parser.add_argument("--team-benchmark", type=Path, help="Pinned teammate benchmark script in the plugin environment")
    parser.add_argument("--team-suite", choices=("smoke", "full"), help="Add the teammate's circuit catalog")
    parser.add_argument("--dataset-profiles", type=Path, help="Mendeley converter's representative inventory. Runs this inventory alone.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--families", help="Comma-separated catalog families")
    parser.add_argument("--sizes", help="Comma-separated circuit widths")
    parser.add_argument("--circuit", type=parse_circuit, action="append", help="Explicit FAMILY:WIDTH case. Repeat to select several.")
    parser.add_argument("--validate", action="store_true", help="Check target legality and logical equivalence where supported")
    parser.add_argument("--modes", help="Comma-separated VF2/Glasgow layout stages: initial,post")
    parser.add_argument("--algorithms", help="Comma-separated layout solvers: vf2,glasgow,vf3,vf3_standard. Each is compared with vf2")
    parser.add_argument("--routing-methods", help="Compare these Qiskit routing-stage plugins with a fixed initial layout. First method is the baseline.")
    parser.add_argument("--case-timeout", type=float, default=30.0)
    parser.add_argument("--circuit-seed", type=int, default=2026)
    parser.add_argument("--compiler-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.team_benchmark is None and (args.team_suite or not args.routing_methods):
        bundled_benchmark = Path(__file__).resolve().parents[1] / "benchmark_vf2_glasgow_ibm.py"
        if bundled_benchmark.is_file():
            args.team_benchmark = bundled_benchmark
    if args.workers < 1 or args.case_timeout <= 0:
        raise ValueError("Workers and case timeout must be positive")
    target_snapshot = args.target_snapshot.resolve() if args.target_snapshot else None
    if target_snapshot is not None and not target_snapshot.is_file():
        raise FileNotFoundError(target_snapshot)
    if args.team_suite and not args.team_benchmark:
        raise ValueError("--team-suite requires --team-benchmark")
    if args.team_suite and args.dataset_profiles:
        raise ValueError("Run --team-suite and --dataset-profiles separately")
    if args.circuit and any((args.families is not None, args.sizes, args.team_suite, args.dataset_profiles)):
        raise ValueError("Use --circuit separately from --families, --sizes, --team-suite, and --dataset-profiles")
    if args.routing_methods is not None:
        from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins

        if args.modes is not None or args.algorithms is not None:
            raise ValueError("Use --routing-methods separately from --modes and --algorithms")
        methods = list(dict.fromkeys(parse_csv_values(args.routing_methods)))
        available = sorted(list_stage_plugins("routing"))
        if len(methods) < 2:
            raise ValueError("Provide at least two distinct routing methods, for example sabre,basic")
        unknown = [name for name in methods if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name not in available]
        if unknown:
            raise ValueError(f"Unknown routing methods {unknown}. Available methods: {', '.join(available)}")
        modes = ["routing"]
        algorithms = methods
    else:
        modes = parse_csv_values(args.modes) if args.modes is not None else list(DEFAULT_MODES)
        algorithms = parse_csv_values(args.algorithms) if args.algorithms is not None else list(DEFAULT_ALGORITHMS)
        if set(modes) - set(DEFAULT_MODES):
            raise ValueError("Layout modes are initial and post. Use --routing-methods for router comparisons")

    config = {
        "schema": SCHEMA_VERSION,
        "target_snapshot": str(target_snapshot) if target_snapshot else None,
        "target_snapshot_sha256": sha256_file(target_snapshot) if target_snapshot else None,
        "families": parse_csv_values(args.families) if args.families is not None else list(FAMILIES),
        "sizes": parse_csv_values(args.sizes, int) if args.sizes is not None else list(DEFAULT_SIZES),
        "modes": modes,
        "algorithms": algorithms,
        "case_timeout_seconds": args.case_timeout,
        "circuit_seed": args.circuit_seed,
        "compiler_seed": args.compiler_seed,
    }
    if modes == ["routing"]:
        plugins = importlib.metadata.entry_points(group="qiskit.transpiler.routing")
        config["routing_environment"] = {
            "qiskit_version": importlib.metadata.version("qiskit"),
            "plugins": {
                method: sorted(
                    [entry.value, entry.dist.name, entry.dist.version]
                    for entry in plugins.select(name=method) if entry.dist is not None
                )
                for method in algorithms
            },
        }
    invalid_families = sorted(set(config["families"]) - set(FAMILIES))
    if invalid_families:
        raise ValueError(f"Unknown circuit families: {invalid_families}")
    if args.circuit:
        config["families"] = []
        config["sizes"] = []
        config["circuit_specs"] = [
            {"family": family, "size": width, "seed": args.circuit_seed}
            for family, width in dict.fromkeys(args.circuit)
        ]
    if args.validate:
        config["validate_compilation"] = True
    if args.clifford_target:
        if args.synthetic_heavy_hex is None:
            raise ValueError("--clifford-target requires --synthetic-heavy-hex")
        config["clifford_target"] = True
    if args.synthetic_heavy_hex is not None:
        if args.synthetic_heavy_hex < 3 or args.synthetic_heavy_hex % 2 == 0:
            raise ValueError("Synthetic heavy-hex distance must be odd and at least three")
        config["synthetic_heavy_hex"] = args.synthetic_heavy_hex
    if args.team_benchmark:
        team_path = args.team_benchmark.resolve()
        config["team_benchmark"] = str(team_path)
        config["team_benchmark_sha256"] = sha256_file(team_path)
    if args.team_suite:
        config["team_suite"] = args.team_suite
    if args.dataset_profiles:
        profiles_path = args.dataset_profiles.resolve()
        config["dataset_profiles_sha256"] = sha256_file(profiles_path)
        config["circuit_specs"] = [
            {"family": "mendeley_proxy", "size": profile["num_qubits"], "profile": profile}
            for profile in read_json(profiles_path)["representatives"]
        ]
    # Include settings that affect solver results in the identity of new runs.
    if args.team_benchmark or args.dataset_profiles or args.synthetic_heavy_hex or args.workers != 1:
        config["workers"] = args.workers
        config["retry_fingerprint"] = {
            key: os.environ.get(key)
            for key in ("QISKIT_GLASGOW_EXECUTABLE", "QISKIT_GLASGOW_TIMEOUT", "QISKIT_GLASGOW_MAX_SOLUTIONS", "RAYON_NUM_THREADS")
        }
    # Plugin builds with a Glasgow search time limit (and VF2 fallback) record the limit in
    # force, so runs made with and without it are never resumed into one another.
    if "glasgow" in algorithms and find_spec("glasgow_module") is not None:
        default_time_limit = getattr(importlib.import_module("glasgow_module"), "_default_time_limit", None)
        if default_time_limit is not None:
            config["glasgow_time_limit_seconds"] = str(default_time_limit())

    created_at = datetime.now(timezone.utc)
    run_dir = (args.output or Path("results") / created_at.strftime("run-%Y%m%dT%H%M%SZ")).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    for child in ("inputs", "cases", "logs"):
        (run_dir / child).mkdir(exist_ok=True)

    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["config"] != config:
            raise RuntimeError("Existing manifest configuration does not match this command")
        cases = manifest["cases"]
    else:
        case_config = config.copy()
        if args.team_suite:
            from qiskit import qpy

            from .target_snapshot import load_target_snapshot, make_heavy_hex_target
            from .team_benchmark import load_team_benchmark

            target = (
                load_target_snapshot(target_snapshot)[0] if target_snapshot else
                make_heavy_hex_target(args.synthetic_heavy_hex, clifford_basis=args.clifford_target)
            )
            team = load_team_benchmark(team_path)
            sources = run_dir / "sources"
            sources.mkdir(exist_ok=True)
            team_specs = []
            for item in team.make_suite(target, args.team_suite):
                source_path = sources / f"{item.circuit_id}.qpy"
                with source_path.open("wb") as stream:
                    qpy.dump(item.circuit, stream)
                team_specs.append({
                    "family": f"team_{item.family}", "size": item.circuit.num_qubits,
                    "circuit_id": item.circuit_id, "seed": item.circuit_seed,
                    "qpy_path": str(source_path), "qpy_sha256": sha256_file(source_path),
                })
            case_config["circuit_specs"] = team_specs + [
                {"family": family, "size": size, "seed": args.circuit_seed}
                for family in config["families"] for size in config["sizes"]
            ]
        cases = expand_cases(case_config)
        if not cases:
            raise ValueError("The benchmark matrix is empty")
        manifest = {
            "schema": SCHEMA_VERSION,
            "created_utc": created_at.isoformat(),
            "config": config,
            "cases": cases,
            "hardware_jobs_submitted": 0,
            "simulations_run": 0,
        }
        atomic_write_json(manifest_path, manifest)

    (run_dir / "RUNNING").write_text(
        json.dumps({"pid": os.getpid(), "started_utc": created_at.isoformat()}, indent=2)
    )
    environment = dict(os.environ)
    environment["PYTHONNOUSERSITE"] = "1"
    log_stream = (run_dir / "runner.log").open("a", buffering=1)

    def run_one(case):
        result_path = run_dir / "cases" / f"{case['case_id']}.json"
        if result_path.exists():
            return None
        input_path = run_dir / "inputs" / f"{case['case_id']}.json"
        atomic_write_json(input_path, case)
        command = [
            sys.executable,
            "-m",
            "routing_benchmark.worker",
            str(input_path),
            str(result_path),
        ]
        started = time.perf_counter()
        returncode, stdout, stderr, timed_out = _run_worker(
            command,
            config["case_timeout_seconds"],
            environment,
        )
        elapsed = time.perf_counter() - started
        (run_dir / "logs" / f"{case['case_id']}.log").write_text(
            f"command={command!r}\nreturncode={returncode!r}\n"
            f"elapsed_seconds={elapsed}\nstdout:\n{stdout}\nstderr:\n{stderr}\n"
        )
        if timed_out:
            atomic_write_json(
                result_path,
                {
                    "schema": SCHEMA_VERSION,
                    "case_id": case["case_id"],
                    "mode": case["mode"],
                    "algorithm": case["algorithm"],
                    "circuit_spec": case["circuit_spec"],
                    "compiler_seed": case["compiler_seed"],
                    "status": "timeout",
                    "timeout_seconds": config["case_timeout_seconds"],
                    "elapsed_seconds": elapsed,
                    "hardware_jobs_submitted": 0,
                    "simulations_run": 0,
                },
            )
        elif not result_path.exists():
            atomic_write_json(
                result_path,
                {
                    "schema": SCHEMA_VERSION,
                    "case_id": case["case_id"],
                    "mode": case["mode"],
                    "algorithm": case["algorithm"],
                    "circuit_spec": case["circuit_spec"],
                    "compiler_seed": case["compiler_seed"],
                    "status": "worker_error",
                    "returncode": returncode,
                    "elapsed_seconds": elapsed,
                    "error": "Worker exited without writing a result checkpoint",
                    "hardware_jobs_submitted": 0,
                    "simulations_run": 0,
                },
            )
        return f"{case['case_id']} {elapsed:.3f}s\n"

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for entry in executor.map(run_one, cases):
            if entry is not None:
                log_stream.write(entry)

    log_stream.close()
    summary = rebuild_summary(run_dir)
    completed_at = datetime.now(timezone.utc)
    complete = {
        "schema": SCHEMA_VERSION,
        "completed_utc": completed_at.isoformat(),
        "run_dir": str(run_dir),
        **summary,
        "hardware_jobs_submitted": 0,
        "simulations_run": 0,
    }
    atomic_write_json(run_dir / "RUN_COMPLETE.json", complete)
    (run_dir / "RUNNING").unlink(missing_ok=True)
    print(f"ROUTING_BENCHMARK_COMPLETE {run_dir / 'RUN_COMPLETE.json'}")


if __name__ == "__main__":
    main()
