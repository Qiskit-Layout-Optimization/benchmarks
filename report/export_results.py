"""Export published metrics from local checkpoints using the Python standard library."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


RUNS = (
    "team-rensselaer",
    "team-heavy-hex-291",
    "team-mendeley",
    "large-rensselaer",
    "large-heavy-hex",
    "large-pauli-depth-seed42",
    "large-pauli-depth-seed73",
    "validated-wide-128-256",
    "validated-wide-512",
    "validated-wide-1000",
    "validated-graph-128-256",
    "validated-graph-512",
    "validated-graph-1000",
    "validated-qasmbench-clifford",
    "validated-thirdparty-nonclifford-291",
    "validated-thirdparty-nonclifford-547",
    "validated-mqtbench-1000",
    "validated-clifford-control-1000",
)
SOLVERS = ("vf2", "glasgow")
PAIR_COLUMNS = (
    "family", "qubits", "circuit_id", "circuit_seed", "mode", "compiler_seed",
    "source_topology", "source_qpy_sha256", "input_depth", "input_two_qubit_depth",
    *SOLVERS, "structural_outcome",
)
SOLVER_COLUMNS = (
    "status", "routing_swaps", "two_qubit_gates", "two_qubit_depth", "depth",
    "compile_wall_seconds", "initial_solution_found", "post_solution_found",
    "target_legality", "logical_equivalence", "measurement_mapping",
)
PROVENANCE = {
    "pipeline": {
        "repository": "https://github.com/Qiskit-Layout-Optimization/benchmarks",
        "upstream_commit": "609bbe3273abf1bd03638df52666e14b5b368f9f",
        "optimization_level": 3,
        "routing": "LightSABRE",
    },
    "glasgow_plugin": {
        "repository": "https://github.com/Qiskit-Layout-Optimization/plugins",
        "commit": "eeef61cef6e4d795316cfe5dbf987a104c8e17b9",
    },
    "glasgow_solver": {
        "repository": "https://github.com/Qiskit-Layout-Optimization/glasgow-subgraph-solver",
        "commit": "6f3e7e4e34ac5ddec867aeec1c9e52aeb19f9b1c",
    },
    "platform": "macOS arm64, CPython 3.14.6",
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def case_key(case: dict) -> tuple:
    spec = case["circuit_spec"]
    profile = spec.get("profile") or {}
    return (
        spec["family"], spec["size"], spec.get("circuit_id") or profile.get("profile_id") or "",
        spec.get("seed"), case["mode"], case["compiler_seed"], profile.get("topology"),
    )


def solver_metrics(case: dict) -> tuple:
    circuit = case.get("final_metrics") or {}
    checks = case.get("validation") or {}
    seconds = case.get("compile_wall_seconds")
    return (
        case["status"], case.get("routing_swap_delta", case.get("maximum_observed_swaps")),
        circuit.get("two_qubit_gates"), circuit.get("two_qubit_depth"), circuit.get("depth"),
        round(seconds, 6) if seconds is not None else None, case.get("initial_solution_found"),
        case.get("post_solution_found"), checks.get("target_legality"),
        checks.get("logical_equivalence"), checks.get("measurement_mapping"),
    )


def classify(vf2: tuple, glasgow: tuple) -> str:
    if vf2[0] != "completed" or glasgow[0] != "completed":
        return "incomplete"
    v, g = vf2[1:5], glasgow[1:5]
    if any(value is None for value in (*v, *g)):
        raise ValueError("Completed case is missing structural metrics")
    if v == g:
        return "tie"
    if v[:3] == g[:3]:
        return "glasgow_depth_only" if g[-1] < v[-1] else "vf2_depth_only"
    if all(left <= right for left, right in zip(g, v)):
        return "glasgow_structural_win"
    if all(left <= right for left, right in zip(v, g)):
        return "vf2_structural_win"
    return "mixed_tradeoff"


def export_run(run_dir: Path) -> dict:
    manifest = load(run_dir / "manifest.json")
    completion = load(run_dir / "RUN_COMPLETE.json")
    findings = load(run_dir / "findings.json")
    config = manifest["config"]
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)
    seen = set()
    statuses: Counter = Counter()
    checks: Counter = Counter()
    qiskit_versions = set()

    for path in sorted((run_dir / "cases").glob("*.json")):
        case = load(path)
        case_id = case["case_id"]
        pair = groups[case_key(case)]
        algorithm = case["algorithm"]
        if algorithm not in SOLVERS or algorithm in pair or case_id in seen:
            raise ValueError(f"Unexpected or duplicate checkpoint {path.name}")
        pair[algorithm] = case
        seen.add(case_id)
        statuses[case["status"]] += 1
        if case.get("qiskit_version"):
            qiskit_versions.add(case["qiskit_version"])
        if case.get("validation"):
            checks[case["validation"]["status"]] += 1

    if statuses != completion["status_counts"] or seen != {case["case_id"] for case in manifest["cases"]}:
        raise ValueError(f"Checkpoint set does not match the run metadata in {run_dir.name}")
    if completion["simulations_run"] or completion["hardware_jobs_submitted"]:
        raise ValueError(f"Expected a compile-only run in {run_dir.name}")

    rows = []
    outcomes: Counter = Counter()
    for key, pair in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0], item[0][2], item[0][4])):
        if set(pair) != set(SOLVERS):
            raise ValueError(f"Expected exactly two solver checkpoints for {key}")
        vf2, glasgow = (solver_metrics(pair[algorithm]) for algorithm in SOLVERS)
        outcome = classify(vf2, glasgow)
        outcomes[outcome] += 1
        source = pair["vf2"].get("source_metrics") or pair["glasgow"].get("source_metrics") or {}
        hashes = {case["source_qpy_sha256"] for case in pair.values() if case.get("source_qpy_sha256")}
        if len(hashes) > 1:
            raise ValueError(f"Compared different source circuits for {key}")
        rows.append((*key, next(iter(hashes), None), source.get("depth"), source.get("two_qubit_depth"), vf2, glasgow, outcome))

    if outcomes != findings["structural_outcomes"] or len(rows) != findings["comparison_count"]:
        raise ValueError(f"Regenerated metrics disagree with the saved analysis in {run_dir.name}")

    target = {"type": "synthetic_heavy_hex", "distance": config["synthetic_heavy_hex"], "clifford_basis": bool(config.get("clifford_target")), "generation_seed": 2026} if "synthetic_heavy_hex" in config else {
        "type": "saved_backend_target", "backend": "ibm_rensselaer", "snapshot_sha256": config["target_snapshot_sha256"],
    }
    source_selection: dict = {"families": config["families"], "widths": config["sizes"]}
    if config.get("team_suite"):
        source_selection["upstream_suite"] = config["team_suite"]
    if config.get("dataset_profiles_sha256"):
        source_selection = {"dataset": "mendeley", "inventory_sha256": config["dataset_profiles_sha256"]}
    elif config.get("circuit_specs"):
        source_selection = {"explicit": [{key: spec[key] for key in ("family", "size", "seed")} for spec in config["circuit_specs"]]}

    return {
        "run_id": run_dir.name,
        "completed_utc": completion["completed_utc"],
        "qiskit_versions": sorted(qiskit_versions),
        "upstream_benchmark_file_sha256": config["team_benchmark_sha256"],
        "source_selection": source_selection,
        "target": target,
        "case_timeout_seconds": config["case_timeout_seconds"],
        "workers": config["workers"],
        "circuit_seed": config["circuit_seed"],
        "compiler_seed": config["compiler_seed"],
        "layout_modes": config["modes"],
        "validation_enabled": bool(config.get("validate_compilation")),
        "status_counts": dict(statuses),
        "check_status_counts": dict(checks),
        "structural_outcomes": dict(outcomes),
        "pairs": rows,
    }


def export_qcec(results_dir: Path) -> list[dict]:
    checks = []
    for filename, method, deadline in (("alternating-15s.json", "alternating", 15), ("zx-25s.json", "zx", 25)):
        for row in load(results_dir / "pauli-qcec" / filename):
            fields = ("family", "algorithm", "mutated", "input_depth", "logical_output_width", "source_qpy_sha256", "verdict")
            checks.append({**{field: row[field] for field in fields}, "method": method, "process_timeout_seconds": deadline})
    return checks


def export(results_dir: Path, output: Path) -> None:
    runs = [export_run(results_dir / name) for name in RUNS]
    inventory_path = results_dir / "mendeley-inventory.json"
    inventory = load(inventory_path)
    inventory_sha256 = hashlib.sha256(inventory_path.read_bytes()).hexdigest()
    mendeley = next(run for run in runs if run["run_id"] == "team-mendeley")
    if inventory_sha256 != mendeley["source_selection"]["inventory_sha256"]:
        raise ValueError("Mendeley inventory does not match the benchmark")
    payload = {
        "schema": "routing-benchmark-published-results-v1",
        "provenance": PROVENANCE,
        "scope": "Compile-only archived results for pinned inputs and targets",
        "metric_notes": {
            "initial": "Compare initial placement methods with VF2 post-layout fixed.",
            "post": "Compare post-layout methods with VF2 initial placement fixed.",
            "routing_swaps": "Net SWAPs inserted by the routing stage, before native decomposition.",
            "compile_wall_seconds": "Observed compilation time on the benchmark host. Treat concurrent timings as descriptive.",
            "target_legality": "The native gates and their physical operands were accepted by the target.",
            "logical_equivalence": "Separate check of the ideal logical channel, supported for Clifford circuits and small matrix cases. A null value means validation was disabled or the case did not finish.",
            "structural_outcome": "A structural win requires improvement in SWAP count, final two-qubit gate count, or final two-qubit depth, without worsening any tracked structural metric. Total depth is classified separately.",
        },
        "pair_columns": PAIR_COLUMNS,
        "solver_columns": SOLVER_COLUMNS,
        "mendeley": {
            **{key: inventory[key] for key in ("dataset_doi", "examples_per_stratum", "layering", "representation", "row_count", "seed", "topology_basis")},
            "selected_profile_count": len(inventory["representatives"]),
        },
        "qcec": {
            "version": "3.12.0",
            "scope": "Optional 200-qubit Pauli Two Design checks using synthetic heavy-hex distance 11 and compiler seed 42.",
            "interpretation": "The injected X is a negative control. Rewriting and deadline limits left the unmodified circuits at 50 and 200 repetitions inconclusive.",
            "checks": export_qcec(results_dir),
        },
        "runs": runs,
    }
    # Keep one row per line so this data stays small and remains reviewable in Git.
    with output.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({key: value for key, value in payload.items() if key != "runs"}, indent=2)[:-2])
        stream.write(',\n  "runs": [\n')
        for index, run in enumerate(runs):
            if index:
                stream.write(",\n")
            metadata = json.dumps({key: value for key, value in run.items() if key != "pairs"}, indent=2)[:-2]
            stream.write("\n".join("    " + line for line in metadata.splitlines()))
            stream.write(',\n      "pairs": [\n')
            stream.write(",\n".join("        " + json.dumps(row, separators=(",", ":")) for row in run["pairs"]))
            stream.write("\n      ]\n    }")
        stream.write("\n  ]\n}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="Local directory containing the saved runs")
    parser.add_argument("output", type=Path, help="Path to the portable JSON archive")
    args = parser.parse_args()
    export(args.results_dir, args.output)


if __name__ == "__main__":
    main()
