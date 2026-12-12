"""Execute exactly one isolated compile-only benchmark case."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import resource
import time
import traceback
from enum import Enum
from pathlib import Path
from typing import Any

from qiskit import qpy, transpile
from qiskit.converters import dag_to_circuit
from qiskit.transpiler import AnalysisPass, PassManager, generate_preset_pass_manager
from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins

from . import SCHEMA_VERSION
from .algorithms import Availability, availability, selectors
from .checkpoints import atomic_write_json, read_json, sha256_file
from .circuits import CircuitSpec, build_circuit
from .metrics import circuit_metrics, error_metrics, interaction_graph_metrics
from .target_snapshot import load_target_snapshot, make_heavy_hex_target
from .team_benchmark import load_team_benchmark
from .third_party import THIRD_PARTY_WIDTHS, load_third_party


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return str(value)
    return str(value)


def _qpy_hash(circuit) -> str:
    stream = io.BytesIO()
    qpy.dump([circuit], stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _status_token(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).rsplit(".", 1)[-1]


def _layout_mapping(compiled, source) -> dict[str, int]:
    if compiled.layout is None or compiled.layout.initial_layout is None:
        return {}
    source_qubits = {qubit: index for index, qubit in enumerate(source.qubits)}
    output = {}
    for virtual, physical in compiled.layout.initial_layout.get_virtual_bits().items():
        if virtual in source_qubits:
            output[str(source_qubits[virtual])] = int(physical)
    return output


def _dag_metrics(dag) -> dict[str, Any]:
    return circuit_metrics(dag_to_circuit(dag))


class _RoutingBoundary(AnalysisPass):
    """Expose the staged pass manager's routing boundaries to its callback."""

    def __init__(self, before_routing: bool):
        super().__init__()
        self.before_routing = before_routing

    def run(self, dag):
        return None


def _run_routing_pipeline(source, target, method: str, seed: int):
    initial = list(range(source.num_qubits))
    pipeline = generate_preset_pass_manager(
        optimization_level=2,
        target=target,
        initial_layout=initial,
        routing_method=method,
        seed_transpiler=seed,
    )
    pipeline.pre_routing = (pipeline.pre_routing or PassManager()) + PassManager(
        [_RoutingBoundary(before_routing=True)]
    )
    pipeline.post_routing = PassManager([_RoutingBoundary(before_routing=False)]) + (
        pipeline.post_routing or PassManager()
    )
    elapsed = None
    started = None
    before = after = None
    trace = []
    stage_trace = []
    maximum_swaps = 0

    def callback(**kwargs):
        nonlocal started, elapsed, before, after, maximum_swaps
        pass_, dag = kwargs["pass_"], kwargs["dag"]
        swaps = int(dag.count_ops().get("swap", 0))
        maximum_swaps = max(maximum_swaps, swaps)
        if not isinstance(pass_, _RoutingBoundary):
            name = type(pass_).__name__
            trace.append(name)
            if started is not None and elapsed is None:
                stage_trace.append(name)
            return
        if pass_.before_routing:
            layout = kwargs["property_set"].get("layout")
            if layout is None or [layout[qubit] for qubit in source.qubits] != initial:
                raise RuntimeError("Routing methods must start from the same fixed initial layout")
            before = {**_dag_metrics(dag), "swap_gates": swaps}
            started = time.perf_counter()
        else:
            elapsed = time.perf_counter() - started
            after = {**_dag_metrics(dag), "swap_gates": swaps}

    compiled = pipeline.run(source, callback=callback, num_processes=1)
    if before is None or after is None:
        raise RuntimeError("The compiler did not expose both routing-stage boundaries")
    return compiled, {
        "routing_method": method,
        "routing_initial_layout": initial,
        "routing_stage_seconds": elapsed,
        "routing_stage_pass_trace": stage_trace,
        "pass_trace": trace,
        "pre_routing_snapshot": before,
        "routed_snapshot": after,
        "routing_swap_delta": after["swap_gates"] - before["swap_gates"],
        "maximum_observed_swaps": maximum_swaps,
    }


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    algorithm = case["algorithm"]
    compare_routing = case["mode"] == "routing"
    team_path = case.get("team_benchmark")
    if compare_routing:
        algorithm_status = Availability(
            algorithm, algorithm in list_stage_plugins("routing"), "Qiskit routing-stage plugin"
        )
    else:
        algorithm_status = availability(algorithm, team_plugin=bool(team_path))
    base = {
        "schema": SCHEMA_VERSION,
        "case_id": case["case_id"],
        "mode": case["mode"],
        "algorithm": algorithm,
        "circuit_spec": case["circuit_spec"],
        "compiler_seed": case["compiler_seed"],
        "algorithm_availability": algorithm_status.to_dict(),
    }
    if compare_routing:
        base["routing_method"] = algorithm
    if not algorithm_status.available:
        return {
            **base,
            "status": "unsupported",
            "elapsed_seconds": time.perf_counter() - started,
        }

    if distance := case.get("synthetic_heavy_hex"):
        clifford_target = case.get("clifford_target", False)
        target = make_heavy_hex_target(distance, clifford_basis=clifford_target)
        target_metadata = {
            "target_num_qubits": target.num_qubits,
            "synthetic_heavy_hex": distance,
            "clifford_target": clifford_target,
        }
    else:
        target, target_metadata = load_target_snapshot(Path(case["target_snapshot"]))
        expected_hash = case.get("target_snapshot_sha256")
        if expected_hash is not None and target_metadata["snapshot_sha256"] != expected_hash:
            raise ValueError("Saved compiler target changed after the manifest was created")
        target_metadata["origin_sha256"] = expected_hash

    spec = case["circuit_spec"]
    if profile := spec.get("profile"):
        from .mendeley import build_proxy

        source = build_proxy(profile)
    elif source_path := spec.get("qpy_path"):
        source_path = Path(source_path)
        if sha256_file(source_path) != spec["qpy_sha256"]:
            raise ValueError(f"Saved source changed: {source_path}")
        with source_path.open("rb") as stream:
            (source,) = qpy.load(stream)
    elif spec["family"] in THIRD_PARTY_WIDTHS:
        source = load_third_party(spec["family"], spec["size"])
    else:
        source = build_circuit(CircuitSpec(**spec), target)
    initial_method, post_method = (None, None) if compare_routing else selectors(case["mode"], algorithm)

    trace: dict[str, Any] = {
        "passes": [],
        "properties": {},
        "maximum_observed_swaps": 0,
        "routing_swap_delta": 0,
        "last_swaps": 0,
        "routed_snapshot": None,
        "post_events": [],
    }
    team = load_team_benchmark(Path(team_path)) if team_path and not compare_routing else None
    routing_metrics = None
    if team:
        team_callback, team_trace = team.make_callback()

    def callback(**kwargs):
        pass_ = kwargs.get("pass_")
        dag = kwargs.get("dag")
        property_set = kwargs.get("property_set")
        pass_name = type(pass_).__name__ if pass_ is not None else ""
        if team:
            team_callback(**kwargs)

        if pass_name.startswith(("VF2", "VF3", "Glasgow", "Sabre")):
            trace["passes"].append(pass_name)

        if dag is not None:
            swaps = int(dag.count_ops().get("swap", 0))
            trace["maximum_observed_swaps"] = max(
                trace["maximum_observed_swaps"], swaps
            )
            if pass_name.startswith(("SabreLayout", "SabreSwap")):
                trace["routing_swap_delta"] += swaps - trace["last_swaps"]
                snapshot = _dag_metrics(dag)
                snapshot["swap_gates"] = swaps
                trace["routed_snapshot"] = snapshot
            trace["last_swaps"] = swaps

        if property_set is not None:
            for key, value in property_set.items():
                key = str(key)
                if key.startswith(("VF2", "VF3", "Glasgow")):
                    trace["properties"][key] = _json_value(value)
            if pass_name in {"VF2PostLayout", "GlasgowPostLayout", "VF3PostLayout", "VF3StandardPostLayout"}:
                stop_reason = _status_token(property_set.get(f"{pass_name}_stop_reason"))
                # The plugin post-layout passes record ``<pass>_found``, not a stop reason.
                if team and pass_name in {"GlasgowPostLayout", "VF3PostLayout", "VF3StandardPostLayout"}:
                    stop_reason = team_trace["post_events"][-1]["status"]
                trace["post_events"].append({
                    "pass": pass_name,
                    "strict_direction": bool(getattr(pass_, "strict_direction", False)),
                    "stop_reason": stop_reason,
                })

    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    if compare_routing:
        compiled, routing_metrics = _run_routing_pipeline(source, target, algorithm, int(case["compiler_seed"]))
    elif team:
        configuration = f"{initial_method}_{post_method}"
        pipeline = team.build_pipeline(target, int(case["compiler_seed"]), configuration)
        compiled = pipeline.run(source, callback=callback, num_processes=1)
        team.validate_trace(configuration, team_trace)
    else:
        compiled = transpile(
            source,
            target=target,
            optimization_level=2,
            routing_method="sabre",
            seed_transpiler=int(case["compiler_seed"]),
            initial_layout_search_method=initial_method,
            post_layout_search_method=post_method,
            num_processes=1,
            callback=callback,
        )
    compile_wall = time.perf_counter() - wall_start
    compile_cpu = time.process_time() - cpu_start
    validation = None
    if case.get("validate_compilation"):
        from .validation import validate_compilation

        validation_start = time.perf_counter()
        validation = validate_compilation(source, compiled, target)
        validation["wall_seconds"] = time.perf_counter() - validation_start

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        **base,
        "status": "invalid" if validation and validation["status"] == "failed" else "completed",
        "validation": validation,
        "target": target_metadata,
        "qiskit_version": importlib.metadata.version("qiskit"),
        "pipeline": "stock_qiskit_routing" if compare_routing else ("team_benchmark" if team else "local_fork"),
        "source_qpy_sha256": _qpy_hash(source),
        "source_provenance": {
            key: value for key, value in (source.metadata or {}).items() if key.startswith("source_")
        },
        "source_metrics": circuit_metrics(source),
        "interaction_graph": interaction_graph_metrics(source),
        "compile_wall_seconds": compile_wall,
        "compile_cpu_seconds": compile_cpu,
        "peak_rss_raw": peak_rss,
        "selected_initial_mapping": _layout_mapping(compiled, source),
        "final_metrics": circuit_metrics(compiled),
        "error_metrics": error_metrics(compiled, target),
        "elapsed_seconds": time.perf_counter() - started,
        "hardware_jobs_submitted": 0,
        "simulations_run": 0,
    }
    if routing_metrics is not None:
        return {**result, **routing_metrics}

    initial_key = {
        "vf2": "VF2Layout_stop_reason",
        "glasgow": "GlasgowLayout_stop_reason",
        "vf3": "VF3Layout_stop_reason",
        "vf3_standard": "VF3StandardLayout_stop_reason",
    }[initial_method]
    post_key = {
        "vf2": "VF2PostLayout_stop_reason",
        "glasgow": "GlasgowPostLayout_stop_reason",
        "vf3": "VF3PostLayout_stop_reason",
        "vf3_standard": "VF3StandardPostLayout_stop_reason",
    }[post_method]
    expected_initial_pass = {
        "vf2": "VF2Layout",
        "glasgow": "GlasgowLayout",
        "vf3": "VF3Layout",
        "vf3_standard": "VF3StandardLayout",
    }[initial_method]
    expected_post_pass = {
        "vf2": "VF2PostLayout",
        "glasgow": "GlasgowPostLayout",
        "vf3": "VF3PostLayout",
        "vf3_standard": "VF3StandardPostLayout",
    }[post_method]
    post_events = [event for event in trace["post_events"] if event["pass"] == expected_post_pass]

    return {
        **result,
        "initial_method": initial_method,
        "post_method": post_method,
        "pass_trace": trace["passes"],
        "pass_properties": trace["properties"],
        "initial_pass_executed": expected_initial_pass in trace["passes"],
        "initial_stop_reason": trace["properties"].get(initial_key),
        "initial_solution_found": _status_token(
            trace["properties"].get(initial_key)
        )
        == "SOLUTION_FOUND",
        "routing_executed": any(
            name.startswith(("SabreLayout", "SabreSwap")) for name in trace["passes"]
        ),
        "maximum_observed_swaps": trace["maximum_observed_swaps"],
        "routing_swap_delta": trace["routing_swap_delta"],
        "routed_snapshot": trace["routed_snapshot"],
        "post_pass_executed": expected_post_pass in trace["passes"],
        "post_stop_reason": post_events[-1]["stop_reason"] if post_events else trace["properties"].get(post_key),
        "post_solution_found": any(event["stop_reason"] == "SOLUTION_FOUND" for event in post_events),
        "post_events": post_events,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_input", type=Path)
    parser.add_argument("case_output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case = read_json(args.case_input)
    try:
        result = run_case(case)
    except BaseException as error:  # Each isolated worker must checkpoint its failure.
        result = {
            "schema": SCHEMA_VERSION,
            "case_id": case.get("case_id"),
            "mode": case.get("mode"),
            "algorithm": case.get("algorithm"),
            "circuit_spec": case.get("circuit_spec"),
            "compiler_seed": case.get("compiler_seed"),
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "hardware_jobs_submitted": 0,
            "simulations_run": 0,
        }
    atomic_write_json(args.case_output, result)


if __name__ == "__main__":
    main()
