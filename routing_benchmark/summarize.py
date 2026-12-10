"""Rebuild compact CSV and run summaries from immutable case checkpoints."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .checkpoints import read_json


SUMMARY_COLUMNS = (
    "case_id",
    "status",
    "mode",
    "algorithm",
    "family",
    "size",
    "circuit_id",
    "source_topology",
    "initial_method",
    "post_method",
    "routing_method",
    "routing_stage_seconds",
    "pre_routing_depth",
    "routed_depth",
    "routed_two_qubit_gates",
    "initial_solution_found",
    "routing_executed",
    "maximum_observed_swaps",
    "routing_swap_delta",
    "post_pass_executed",
    "post_solution_found",
    "compile_wall_seconds",
    "source_unique_edges",
    "source_maximum_degree",
    "final_depth",
    "final_two_qubit_depth",
    "final_two_qubit_gates",
    "nll",
    "estimated_fidelity",
    "nll_with_idle",
    "estimated_fidelity_with_idle",
    "target_legality",
    "logical_equivalence",
    "equivalence_method",
    "error",
)


def row_from_result(result: dict) -> dict:
    spec = result.get("circuit_spec") or {}
    graph = result.get("interaction_graph") or {}
    final = result.get("final_metrics") or {}
    validation = result.get("validation") or {}
    routed = result.get("routed_snapshot") or {}
    pre_routing = result.get("pre_routing_snapshot") or {}
    return {
        "case_id": result.get("case_id"),
        "status": result.get("status"),
        "mode": result.get("mode"),
        "algorithm": result.get("algorithm"),
        "family": spec.get("family"),
        "size": spec.get("size"),
        "circuit_id": spec.get("circuit_id") or (spec.get("profile") or {}).get("profile_id"),
        "source_topology": (spec.get("profile") or {}).get("topology"),
        "initial_method": result.get("initial_method"),
        "post_method": result.get("post_method"),
        "routing_method": result.get("algorithm") if result.get("mode") == "routing" else None,
        "routing_stage_seconds": result.get("routing_stage_seconds"),
        "pre_routing_depth": pre_routing.get("depth"),
        "routed_depth": routed.get("depth"),
        "routed_two_qubit_gates": routed.get("two_qubit_gates"),
        "initial_solution_found": result.get("initial_solution_found"),
        "routing_executed": result.get("routing_executed"),
        "maximum_observed_swaps": result.get("maximum_observed_swaps"),
        "routing_swap_delta": result.get("routing_swap_delta"),
        "post_pass_executed": result.get("post_pass_executed"),
        "post_solution_found": result.get("post_solution_found"),
        "compile_wall_seconds": result.get("compile_wall_seconds"),
        "source_unique_edges": graph.get("unique_interaction_edges"),
        "source_maximum_degree": graph.get("maximum_degree"),
        "final_depth": final.get("depth"),
        "final_two_qubit_depth": final.get("two_qubit_depth"),
        "final_two_qubit_gates": final.get("two_qubit_gates"),
        "nll": (result.get("error_metrics") or {}).get("nll"),
        "estimated_fidelity": (result.get("error_metrics") or {}).get("estimated_fidelity"),
        "nll_with_idle": (result.get("error_metrics") or {}).get("nll_with_idle"),
        "estimated_fidelity_with_idle": (result.get("error_metrics") or {}).get("estimated_fidelity_with_idle"),
        "target_legality": validation.get("target_legality"),
        "logical_equivalence": validation.get("logical_equivalence"),
        "equivalence_method": validation.get("equivalence_method"),
        "error": result.get("error") or (validation.get("detail") if result.get("status") == "invalid" else None),
    }


def rebuild_summary(run_dir: Path) -> dict:
    results = [read_json(path) for path in sorted((run_dir / "cases").glob("*.json"))]
    rows = [row_from_result(result) for result in results]
    with (run_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "total_case_checkpoints": len(results),
        "status_counts": dict(Counter(result.get("status", "unknown") for result in results)),
    }
