"""Compare layout-solver or routing-method cases and rank structural differences."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .checkpoints import atomic_write_json, read_json


FIELDS = (
    "mode",
    "family",
    "size",
    "circuit_id",
    "source_topology",
    "input_depth",
    "input_two_qubit_depth",
    "vf2_status",
    "glasgow_status",
    "vf2_target_legality",
    "glasgow_target_legality",
    "vf2_logical_equivalence",
    "glasgow_logical_equivalence",
    "vf2_initial_solution",
    "glasgow_initial_solution",
    "vf2_post_solution",
    "glasgow_post_solution",
    "vf2_swaps",
    "glasgow_swaps",
    "swap_delta_glasgow_minus_vf2",
    "vf2_two_qubit_gates",
    "glasgow_two_qubit_gates",
    "two_qubit_gate_delta_glasgow_minus_vf2",
    "vf2_two_qubit_depth",
    "glasgow_two_qubit_depth",
    "two_qubit_depth_delta_glasgow_minus_vf2",
    "vf2_depth",
    "glasgow_depth",
    "depth_delta_glasgow_minus_vf2",
    "vf2_compile_seconds",
    "glasgow_compile_seconds",
    "structural_outcome",
)


def _number(result: dict, group: str, key: str):
    value = (result.get(group) or {}).get(key)
    return value if isinstance(value, (int, float)) else None


def _delta(left, right):
    return None if left is None or right is None else left - right


def _outcome(vf2_values: tuple, glasgow_values: tuple) -> str:
    if any(value is None for value in (*vf2_values, *glasgow_values)):
        return "incomplete"
    if glasgow_values == vf2_values:
        return "tie"
    if glasgow_values[:3] == vf2_values[:3]:
        if glasgow_values[3] < vf2_values[3]:
            return "glasgow_depth_only"
        return "vf2_depth_only"
    glasgow_no_worse = all(g <= v for g, v in zip(glasgow_values, vf2_values))
    vf2_no_worse = all(v <= g for g, v in zip(glasgow_values, vf2_values))
    if glasgow_no_worse:
        return "glasgow_structural_win"
    if vf2_no_worse:
        return "vf2_structural_win"
    return "mixed_tradeoff"


def compare_routing(run_dir: Path, results: list[dict], methods: list[str]) -> dict:
    groups: dict[tuple, dict[str, dict]] = {}
    for result in results:
        spec = result["circuit_spec"]
        profile = spec.get("profile") or {}
        key = (
            spec["family"], spec["size"], spec.get("circuit_id") or profile.get("profile_id") or "",
            result["compiler_seed"],
        )
        groups.setdefault(key, {})[result["algorithm"]] = result

    def measurements(result):
        return (
            result.get("routing_swap_delta"),
            _number(result, "final_metrics", "two_qubit_gates"),
            _number(result, "final_metrics", "two_qubit_depth"),
            _number(result, "final_metrics", "depth"),
            result.get("routing_stage_seconds"),
        )

    metrics = ("swap_delta", "two_qubit_gates", "two_qubit_depth", "depth", "routing_seconds")
    fields = [
        "family", "size", "circuit_id", "compiler_seed", "input_depth",
        "baseline_method", "candidate_method", "baseline_status", "candidate_status",
        "baseline_target_legality", "candidate_target_legality",
        "baseline_logical_equivalence", "candidate_logical_equivalence",
    ]
    for metric in metrics:
        fields.extend((f"baseline_{metric}", f"candidate_{metric}", f"delta_{metric}"))
    fields.append("structural_outcome")
    rows = []
    for (family, size, circuit_id, seed), group in sorted(groups.items()):
        baseline = group.get(methods[0], {})
        for method in methods[1:]:
            candidate = group.get(method, {})
            before = measurements(baseline)
            after = measurements(candidate)
            outcome = "incomplete"
            if baseline.get("status") == candidate.get("status") == "completed":
                same_input = (
                    baseline["source_qpy_sha256"] == candidate["source_qpy_sha256"]
                    and baseline["routing_initial_layout"] == candidate["routing_initial_layout"]
                    and baseline["target"] == candidate["target"]
                )
                outcome = "input_mismatch"
                if same_input:
                    outcome = _outcome(before[:4], after[:4]).replace("vf2_", "baseline_").replace("glasgow_", "candidate_")

            source = baseline.get("source_metrics") or candidate.get("source_metrics") or {}
            row = {
                "family": family, "size": size, "circuit_id": circuit_id, "compiler_seed": seed,
                "input_depth": source.get("depth"), "baseline_method": methods[0], "candidate_method": method,
                "structural_outcome": outcome,
            }
            for label, result in (("baseline", baseline), ("candidate", candidate)):
                validation = result.get("validation") or {}
                row[f"{label}_status"] = result.get("status", "missing")
                row[f"{label}_target_legality"] = validation.get("target_legality")
                row[f"{label}_logical_equivalence"] = validation.get("logical_equivalence")
            for name, base, other in zip(metrics, before, after):
                row[f"baseline_{name}"] = base
                row[f"candidate_{name}"] = other
                row[f"delta_{name}"] = _delta(other, base)
            rows.append(row)

    with (run_dir / "routing_comparisons.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    findings = {
        "mode": "routing",
        "baseline_method": methods[0],
        "candidate_methods": methods[1:],
        "comparison_count": len(rows),
        "structural_outcomes": dict(Counter(row["structural_outcome"] for row in rows)),
        "note": (
            "Deltas are candidate minus baseline. The SWAP metric is the net change in explicit "
            "SWAP gates during the routing stage. A plugin can implement routing with other gates. "
            "Compare the final two-qubit count and depth in those cases. Routing time is not included "
            "in the structural outcome."
        ),
    }
    atomic_write_json(run_dir / "findings.json", findings)
    return findings


def compare(run_dir: Path) -> dict:
    results = [read_json(path) for path in sorted((run_dir / "cases").glob("*.json"))]
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        config = read_json(manifest_path)["config"]
        if config["modes"] == ["routing"]:
            return compare_routing(run_dir, results, config["algorithms"])

    grouped: dict[tuple, dict[str, dict]] = {}
    for result in results:
        if result.get("algorithm") not in {"vf2", "glasgow"}:
            continue
        spec = result.get("circuit_spec") or {}
        profile = spec.get("profile") or {}
        key = (
            result.get("mode"), spec.get("family"), spec.get("size"),
            spec.get("circuit_id") or profile.get("profile_id") or "",
            result.get("compiler_seed", -1),
        )
        grouped.setdefault(key, {})[result["algorithm"]] = result

    rows = []
    for (mode, family, size, circuit_id, _), pair in sorted(grouped.items()):
        vf2 = pair.get("vf2", {})
        glasgow = pair.get("glasgow", {})
        source = vf2.get("source_metrics") or glasgow.get("source_metrics") or {}
        vf2_swaps = vf2.get("routing_swap_delta", vf2.get("maximum_observed_swaps"))
        glasgow_swaps = glasgow.get("routing_swap_delta", glasgow.get("maximum_observed_swaps"))
        vf2_2q = _number(vf2, "final_metrics", "two_qubit_gates")
        glasgow_2q = _number(glasgow, "final_metrics", "two_qubit_gates")
        vf2_2qd = _number(vf2, "final_metrics", "two_qubit_depth")
        glasgow_2qd = _number(glasgow, "final_metrics", "two_qubit_depth")
        vf2_depth = _number(vf2, "final_metrics", "depth")
        glasgow_depth = _number(glasgow, "final_metrics", "depth")
        vf2_validation = vf2.get("validation") or {}
        glasgow_validation = glasgow.get("validation") or {}
        outcome = "incomplete"
        if vf2.get("status") == glasgow.get("status") == "completed":
            outcome = _outcome(
                (vf2_swaps, vf2_2q, vf2_2qd, vf2_depth),
                (glasgow_swaps, glasgow_2q, glasgow_2qd, glasgow_depth),
            )
        rows.append(
            {
                "mode": mode,
                "family": family,
                "size": size,
                "circuit_id": circuit_id,
                "source_topology": (next(iter(pair.values())).get("circuit_spec", {}).get("profile") or {}).get("topology"),
                "input_depth": source.get("depth"),
                "input_two_qubit_depth": source.get("two_qubit_depth"),
                "vf2_status": vf2.get("status", "missing"),
                "glasgow_status": glasgow.get("status", "missing"),
                "vf2_target_legality": vf2_validation.get("target_legality"),
                "glasgow_target_legality": glasgow_validation.get("target_legality"),
                "vf2_logical_equivalence": vf2_validation.get("logical_equivalence"),
                "glasgow_logical_equivalence": glasgow_validation.get("logical_equivalence"),
                "vf2_initial_solution": vf2.get("initial_solution_found"),
                "glasgow_initial_solution": glasgow.get("initial_solution_found"),
                "vf2_post_solution": vf2.get("post_solution_found"),
                "glasgow_post_solution": glasgow.get("post_solution_found"),
                "vf2_swaps": vf2_swaps,
                "glasgow_swaps": glasgow_swaps,
                "swap_delta_glasgow_minus_vf2": _delta(glasgow_swaps, vf2_swaps),
                "vf2_two_qubit_gates": vf2_2q,
                "glasgow_two_qubit_gates": glasgow_2q,
                "two_qubit_gate_delta_glasgow_minus_vf2": _delta(glasgow_2q, vf2_2q),
                "vf2_two_qubit_depth": vf2_2qd,
                "glasgow_two_qubit_depth": glasgow_2qd,
                "two_qubit_depth_delta_glasgow_minus_vf2": _delta(glasgow_2qd, vf2_2qd),
                "vf2_depth": vf2_depth,
                "glasgow_depth": glasgow_depth,
                "depth_delta_glasgow_minus_vf2": _delta(glasgow_depth, vf2_depth),
                "vf2_compile_seconds": vf2.get("compile_wall_seconds"),
                "glasgow_compile_seconds": glasgow.get("compile_wall_seconds"),
                "structural_outcome": outcome,
            }
        )

    with (run_dir / "comparisons.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    findings = {
        "comparison_count": len(rows),
        "structural_outcomes": dict(Counter(row["structural_outcome"] for row in rows)),
        "glasgow_structural_wins": [
            {"mode": row["mode"], "family": row["family"], "size": row["size"]}
            for row in rows
            if row["structural_outcome"] == "glasgow_structural_win"
        ],
        "vf2_structural_wins": [
            {"mode": row["mode"], "family": row["family"], "size": row["size"]}
            for row in rows
            if row["structural_outcome"] == "vf2_structural_win"
        ],
        "note": (
            "Negative Glasgow-minus-VF2 deltas favor Glasgow. A structural win requires "
            "a strict SWAP, two-qubit-count, or two-qubit-depth improvement with no metric "
            "regression. Depth-only changes are reported separately. Calibration scores are excluded."
        ),
    }
    atomic_write_json(run_dir / "findings.json", findings)
    return findings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    findings = compare(args.run_dir.resolve())
    print(json.dumps(findings, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
