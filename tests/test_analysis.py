from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from routing_benchmark.analyze import compare
from routing_benchmark.checkpoints import atomic_write_json


class ComparisonTests(unittest.TestCase):
    def test_router_comparison_uses_manifest_baseline_and_checks_input_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            atomic_write_json(run_dir / "manifest.json", {
                "config": {"modes": ["routing"], "algorithms": ["sabre", "basic", "lookahead"]},
            })
            for algorithm, swaps, source_hash in (("sabre", 4, "a"), ("basic", 8, "a"), ("lookahead", 2, "b")):
                atomic_write_json(run_dir / "cases" / f"{algorithm}.json", {
                    "mode": "routing", "algorithm": algorithm, "status": "completed", "compiler_seed": 42,
                    "circuit_spec": {"family": "star", "size": 8}, "source_qpy_sha256": source_hash,
                    "routing_initial_layout": list(range(8)), "target": {"synthetic_heavy_hex": 3},
                    "routing_swap_delta": swaps,
                    "final_metrics": {"two_qubit_gates": 4, "two_qubit_depth": 4, "depth": 8},
                })

            findings = compare(run_dir)
            self.assertEqual(findings["baseline_method"], "sabre")
            self.assertEqual(findings["structural_outcomes"], {"baseline_structural_win": 1, "input_mismatch": 1})
            self.assertFalse((run_dir / "comparisons.csv").exists())

    def test_dataset_rows_with_same_width_are_paired_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for profile_id in ("athens-row000001", "athens-row000002"):
                for algorithm in ("vf2", "glasgow"):
                    failed = profile_id.endswith("2") and algorithm == "glasgow"
                    atomic_write_json(
                        run_dir / "cases" / f"{profile_id}-{algorithm}.json",
                        {
                            "mode": "initial",
                            "algorithm": algorithm,
                            "status": "timeout" if failed else "completed",
                            "compiler_seed": 42,
                            "circuit_spec": {
                                "family": "mendeley_proxy",
                                "size": 3,
                                "profile": {"profile_id": profile_id, "topology": "path"},
                            },
                            "routing_swap_delta": None if failed else 0,
                            "maximum_observed_swaps": 2 if algorithm == "vf2" else 1,
                            "source_metrics": {} if failed else {"depth": 6, "two_qubit_depth": 3},
                            "final_metrics": {"two_qubit_gates": 4, "two_qubit_depth": 4, "depth": 8},
                        },
                    )

            findings = compare(run_dir)
            self.assertEqual(findings["comparison_count"], 2)
            self.assertEqual(findings["structural_outcomes"], {"tie": 1, "incomplete": 1})
            with (run_dir / "comparisons.csv").open(newline="") as stream:
                first, second = csv.DictReader(stream)
            self.assertEqual(first["circuit_id"], "athens-row000001")
            self.assertEqual(first["source_topology"], "path")
            self.assertEqual(first["input_depth"], "6")
            self.assertEqual(second["glasgow_status"], "timeout")
            self.assertEqual(second["input_two_qubit_depth"], "3")

    def test_invalid_compilation_is_excluded_even_when_gate_counts_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for algorithm, status, check in (("vf2", "completed", "passed"), ("glasgow", "invalid", "failed")):
                atomic_write_json(
                    run_dir / "cases" / f"{algorithm}.json",
                    {
                        "mode": "initial",
                        "algorithm": algorithm,
                        "status": status,
                        "compiler_seed": 42,
                        "circuit_spec": {"family": "ring", "size": 128},
                        "routing_swap_delta": 0,
                        "final_metrics": {"two_qubit_gates": 4, "two_qubit_depth": 4, "depth": 8},
                        "validation": {"target_legality": "passed", "logical_equivalence": check},
                    },
                )

            self.assertEqual(compare(run_dir)["structural_outcomes"], {"incomplete": 1})
            with (run_dir / "comparisons.csv").open(newline="") as stream:
                (row,) = csv.DictReader(stream)
            self.assertEqual(row["glasgow_logical_equivalence"], "failed")

    def test_each_candidate_solver_is_compared_with_vf2(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for algorithm, swaps in (("vf2", 4), ("glasgow", 4), ("vf3", 2)):
                atomic_write_json(
                    run_dir / "cases" / f"{algorithm}.json",
                    {
                        "mode": "post",
                        "algorithm": algorithm,
                        "status": "completed",
                        "compiler_seed": 42,
                        "circuit_spec": {"family": "ring", "size": 16},
                        "routing_swap_delta": swaps,
                        "final_metrics": {"two_qubit_gates": 4, "two_qubit_depth": 4, "depth": 8},
                    },
                )

            findings = compare(run_dir)
            self.assertEqual(findings["structural_outcomes"], {"tie": 1})
            vf3 = findings["candidates"]["vf3"]
            self.assertEqual(vf3["structural_outcomes"], {"vf3_structural_win": 1})
            self.assertEqual(len(vf3["vf3_structural_wins"]), 1)
            with (run_dir / "comparisons_vf3.csv").open(newline="") as stream:
                (row,) = csv.DictReader(stream)
            self.assertEqual(row["swap_delta_vf3_minus_vf2"], "-2")
            with (run_dir / "comparisons.csv").open(newline="") as stream:
                (row,) = csv.DictReader(stream)
            self.assertNotIn("vf3_status", row)

    def test_vf3_only_run_writes_no_glasgow_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for algorithm in ("vf2", "vf3"):
                atomic_write_json(
                    run_dir / "cases" / f"{algorithm}.json",
                    {
                        "mode": "initial", "algorithm": algorithm, "status": "completed",
                        "compiler_seed": 42, "circuit_spec": {"family": "ring", "size": 16},
                        "routing_swap_delta": 0,
                        "final_metrics": {"two_qubit_gates": 4, "two_qubit_depth": 4, "depth": 8},
                    },
                )

            findings = compare(run_dir)
            self.assertEqual(list(findings), ["candidates"])
            self.assertFalse((run_dir / "comparisons.csv").exists())
            self.assertEqual(findings["candidates"]["vf3"]["structural_outcomes"], {"tie": 1})

    def test_nll_is_compared_separately_from_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for algorithm, nll in (("vf2", 0.5), ("vf3", 0.4)):
                atomic_write_json(
                    run_dir / "cases" / f"{algorithm}.json",
                    {
                        "mode": "post", "algorithm": algorithm, "status": "completed",
                        "compiler_seed": 42, "circuit_spec": {"family": "ring", "size": 16},
                        "routing_swap_delta": 3,
                        "final_metrics": {"two_qubit_gates": 4, "two_qubit_depth": 4, "depth": 8},
                        "error_metrics": {"nll": nll},
                    },
                )

            vf3 = compare(run_dir)["candidates"]["vf3"]
            self.assertEqual(vf3["structural_outcomes"], {"tie": 1})
            self.assertEqual(vf3["nll_outcomes"], {"vf3_lower_nll": 1})
            with (run_dir / "comparisons_vf3.csv").open(newline="") as stream:
                (row,) = csv.DictReader(stream)
            self.assertAlmostEqual(float(row["nll_delta_vf3_minus_vf2"]), -0.1)
