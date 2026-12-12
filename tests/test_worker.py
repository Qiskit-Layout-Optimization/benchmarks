from __future__ import annotations

import pickle
import tempfile
import unittest
from inspect import signature
from pathlib import Path

from qiskit import transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from routing_benchmark.worker import run_case


class WorkerTests(unittest.TestCase):
    def test_vf2_compile_only_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "target.pkl"
            coupling_map = CouplingMap.from_heavy_hex(3)
            backend = GenericBackendV2(
                num_qubits=coupling_map.size(),
                coupling_map=coupling_map,
                seed=123,
            )
            with snapshot.open("wb") as stream:
                pickle.dump(backend.target, stream, protocol=5)
            case = {
                "case_id": "vf2-ring-smoke",
                "mode": "initial",
                "algorithm": "vf2",
                "circuit_spec": {"family": "ring", "size": 10, "seed": 7},
                "compiler_seed": 42,
                "target_snapshot": str(snapshot),
            }
            if "initial_layout_search_method" not in signature(transpile).parameters:
                root = Path(__file__).resolve().parents[1]
                script = root / "benchmark_vf2_glasgow_ibm.py"
                if not script.is_file():
                    script = root / "team_repos" / "benchmarks" / script.name
                case["team_benchmark"] = str(script)
            result = run_case(case)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["hardware_jobs_submitted"], 0)
            self.assertEqual(result["simulations_run"], 0)
            self.assertTrue(result["initial_pass_executed"])

    def test_stock_router_stage_on_shared_layout(self):
        source_hashes = set()
        for router, expected_pass in (("sabre", "SabreSwap"), ("basic", "BasicSwap"), ("lookahead", "LookaheadSwap")):
            with self.subTest(router=router):
                result = run_case({
                    "case_id": f"router-{router}", "mode": "routing", "algorithm": router,
                    "circuit_spec": {"family": "star", "size": 8, "seed": 7},
                    "compiler_seed": 42, "synthetic_heavy_hex": 3, "validate_compilation": True,
                })
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["routing_initial_layout"], list(range(8)))
                self.assertNotIn("initial_pass_executed", result)
                self.assertIn(expected_pass, result["routing_stage_pass_trace"])
                self.assertGreater(result["routing_swap_delta"], 0)
                self.assertEqual(result["validation"]["logical_equivalence"], "passed")
                source_hashes.add(result["source_qpy_sha256"])
        self.assertEqual(len(source_hashes), 1)

    def test_vf3_is_not_silently_replaced(self):
        result = run_case(
            {
                "case_id": "vf3-unavailable",
                "mode": "initial",
                "algorithm": "vf3",
                "circuit_spec": {"family": "ring", "size": 10, "seed": 7},
                "compiler_seed": 42,
                "target_snapshot": "/unused/when-vf3-is-unavailable.pkl",
            }
        )
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("no VF3Layout", result["algorithm_availability"]["reason"])


    def _check_plugin_through_team_pipeline(self, algorithm, module, layout_pass, post_layout_pass, reason):
        from importlib.util import find_spec

        if find_spec(module) is None:
            self.skipTest(f"{module} plugin is not installed")
        script = Path(__file__).resolve().parents[1] / "benchmark_vf2_glasgow_ibm.py"
        for mode, expected_initial, expected_post in (
            ("initial", layout_pass, "VF2PostLayout"),
            ("post", "VF2Layout", post_layout_pass),
        ):
            with self.subTest(mode=mode):
                result = run_case({
                    "case_id": f"{algorithm}-{mode}", "mode": mode, "algorithm": algorithm,
                    "circuit_spec": {"family": "star", "size": 8, "seed": 7},
                    "compiler_seed": 42, "synthetic_heavy_hex": 3, "validate_compilation": True,
                    "team_benchmark": str(script),
                })
                self.assertEqual(result["status"], "completed", result.get("error"))
                self.assertEqual(result["algorithm_availability"]["reason"], reason)
                self.assertTrue(result["initial_pass_executed"])
                self.assertIn(expected_initial, result["pass_trace"])
                self.assertIn(expected_post, result["pass_trace"])
                self.assertTrue(result["post_events"])
                self.assertEqual(result["validation"]["target_legality"], "passed")
                self.assertGreater(result["error_metrics"]["nll"], 0.0)

    def test_vf3_plugin_through_team_pipeline(self):
        self._check_plugin_through_team_pipeline(
            "vf3", "vf3_module", "VF3Layout", "VF3PostLayout", "Team VF3 plugin"
        )

    def test_vf3_standard_plugin_through_team_pipeline(self):
        self._check_plugin_through_team_pipeline(
            "vf3_standard",
            "vf3_standard_module",
            "VF3StandardLayout",
            "VF3StandardPostLayout",
            "Team VF3 standard plugin",
        )

if __name__ == "__main__":
    unittest.main()
