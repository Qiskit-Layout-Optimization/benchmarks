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


if __name__ == "__main__":
    unittest.main()
