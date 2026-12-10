from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from routing_benchmark.target_snapshot import load_target_snapshot, undirected_target_edges

REPO = Path(__file__).resolve().parents[1]


def _entry(qargs, error, duration=1e-8):
    return {"qargs": qargs, "error": error, "duration": duration}


SNAPSHOT = {
    "backend": "fake_square",
    "captured_utc": "2026-01-01T00:00:00+00:00",
    "target": {
        "num_qubits": 4,
        "dt": 4e-9,
        "coupling_edges": [],
        "operation_names": ["cz", "if_else", "measure", "rz", "sx", "x", "xslow"],
        "operations": {
            "cz": [_entry([0, 1], 0.01), _entry([1, 0], 0.01), _entry([1, 2], 1.0),
                   _entry([2, 1], 1.0), _entry([2, 3], 0.02), _entry([3, 2], 0.02)],
            "if_else": [{"qargs": None, "error": None, "duration": None}],
            "measure": [_entry([q], 0.01) for q in range(4)],
            "rz": [_entry([q], 0.0, 0.0) for q in range(4)],
            "sx": [_entry([q], 1.0 if q == 3 else 1e-4) for q in range(4)],
            "x": [_entry([q], 1e-4) for q in range(4)],
            "xslow": [_entry([q], 1e-4) for q in range(4)],
        },
    },
}


class JsonTargetSnapshotTests(unittest.TestCase):
    def test_qubit_properties_round_trip(self):
        from routing_benchmark.target_snapshot import snapshot_qubit_properties, target_from_json_snapshot

        coherence = [{"t1": 1e-4 + q * 1e-6, "t2": 8e-5, "frequency": 5e9} for q in range(4)]
        target = target_from_json_snapshot({**SNAPSHOT["target"], "qubit_properties": coherence})
        self.assertAlmostEqual(target.qubit_properties[2].t1, 1.02e-4)
        self.assertEqual(snapshot_qubit_properties(target), coherence)
        self.assertIsNone(target_from_json_snapshot(SNAPSHOT["target"]).qubit_properties)

    def test_rebuilds_standard_operations_with_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            path.write_text(json.dumps(SNAPSHOT))
            target, metadata = load_target_snapshot(path)

        self.assertEqual(target.num_qubits, 4)
        self.assertEqual(set(target.operation_names), {"cz", "measure", "rz", "sx", "x"})
        self.assertEqual(undirected_target_edges(target), [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(target["cz"][(1, 2)].error, 1.0)
        self.assertEqual(target["sx"][(3,)].error, 1.0)
        self.assertEqual(target.dt, 4e-9)
        self.assertEqual(metadata["backend_name"], "fake_square")
        self.assertEqual(len(metadata["snapshot_sha256"]), 64)

    def test_bundled_rensselaer_snapshot_is_a_10x12_square_lattice(self):
        target, metadata = load_target_snapshot(REPO / "targets" / "ibm_rensselaer-20261123.json")
        edges = undirected_target_edges(target)
        self.assertEqual(metadata["backend_name"], "ibm_rensselaer")
        self.assertEqual(target.num_qubits, 120)
        self.assertEqual(len(edges), 218)
        # Qubits are numbered row-major, ten per row: every coupler joins grid neighbours.
        self.assertTrue(all(abs(a // 10 - b // 10) + abs(a % 10 - b % 10) == 1 for a, b in edges))


if __name__ == "__main__":
    unittest.main()
