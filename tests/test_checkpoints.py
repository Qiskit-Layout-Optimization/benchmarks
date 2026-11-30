from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from routing_benchmark.checkpoints import atomic_write_json, read_json, stable_hash


class CheckpointTests(unittest.TestCase):
    def test_atomic_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            value = {"status": "completed", "metrics": {"swaps": 4}}
            atomic_write_json(path, value)
            self.assertEqual(read_json(path), value)
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_stable_hash_ignores_mapping_order(self):
        self.assertEqual(stable_hash({"a": 1, "b": 2}), stable_hash({"b": 2, "a": 1}))


if __name__ == "__main__":
    unittest.main()
