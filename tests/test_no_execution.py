from __future__ import annotations

import unittest
from pathlib import Path


class NoExecutionTests(unittest.TestCase):
    def test_benchmark_has_no_runtime_or_simulator_execution(self):
        package = Path(__file__).resolve().parents[1] / "routing_benchmark"
        text = "\n".join(path.read_text() for path in package.glob("*.py"))
        self.assertNotIn("SamplerV2", text)
        self.assertNotIn("EstimatorV2", text)
        self.assertNotIn("sampler.run", text)
        self.assertNotIn("simulator.run", text)


if __name__ == "__main__":
    unittest.main()
