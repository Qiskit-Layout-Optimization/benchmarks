from __future__ import annotations

import unittest
from pathlib import Path

from routing_benchmark.team_benchmark import load_team_benchmark


BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark_vf2_glasgow_ibm.py"


class TeamBenchmarkTests(unittest.TestCase):
    """Configuration handling of the team benchmark. No layout plugin is needed."""

    @classmethod
    def setUpClass(cls):
        cls.team = load_team_benchmark(BENCHMARK)

    def test_every_configuration_round_trips(self):
        team = self.team
        for configuration in team.CONFIGS + team.VF3_CONFIGS + team.VF3_STANDARD_CONFIGS:
            with self.subTest(configuration=configuration):
                layout_solver, post_solver = team.configuration_solvers(configuration)
                self.assertIn(layout_solver, team.LAYOUT_PASS)
                self.assertIn(post_solver, team.POST_LAYOUT_PASS)
                self.assertEqual(f"{layout_solver}_{post_solver}", configuration)

    def test_solver_names_with_underscores(self):
        solvers = self.team.configuration_solvers
        self.assertEqual(solvers("vf3_vf2"), ("vf3", "vf2"))
        self.assertEqual(solvers("vf3_standard_vf2"), ("vf3_standard", "vf2"))
        self.assertEqual(solvers("vf2_vf3_standard"), ("vf2", "vf3_standard"))
        self.assertEqual(
            solvers("vf3_standard_vf3_standard"), ("vf3_standard", "vf3_standard")
        )

    def test_unknown_configurations_are_rejected(self):
        for configuration in ("vf3_unknown", "vf3_standard", "vf2"):
            with self.subTest(configuration=configuration):
                with self.assertRaises(ValueError):
                    self.team.configuration_solvers(configuration)

    def test_stop_reason_bridge_accepts_vf3_standard(self):
        bridge_type = self.team.LayoutStopReasonBridge
        for direction, source, destination in (
            ("vf3_standard_to_vf2", "vf3_standard", "vf2"),
            ("vf2_to_vf3_standard", "vf2", "vf3_standard"),
        ):
            with self.subTest(direction=direction):
                bridge = bridge_type(direction)
                self.assertEqual((bridge.source, bridge.destination), (source, destination))
        with self.assertRaises(ValueError):
            bridge_type("glasgow_to_vf3_standard")


if __name__ == "__main__":
    unittest.main()
