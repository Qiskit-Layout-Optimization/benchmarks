from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from routing_benchmark.aggregate import _sign_test, aggregate
from routing_benchmark.checkpoints import atomic_write_json


def _case(run_dir: Path, mode, family, size, algorithm, seed, dead, nll, status="completed"):
    case = {
        "mode": mode, "algorithm": algorithm, "status": status, "compiler_seed": seed,
        "circuit_spec": {"family": family, "size": size, "seed": 2026},
        "source_qpy_sha256": f"{family}{size}",
    }
    if status == "completed":
        case.update({
            "error_metrics": {"dead_operation_count": dead, "nll_excluding_dead": nll},
            "final_metrics": {"two_qubit_gates": 10},
            "compile_wall_seconds": 2.0 if algorithm == "vf2" else 3.0,
        })
    atomic_write_json(run_dir / "cases" / f"{mode}-{family}-{size}-{algorithm}.json", case)


def _run(root: Path, seed: int, rows) -> Path:
    run_dir = root / f"seed{seed}"
    atomic_write_json(run_dir / "manifest.json", {"config": {"synthetic_heavy_hex": 3}})
    for row in rows:
        _case(run_dir, *row[:4], seed, *row[4:])
    return run_dir


class AggregateTests(unittest.TestCase):
    def test_pairs_by_seed_and_scores_dead_hardware_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [
                # ring: glasgow better in both seeds; star: dead hardware decides against glasgow
                # even though its live NLL is lower; tree: tie then incomplete.
                _run(root, 42, [
                    ("post", "ring", 20, "vf2", 0, 1.0), ("post", "ring", 20, "glasgow", 0, 0.8),
                    ("post", "star", 20, "vf2", 0, 1.0), ("post", "star", 20, "glasgow", 2, 0.5),
                    ("post", "tree", 40, "vf2", 0, 1.0), ("post", "tree", 40, "glasgow", 0, 1.0),
                ]),
                _run(root, 43, [
                    ("post", "ring", 20, "vf2", 0, 1.0), ("post", "ring", 20, "glasgow", 0, 0.9),
                    ("post", "star", 20, "vf2", 0, 1.0), ("post", "star", 20, "glasgow", 1, 0.5),
                    ("post", "tree", 40, "vf2", 0, 1.0), ("post", "tree", 40, "glasgow", None, None, "timeout"),
                ]),
            ]
            summary = aggregate(runs, root / "out")
            post = summary["targets"]["heavy-hex-3"]["post"]["glasgow"]

            self.assertEqual(post["seeds"], [42, 43])
            self.assertEqual((post["circuits_better"], post["circuits_tied"], post["circuits_worse"]), (1, 1, 1))
            self.assertEqual((post["pairs_better"], post["pairs_tied"], post["pairs_worse"]), (2, 1, 2))
            self.assertEqual(post["pairs_incomplete"], 1)
            self.assertEqual(post["seed_consistency"], 1.0)
            self.assertAlmostEqual(post["median_compile_time_ratio"], 1.5)
            # Relative NLL is only compared when dead counts match: ring -15%, tree 0%.
            self.assertAlmostEqual(post["median_relative_nll_change"], -0.075)
            self.assertAlmostEqual(post["mean_relative_nll_change"], -0.075)
            self.assertAlmostEqual(post["median_relative_nll_change_when_changed"], -0.15)
            self.assertEqual(post["circuits_changed"], 1)
            self.assertEqual(set(post["by_size"]), {"<=30", "31-60"})

            with (root / "out" / "circuits.csv").open() as stream:
                rows = {row["circuit"]: row for row in csv.DictReader(stream)}
            self.assertEqual(rows["star:20"]["worse_seeds"], "2")
            self.assertEqual(rows["tree:40"]["incomplete_seeds"], "1")

    def test_same_seed_twice_for_one_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = _run(root, 42, [("post", "ring", 20, "vf2", 0, 1.0)])
            second = root / "again"
            atomic_write_json(second / "manifest.json", {"config": {"synthetic_heavy_hex": 3}})
            _case(second, "post", "ring", 20, "vf2", 42, 0, 1.0)
            with self.assertRaises(ValueError):
                aggregate([first, second], root / "out")

    def test_sign_test(self):
        self.assertIsNone(_sign_test(0, 0))
        self.assertAlmostEqual(_sign_test(5, 0), 0.0625)
        self.assertEqual(_sign_test(3, 3), 1.0)


if __name__ == "__main__":
    unittest.main()
