import csv
import io
import tempfile
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from qiskit import qpy

from routing_benchmark import mendeley
from routing_benchmark.mendeley import build_proxy, load_profile, scan_dataset


class MendeleyProxyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.dataset_dir = Path(self.directory.name)
        self.csv_path = self.dataset_dir / "Athens.csv"
        with self.csv_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "last_update_date", "N_qubits", "N_cx", "N_measures",
                "cx_0_1", "cx_1_0", "cx_1_2", "cx_2_3", "edge_error_1_0", "1",
            ])
            writer.writerows([
                ["2020-07-17", 4, 5, 4, 2, 1, 0, 2, 0.9, 3],
                ["2020-07-18", 3, 2, 3, 1, 0, 1, 0, 0.1, 2],
                ["2020-07-19", 3, 0, 3, 0, 0, 0, 0, 0.1, 2],
                ["2020-07-20", 3, 3, 3, 1, 1, 1, 0, 0.1, 2],
            ])

    def test_proxy_preserves_directed_counts_and_measurements(self):
        profile = load_profile(self.csv_path, 1)
        circuit = build_proxy(profile.to_dict())
        actual_counts = Counter(
            tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
            for instruction in circuit.data
            if instruction.operation.name == "cx"
        )
        self.assertEqual(actual_counts, {(0, 1): 2, (1, 0): 1, (2, 3): 2})
        self.assertEqual(circuit.name, "athens_row000001")
        self.assertEqual(circuit.count_ops()["measure"], 4)
        self.assertEqual(circuit.count_ops()["barrier"], 2)
        self.assertEqual(circuit.metadata["topology"], "disconnected")
        self.assertTrue(circuit.metadata["dataset_proxy"])

        buffer = io.BytesIO()
        qpy.dump(circuit, buffer)
        buffer.seek(0)
        self.assertEqual(qpy.load(buffer)[0].metadata, circuit.metadata)

    def test_inventory_counts_and_representatives(self):
        inventory = scan_dataset(self.dataset_dir, seed=87)
        self.assertEqual(inventory, scan_dataset(self.dataset_dir, seed=87))
        self.assertEqual(inventory["row_count"], 4)
        self.assertEqual(inventory["files"][0]["qubit_width_counts"], {"3": 3, "4": 1})
        self.assertEqual(inventory["files"][0]["topology_counts"], {
            "disconnected": 1, "edgeless": 1, "path": 2,
        })
        self.assertEqual(len(inventory["representatives"]), 3)
        self.assertEqual(scan_dataset(self.dataset_dir, examples_per_stratum=0)["representatives"], [])

    def test_inconsistent_count_is_rejected_with_row_number(self):
        with self.csv_path.open("a", newline="") as stream:
            csv.writer(stream).writerow(["2020-07-21", 3, 2, 3, 1, 0, 0, 0, 0.1, 2])
        with self.assertRaisesRegex(ValueError, "Athens.csv data row 5.*sum to N_cx"):
            load_profile(self.csv_path, 5)

    def test_prepares_pinned_archive_and_rejects_local_changes(self):
        fixture = self.csv_path.read_bytes()
        archive = self.dataset_dir / "fixture.zip"
        with ZipFile(archive, "w") as stream:
            stream.writestr("dataset/Athens.csv", fixture)
            stream.writestr("../unrelated.csv", "excluded")
        target = self.dataset_dir / "extracted"
        with (
            patch.object(mendeley, "DATASET_FILES", {"Athens.csv": (len(fixture), sha256(fixture).hexdigest())}),
            patch.object(mendeley, "DATASET_ARCHIVE_SHA256", sha256(archive.read_bytes()).hexdigest()),
        ):
            mendeley.download_dataset(target, archive)
            mendeley.verify_dataset(target)
            self.assertEqual(list(target.iterdir()), [target / "Athens.csv"])
            (target / "Athens.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differs from the pinned"):
                mendeley.download_dataset(target, archive)


if __name__ == "__main__":
    unittest.main()
