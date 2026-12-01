import io
import os
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from routing_benchmark import third_party


class PublicAssetTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        data_env = patch.dict(os.environ, {"ROUTING_BENCHMARK_DATA": directory.name})
        data_env.start()
        self.addCleanup(data_env.stop)
        self.family = "qasmbench_bv"
        self.raw = b'OPENQASM 2.0; include "qelib1.inc"; qreg q[140]; h q[0];\n'
        catalog = deepcopy(third_party._CATALOG)
        asset = catalog["circuits"][self.family]
        asset["sha256"] = sha256(self.raw).hexdigest()
        self.path = Path(directory.name).resolve() / "qasmbench" / asset["file"]
        self.url = (
            f"https://raw.githubusercontent.com/pnnl/QASMBench/"
            f"{catalog['commit']}/{asset['upstream_path']}"
        )
        patch_catalog = patch.object(third_party, "_CATALOG", catalog)
        patch_catalog.start()
        self.addCleanup(patch_catalog.stop)

    def test_pinned_download_is_verified_and_reused_offline(self):
        with self.assertRaisesRegex(FileNotFoundError, "third_party download --family qasmbench_bv"):
            third_party.load_third_party(self.family, 140)
        with patch.object(third_party, "urlopen", return_value=io.BytesIO(self.raw)) as fetch:
            self.assertEqual(third_party.download_qasmbench([self.family]), {self.family: self.path})
            self.assertEqual(third_party.download_qasmbench([self.family]), {self.family: self.path})
            fetch.assert_called_once_with(self.url, timeout=45)

        circuit = third_party.load_third_party(self.family, 140)
        self.assertEqual(circuit.num_qubits, 140)
        self.assertEqual(circuit.metadata["source_sha256"], sha256(self.raw).hexdigest())
        self.path.write_bytes(b"corrupt cache entry")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            third_party.load_third_party(self.family, 140)

    def test_checksum_mismatch_leaves_cache_empty(self):
        with patch.object(third_party, "urlopen", return_value=io.BytesIO(b"invalid response")):
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                third_party.download_qasmbench([self.family])
        self.assertFalse(self.path.exists())

    def test_mqt_w_state_needs_no_download(self):
        circuit = third_party.load_third_party("mqtbench_wstate", 1000)
        self.assertEqual(circuit.num_qubits, 1000)
        self.assertEqual(circuit.count_ops()["measure"], 1000)


if __name__ == "__main__":
    unittest.main()
