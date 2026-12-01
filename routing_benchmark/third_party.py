"""Load pinned third-party quantum benchmark inputs."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from qiskit import QuantumCircuit, qasm2


_ASSETS = Path(__file__).resolve().parents[1] / "third_party" / "qasmbench"
_CATALOG = json.loads((_ASSETS / "sources.json").read_text(encoding="utf-8"))
_DATA_ENV = "ROUTING_BENCHMARK_DATA"
_MQT_WSTATE = "mqtbench_wstate"
THIRD_PARTY_WIDTHS = {
    **{family: asset["width"] for family, asset in _CATALOG["circuits"].items()},
    _MQT_WSTATE: 1000,
}


def _cache_directory() -> Path:
    data = Path(os.environ.get(_DATA_ENV, _ASSETS.parents[1] / "data")).expanduser()
    return data.resolve() / "qasmbench"


def _verify_bytes(path: Path, source: bytes, expected: str) -> None:
    actual = sha256(source).hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}: expected {expected}, got {actual}")


def download_qasmbench(families: list[str] | None = None) -> dict[str, Path]:
    """Populate the local cache from the pinned upstream commit."""
    assets = _CATALOG["circuits"]
    cache = _cache_directory()
    prepared = {}
    for family in families if families is not None else assets:
        asset = assets[family]
        path = cache / asset["file"]
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == asset["sha256"]:
            prepared[family] = path
            continue

        upstream_path = quote(asset["upstream_path"], safe="/")
        url = (
            f"https://raw.githubusercontent.com/pnnl/QASMBench/"
            f"{_CATALOG['commit']}/{upstream_path}"
        )
        with urlopen(url, timeout=45) as response:
            source = response.read()
        _verify_bytes(path, source, asset["sha256"])

        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as directory:
            temporary_path = Path(directory) / path.name
            temporary_path.write_bytes(source)
            temporary_path.replace(path)
        prepared[family] = path
    return prepared


def _build_mqt_wstate(size: int) -> QuantumCircuit:
    """Adapt MQT Bench 2.4.0's W-state generator without its registry."""
    # Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
    # Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
    # SPDX-License-Identifier: MIT. See third_party/mqtbench/LICENSE.
    circuit = QuantumCircuit(size, name="mqtbench_wstate")
    circuit.x(size - 1)
    for control in range(size - 1, 0, -1):
        target = control - 1
        theta = np.arccos(np.sqrt(1 / (control + 1)))
        circuit.ry(-theta, target)
        circuit.cz(control, target)
        circuit.ry(theta, target)
    for target in range(size - 1, 0, -1):
        circuit.cx(target - 1, target)
    circuit.measure_all()
    circuit.metadata = {
        "source_repository": "https://github.com/munich-quantum-toolkit/bench",
        "source_commit": "766e136256bde436d2aa91c5fb984d2c9ac7f288",
        "source_path": "src/mqt/bench/benchmarks/wstate.py",
        "source_kind": "generated from an adapted MIT-licensed benchmark",
    }
    return circuit


def load_third_party(family: str, size: int) -> QuantumCircuit:
    """Return a fresh circuit for a pinned source and its selected width."""
    expected_width = THIRD_PARTY_WIDTHS[family]
    if size != expected_width:
        raise ValueError(f"{family} has {expected_width} qubits, requested {size}")
    if family == _MQT_WSTATE:
        return _build_mqt_wstate(size)

    asset = _CATALOG["circuits"][family]
    path = _cache_directory() / asset["file"]
    if not path.is_file():
        # Existing research checkouts may still keep the downloaded files here.
        legacy_path = _ASSETS / asset["file"]
        if _DATA_ENV not in os.environ and legacy_path.is_file():
            path = legacy_path
        else:
            raise FileNotFoundError(
                f"Missing third-party circuit {path}. Run `python -m "
                f"routing_benchmark.third_party download --family {family}` to fetch it."
            )
    source = path.read_bytes()
    _verify_bytes(path, source, asset["sha256"])
    circuit = qasm2.loads(
        source.decode("utf-8"), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS
    )
    if circuit.num_qubits != size or circuit.num_parameters:
        raise ValueError(f"Unexpected width or parameters in {path.name}")

    circuit.metadata = {
        **(circuit.metadata or {}),
        "source_repository": _CATALOG["repository"],
        "source_commit": _CATALOG["commit"],
        "source_path": asset["upstream_path"],
        "source_sha256": asset["sha256"],
    }
    return circuit


def main() -> None:
    parser = argparse.ArgumentParser(description="List or prepare pinned third-party circuits.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("list", help="List available family names and widths")
    download = subcommands.add_parser("download", help="Download and verify pinned QASMBench files")
    download.add_argument(
        "--family", action="append", choices=_CATALOG["circuits"],
        help="Download only this QASMBench family. Repeat for several families.",
    )
    args = parser.parse_args()
    if args.command == "list":
        for family, size in THIRD_PARTY_WIDTHS.items():
            print(f"{family}:{size}")
        return
    try:
        prepared = download_qasmbench(args.family)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for family, path in prepared.items():
        print(f"Verified {family} at {path}")


if __name__ == "__main__":
    main()
