"""Inventory Mendeley mapping profiles and build compile-only CX proxies.

The dataset provides directed CX counts and historical calibration features.
Its CSVs omit gate order and one-qubit operations. Each generated circuit
uses a deterministic schedule for the reported CX multigraph, with terminal
measurements and barriers between layers to preserve repeated gates.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from qiskit import QuantumCircuit, qpy

from .checkpoints import atomic_write_json, sha256_file


DATASET_DOI = "10.17632/pmycgb2bt7.1"
DATASET_ARCHIVE_URL = (
    "https://data.mendeley.com/public-files/datasets/pmycgb2bt7/files/"
    "999cfaf8-0964-4b8d-bd9b-63f77492781a/file_downloaded?version=1&archive=1"
)
DATASET_ARCHIVE_SHA256 = "248eed2da757035c0c22241c1aef66985c6d991e562f67a31768fc7342ea042b"
DATASET_FILES = {
    "Athens.csv": (55049860, "8711674a7ecaa92c1189d38eb863229309f33070e64e0e789b8028a42709dc46"),
    "Melbourne.csv": (244801741, "786efa0bb1c4f5071ed7f2422d2f9c3b03ca2ca92492d39349c709577c45692b"),
    "Santiago.csv": (63744389, "2fd9bc6bc6ba4d707649bf9573528adb7dc80ecfbec2f4f74190fb6df093b4ba"),
}
CX_COLUMN = re.compile(r"cx_(\d+)_(\d+)")
SCHEDULE = "greedy disjoint CX layers in sorted directed-edge order, with inter-layer barriers"
TOPOLOGY_BASIS = "simple undirected graph of CX-active qubits; isolated wires counted separately"


def _verify_file(path: Path, expected_size: int, expected_hash: str) -> None:
    if path.stat().st_size != expected_size or sha256_file(path) != expected_hash:
        raise ValueError(f"{path} differs from the pinned Mendeley v1 file. Choose a fresh data directory.")


def verify_dataset(directory: Path) -> None:
    for name, (size, digest) in DATASET_FILES.items():
        _verify_file(directory / name, size, digest)


def download_dataset(directory: Path, archive_path: Path | None = None) -> None:
    """Prepare verified v1 CSVs from a downloaded or user-supplied archive."""
    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, (size, digest) in DATASET_FILES.items():
        path = directory / name
        if path.exists():
            _verify_file(path, size, digest)
        else:
            missing.append(name)
    if not missing:
        return

    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        archive = archive_path or staging / "dataset.zip"
        if archive_path is None:
            with urlopen(DATASET_ARCHIVE_URL, timeout=60) as response, archive.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        if sha256_file(archive) != DATASET_ARCHIVE_SHA256:
            raise ValueError("Downloaded ZIP has an unexpected Mendeley v1 checksum")

        with ZipFile(archive) as files:
            for name in missing:
                members = [member for member in files.infolist() if Path(member.filename).name == name]
                size, digest = DATASET_FILES[name]
                if len(members) != 1 or members[0].file_size != size:
                    raise ValueError(f"Unexpected archive entry for {name}")
                extracted = staging / name
                with files.open(members[0]) as source, extracted.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
                _verify_file(extracted, size, digest)

        for name in missing:
            destination = directory / name
            try:
                # Publish a complete file atomically without replacing an existing download.
                destination.hardlink_to(staging / name)
            except FileExistsError:
                _verify_file(destination, *DATASET_FILES[name])


@dataclass(frozen=True)
class CircuitProfile:
    """A CSV row's circuit features. Row numbers start at one after the header."""

    source_file: str
    row_number: int
    num_qubits: int
    num_cx: int
    num_measurements: int
    cx_edges: tuple[tuple[int, int, int], ...]
    calibration_date: str

    def __post_init__(self) -> None:
        if self.row_number < 1 or self.num_qubits < 1:
            raise ValueError("Row number and qubit count must be positive")
        if not 0 <= self.num_measurements <= self.num_qubits:
            raise ValueError("Measurement count exceeds supported qubit count")
        pair_counts = {}
        for control, target, count in self.cx_edges:
            if not (0 <= control < self.num_qubits and 0 <= target < self.num_qubits):
                raise ValueError("CX endpoint exceeds declared qubit count")
            if control == target or count <= 0 or (control, target) in pair_counts:
                raise ValueError("CX entries require distinct directed pairs and positive counts")
            pair_counts[control, target] = count
        if sum(pair_counts.values()) != self.num_cx:
            raise ValueError("Directed CX counts do not sum to N_cx")

    @property
    def backend(self) -> str:
        return Path(self.source_file).stem.lower()

    @property
    def profile_id(self) -> str:
        return f"{self.backend}-row{self.row_number:06d}"

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "cx_edges": [list(edge) for edge in self.cx_edges],
            "backend": self.backend,
            "profile_id": self.profile_id,
            **_graph_features(self.cx_edges),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CircuitProfile:
        return cls(
            source_file=data["source_file"],
            row_number=data["row_number"],
            num_qubits=data["num_qubits"],
            num_cx=data["num_cx"],
            num_measurements=data["num_measurements"],
            cx_edges=tuple(tuple(edge) for edge in data["cx_edges"]),
            calibration_date=data["calibration_date"],
        )


def _graph_features(directed_edges: tuple[tuple[int, int, int], ...]) -> dict:
    adjacency: dict[int, set[int]] = defaultdict(set)
    for control, target, _ in directed_edges:
        adjacency[control].add(target)
        adjacency[target].add(control)

    degrees = [len(neighbors) for neighbors in adjacency.values()]
    nodes = len(adjacency)
    edges = sum(degrees) // 2
    max_degree = max(degrees, default=0)
    remaining = set(adjacency)
    components = 0
    while remaining:
        components += 1
        pending = [remaining.pop()]
        while pending:
            unseen = adjacency[pending.pop()] & remaining
            remaining.difference_update(unseen)
            pending.extend(unseen)

    if not edges:
        topology = "edgeless"
    elif edges == 1:
        topology = "single_edge"
    elif components > 1:
        topology = "disconnected"
    elif edges == nodes - 1:
        if max_degree == 2:
            topology = "path"
        elif max_degree == nodes - 1:
            topology = "star"
        else:
            topology = "tree"
    elif edges == nodes * (nodes - 1) // 2:
        topology = "complete"
    elif max_degree == 2:
        topology = "cycle"
    else:
        topology = "general"

    return {
        "topology": topology,
        "unique_undirected_edges": edges,
        "unique_directed_edges": len(directed_edges),
        "max_degree": max_degree,
        "active_interaction_qubits": nodes,
        "components_with_edges": components,
    }


def iter_profiles(csv_path: Path) -> Iterator[CircuitProfile]:
    """Stream the available circuit features without loading calibration fields."""
    csv_path = Path(csv_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        required = ("N_qubits", "N_cx", "N_measures", "last_update_date")
        if not set(required).issubset(header):
            raise ValueError(f"{csv_path} is missing required Mendeley profile columns")
        width_idx, cx_idx, measure_idx, date_idx = (header.index(name) for name in required)
        edge_columns = [
            (index, int(match[1]), int(match[2]))
            for index, name in enumerate(header)
            if (match := CX_COLUMN.fullmatch(name))
        ]
        if not edge_columns:
            raise ValueError(f"{csv_path} has no directed CX columns")

        for row_number, row in enumerate(reader, 1):
            try:
                if len(row) != len(header):
                    raise ValueError(f"Expected {len(header)} columns, found {len(row)}")
                edges = tuple(
                    (control, target, count)
                    for index, control, target in edge_columns
                    if (count := int(row[index])) != 0
                )
                yield CircuitProfile(
                    source_file=csv_path.name,
                    row_number=row_number,
                    num_qubits=int(row[width_idx]),
                    num_cx=int(row[cx_idx]),
                    num_measurements=int(row[measure_idx]),
                    cx_edges=edges,
                    calibration_date=row[date_idx],
                )
            except ValueError as exc:
                raise ValueError(f"{csv_path.name} data row {row_number}: {exc}") from exc


def load_profile(csv_path: Path, row_number: int) -> CircuitProfile:
    if row_number < 1:
        raise ValueError("Use 1 for the first data row after the CSV header")
    for profile in iter_profiles(csv_path):
        if profile.row_number == row_number:
            return profile
    raise IndexError(f"{csv_path} has no data row {row_number}")


def scan_dataset(
    dataset_dir: Path, *, examples_per_stratum: int = 1, seed: int = 2026
) -> dict:
    """Inventory all profiles and reservoir-sample by backend, width and topology."""
    if examples_per_stratum < 0:
        raise ValueError("Examples per stratum must be nonnegative")
    paths = sorted(Path(dataset_dir).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No dataset CSVs found in {dataset_dir}")

    rng = random.Random(seed)
    strata: Counter[tuple[str, int, str]] = Counter()
    representatives: dict[tuple[str, int, str], list[CircuitProfile]] = defaultdict(list)
    files = []
    for path in paths:
        widths: Counter[int] = Counter()
        topologies: Counter[str] = Counter()
        max_num_cx = 0
        for profile in iter_profiles(path):
            topology = _graph_features(profile.cx_edges)["topology"]
            widths[profile.num_qubits] += 1
            topologies[topology] += 1
            max_num_cx = max(max_num_cx, profile.num_cx)
            key = (profile.backend, profile.num_qubits, topology)
            strata[key] += 1
            if examples_per_stratum:
                reservoir = representatives[key]
                if len(reservoir) < examples_per_stratum:
                    reservoir.append(profile)
                elif (index := rng.randrange(strata[key])) < examples_per_stratum:
                    reservoir[index] = profile

        files.append({
            "source_file": path.name,
            "row_count": sum(widths.values()),
            "qubit_width_counts": {str(key): widths[key] for key in sorted(widths)},
            "topology_counts": dict(sorted(topologies.items())),
            "max_reported_cx": max_num_cx,
        })

    return {
        "dataset_doi": DATASET_DOI,
        "representation": "directed CX count proxy",
        "layering": SCHEDULE,
        "topology_basis": TOPOLOGY_BASIS,
        "row_count": sum(strata.values()),
        "examples_per_stratum": examples_per_stratum,
        "seed": seed,
        "files": files,
        "strata": [
            {"backend": backend, "num_qubits": qubits, "topology": topology, "row_count": count}
            for (backend, qubits, topology), count in sorted(strata.items())
        ],
        "representatives": [
            profile.to_dict()
            for key in sorted(representatives)
            for profile in sorted(representatives[key], key=lambda item: item.row_number)
        ],
    }


def build_proxy(profile: CircuitProfile | dict) -> QuantumCircuit:
    """Preserve multiplicities and directions using a synthetic conflict-free schedule.

    Inter-layer barriers preserve repeated CX gates through ordinary cancellation
    passes, but can also affect routing and optimization. Source gate order, depth
    and one-qubit operations cannot be recovered from the profile. Where fewer
    measurements are specified than wires, use the first wires deterministically.
    The historical calibration and mapping labels do not participate.
    """
    if isinstance(profile, dict):
        profile = CircuitProfile.from_dict(profile)

    circuit = QuantumCircuit(
        profile.num_qubits,
        profile.num_measurements,
        name=profile.profile_id.replace("-", "_"),
    )
    remaining = {(left, right): count for left, right, count in sorted(profile.cx_edges)}
    while remaining:
        occupied = set()
        for left, right in tuple(remaining):
            if left in occupied or right in occupied:
                continue
            circuit.cx(left, right)
            occupied.update((left, right))
            if remaining[left, right] == 1:
                del remaining[left, right]
            else:
                remaining[left, right] -= 1
        if remaining:
            circuit.barrier()

    if profile.num_measurements:
        circuit.measure(range(profile.num_measurements), range(profile.num_measurements))
    circuit.metadata = {
        **profile.to_dict(),
        "dataset_doi": DATASET_DOI,
        "dataset_proxy": True,
        "proxy_layering": SCHEDULE,
        "proxy_measurements": "terminal, qubit i to classical bit i",
        "benchmark_family": "mendeley_proxy",
        "benchmark_size": profile.num_qubits,
    }
    return circuit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action, description in (("download", "Fetch and verify the version-1 CSVs"), ("verify", "Verify existing version-1 CSVs")):
        command = commands.add_parser(action, help=description)
        command.add_argument("dataset_dir", type=Path, nargs="?", default=Path("data/mendeley"))
    unpack = commands.add_parser("unpack", help="Verify and extract a locally downloaded version-1 archive")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("dataset_dir", type=Path, nargs="?", default=Path("data/mendeley"))
    inventory = commands.add_parser("inventory", help="Classify and sample the feature CSVs")
    inventory.add_argument("dataset_dir", type=Path)
    inventory.add_argument("--examples-per-stratum", type=int, default=1)
    inventory.add_argument("--seed", type=int, default=2026)
    inventory.add_argument("--output", type=Path)
    export = commands.add_parser("export", help="Convert one data row into a QPY proxy")
    export.add_argument("csv_path", type=Path)
    export.add_argument("row_number", type=int, help="One-based row number excluding the header")
    export.add_argument("output", type=Path)
    args = parser.parse_args()

    if args.command in {"download", "unpack", "verify"}:
        try:
            if args.command == "verify":
                verify_dataset(args.dataset_dir)
            else:
                download_dataset(args.dataset_dir, getattr(args, "archive", None))
        except URLError as error:
            parser.exit(1, f"{error}\nDownload dataset.zip from https://data.mendeley.com/datasets/pmycgb2bt7/1 and use the unpack command.\n")
        except (OSError, ValueError, BadZipFile) as error:
            parser.exit(1, f"{error}\n")
        print(f"Verified Mendeley v1 inputs in {args.dataset_dir}")
    elif args.command == "inventory":
        result = scan_dataset(
            args.dataset_dir, examples_per_stratum=args.examples_per_stratum, seed=args.seed
        )
        if args.output:
            atomic_write_json(args.output, result)
        else:
            print(json.dumps(result, indent=2))
    else:
        circuit = build_proxy(load_profile(args.csv_path, args.row_number))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            qpy.dump(circuit, stream)


if __name__ == "__main__":
    main()
