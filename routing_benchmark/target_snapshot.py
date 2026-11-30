"""Load the trusted, fixed target saved by the earlier IBM-property run."""

from __future__ import annotations

import pickle
from pathlib import Path

from qiskit.transpiler import Target

from .checkpoints import sha256_file


def load_target_snapshot(path: Path):
    """Return ``(target, metadata)`` from a trusted local Aer snapshot.

    Pickle must never be loaded from an untrusted source. The benchmark accepts
    only an explicit local path and records its SHA-256 in every case.
    """
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        saved = pickle.load(stream)
    target = saved if isinstance(saved, Target) else saved.target
    return target, {
        "snapshot_path": str(path),
        "snapshot_sha256": sha256_file(path),
        "target_num_qubits": target.num_qubits,
        "simulator_name": getattr(saved, "name", None),
    }


def make_heavy_hex_target(distance: int, *, clifford_basis: bool = False):
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import CouplingMap

    coupling = CouplingMap.from_heavy_hex(distance)
    basis_gates = ["id", "h", "s", "sdg", "x", "cx"] if clifford_basis else ["id", "rz", "sx", "x", "cz"]
    backend = GenericBackendV2(
        coupling.size(),
        basis_gates=basis_gates,
        coupling_map=coupling,
        noise_info=True,
        seed=2026,
    )
    return backend.target


def undirected_target_edges(target) -> list[tuple[int, int]]:
    coupling_map = target.build_coupling_map()
    if coupling_map is None:
        raise ValueError("Target does not expose a coupling map")
    edges = {
        tuple(sorted((int(left), int(right))))
        for left, right in coupling_map.get_edges()
        if left != right
    }
    return sorted(edges)
