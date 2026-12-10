"""Load fixed compiler targets: saved IBM snapshots or seeded synthetic devices."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from qiskit.transpiler import Target

from .checkpoints import sha256_file


def load_target_snapshot(path: Path):
    """Return ``(target, metadata)`` from a saved target snapshot.

    ``.json`` files are calibration snapshots written by
    ``benchmark_vf2_glasgow_ibm.snapshot_target``. Anything else is treated as a
    trusted local pickle (Aer simulator or ``Target``); pickle must never be
    loaded from an untrusted source. The SHA-256 is recorded in every case.
    """
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".json":
        saved = json.loads(path.read_text())
        target = target_from_json_snapshot(saved["target"])
        return target, {
            "snapshot_path": str(path),
            "snapshot_sha256": sha256_file(path),
            "target_num_qubits": target.num_qubits,
            "backend_name": saved.get("backend"),
            "captured_utc": saved.get("captured_utc"),
        }
    with path.open("rb") as stream:
        saved = pickle.load(stream)
    target = saved if isinstance(saved, Target) else saved.target
    return target, {
        "snapshot_path": str(path),
        "snapshot_sha256": sha256_file(path),
        "target_num_qubits": target.num_qubits,
        "simulator_name": getattr(saved, "name", None),
    }


def _standard_operations():
    from qiskit.circuit import Delay, Measure, Parameter, Reset
    from qiskit.circuit.library import CZGate, ECRGate, IGate, RZGate, SXGate, XGate

    return {
        "cz": CZGate(),
        "ecr": ECRGate(),
        "id": IGate(),
        "rz": RZGate(Parameter("theta")),
        "sx": SXGate(),
        "x": XGate(),
        "measure": Measure(),
        "reset": Reset(),
        "delay": Delay(Parameter("t")),
    }


def target_from_json_snapshot(data: dict) -> Target:
    """Rebuild a ``Target`` from the ``target`` block of a JSON snapshot.

    Only standard operations are restored. Backend-specific extras such as
    ``xslow``, ``measure_2``, ``reset_2`` and ``if_else`` are dropped because the
    compile-only benchmark never emits them. Errors of 1.0 (dead qubits and
    couplers) are kept as reported so layout scorers see real dead hardware.
    An optional ``qubit_properties`` list (T1, T2, frequency per qubit) is
    restored for the decoherence term of the NLL model.
    """
    from qiskit.providers import QubitProperties
    from qiskit.transpiler import InstructionProperties

    qubit_properties = None
    if data.get("qubit_properties"):
        qubit_properties = [
            None if entry is None else QubitProperties(
                t1=entry.get("t1"), t2=entry.get("t2"), frequency=entry.get("frequency"))
            for entry in data["qubit_properties"]
        ]
    target = Target(num_qubits=data["num_qubits"], dt=data.get("dt"), qubit_properties=qubit_properties)
    for name, operation in _standard_operations().items():
        entries = data["operations"].get(name)
        if not entries:
            continue
        properties = {}
        for entry in entries:
            if entry["qargs"] is None:
                raise ValueError(f"Snapshot has a global {name} entry, which is not supported")
            error, duration = entry.get("error"), entry.get("duration")
            properties[tuple(entry["qargs"])] = (
                None if error is None and duration is None
                else InstructionProperties(error=error, duration=duration)
            )
        target.add_instruction(operation, properties)
    return target


def snapshot_qubit_properties(target) -> list[dict | None] | None:
    """T1, T2 and frequency per qubit, in the JSON snapshot format."""
    if target.qubit_properties is None:
        return None
    return [
        None if properties is None else {
            "t1": getattr(properties, "t1", None),
            "t2": getattr(properties, "t2", None),
            "frequency": getattr(properties, "frequency", None),
        }
        for properties in target.qubit_properties
    ]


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
