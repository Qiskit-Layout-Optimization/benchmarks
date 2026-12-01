"""Deterministic circuit catalog for routing-structure experiments."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import asdict, dataclass
from math import isqrt

from qiskit import QuantumCircuit
from qiskit.circuit.library import (
    FullAdderGate,
    GraphStateGate,
    ModularAdderGate,
    QFTGate,
    efficient_su2,
    excitation_preserving,
    hidden_linear_function,
    pauli_feature_map,
    pauli_two_design,
    qaoa_ansatz,
    quantum_volume,
    random_iqp,
    real_amplitudes,
    zz_feature_map,
)
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import synth_integer_comparator_2s, synth_qft_full

from .target_snapshot import undirected_target_edges


FAMILIES = (
    "ring",
    "star",
    "planted_patch",
    "planted_tree",
    "near_patch",
    "efficient_su2_circular",
    "excitation_preserving_pairwise",
    "zz_feature_map_linear",
    "hidden_linear_grid",
    "qaoa_planted",
    "qaoa_3regular",
    "modular_adder",
    "ripple_carry_full_adder",
    "qft",
    "quantum_volume",
    "quantum_volume_full",
    "random_iqp",
    "pauli_two_design",
    "pauli_two_design_one_layer",
    "pauli_two_design_quarter_depth",
    "graph_state_path",
    "graph_state_ladder",
    "qft_approx_local",
    "pauli_feature_map_zzz",
    "real_amplitudes_stride",
    "integer_comparator_ripple",
)


@dataclass(frozen=True)
class CircuitSpec:
    family: str
    size: int
    seed: int = 2026

    def to_dict(self) -> dict:
        return asdict(self)


def _adjacency(edges: list[tuple[int, int]]) -> dict[int, set[int]]:
    adjacency: dict[int, set[int]] = {}
    for left, right in edges:
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    return adjacency


def _connected_patch(target, size: int, seed: int):
    edges = undirected_target_edges(target)
    adjacency = _adjacency(edges)
    nodes = sorted(adjacency)
    if size > len(nodes):
        raise ValueError(f"Requested {size} qubits from a {len(nodes)}-qubit coupling graph")

    start_order = nodes[seed % len(nodes) :] + nodes[: seed % len(nodes)]
    for start in start_order:
        selected: list[int] = []
        parents: dict[int, int] = {}
        queue = deque([start])
        seen = {start}
        while queue and len(selected) < size:
            node = queue.popleft()
            selected.append(node)
            neighbors = sorted(adjacency[node])
            rotation = seed % len(neighbors) if neighbors else 0
            neighbors = neighbors[rotation:] + neighbors[:rotation]
            for neighbor in neighbors:
                if neighbor not in seen:
                    seen.add(neighbor)
                    parents[neighbor] = node
                    queue.append(neighbor)
        if len(selected) == size:
            selected_set = set(selected)
            induced = [
                edge for edge in edges if edge[0] in selected_set and edge[1] in selected_set
            ]
            tree = [(parents[node], node) for node in selected[1:]]
            return selected, induced, tree
    raise ValueError(f"No connected {size}-node target patch was found")


def _logical_edges_from_physical(
    selected: list[int],
    physical_edges: list[tuple[int, int]],
    seed: int,
) -> tuple[list[tuple[int, int]], dict[int, int]]:
    labels = list(range(len(selected)))
    random.Random(seed).shuffle(labels)
    physical_to_logical = dict(zip(selected, labels))
    logical_edges = sorted(
        tuple(sorted((physical_to_logical[left], physical_to_logical[right])))
        for left, right in physical_edges
    )
    return logical_edges, physical_to_logical


def _graph_circuit(size: int, edges: list[tuple[int, int]], name: str) -> QuantumCircuit:
    circuit = QuantumCircuit(size, name=name)
    circuit.h(range(size))
    for left, right in edges:
        circuit.cz(left, right)
    return circuit


def _ring_edges(size: int) -> list[tuple[int, int]]:
    return [(index, (index + 1) % size) for index in range(size)]


def _star_edges(size: int) -> list[tuple[int, int]]:
    return [(0, leaf) for leaf in range(1, size)]


def _grid_adjacency(size: int) -> list[list[int]]:
    """Nearest-neighbor square grid, with a partial last row if needed."""
    columns = isqrt(size)
    adjacency = [[0] * size for _ in range(size)]
    for node in range(size):
        if (node + 1) % columns and node + 1 < size:
            adjacency[node][node + 1] = adjacency[node + 1][node] = 1
        if node + columns < size:
            adjacency[node][node + columns] = adjacency[node + columns][node] = 1
    return adjacency


def _library_graph_state(size: int, ladder: bool) -> QuantumCircuit:
    adjacency = [[0] * size for _ in range(size)]
    if ladder:
        # Two rails (even and odd wires) and one rung per full column.
        edges = [(wire, wire + 2) for wire in range(size - 2)]
        edges.extend((wire, wire + 1) for wire in range(0, size - 1, 2))
    else:
        edges = [(wire, wire + 1) for wire in range(size - 1)]
    for left, right in edges:
        adjacency[left][right] = adjacency[right][left] = 1
    return GraphStateGate(adjacency).definition


def _real_amplitudes_stride(size: int, seed: int) -> QuantumCircuit:
    half = size // 2
    short_even = [(wire, wire + 1) for wire in range(0, size - 1, 2)]
    long_links = [(wire, half + (wire + half // 3) % half) for wire in range(half)]
    short_odd = [(wire, wire + 1) for wire in range(1, size - 1, 2)]
    entanglement_layers = (short_even, long_links, short_odd)
    circuit = real_amplitudes(
        size, entanglement=lambda layer: entanglement_layers[layer], reps=3
    )
    return _bind_parameters(circuit, seed)


def _three_regular_edges(size: int) -> list[tuple[int, int]]:
    if size % 2:
        raise ValueError("The deterministic 3-regular graph requires an even size")
    edges = {tuple(sorted(edge)) for edge in _ring_edges(size)}
    edges.update((index, index + size // 2) for index in range(size // 2))
    return sorted(edges)


def _bind_parameters(circuit: QuantumCircuit, seed: int) -> QuantumCircuit:
    if not circuit.num_parameters:
        return circuit
    rng = random.Random(seed)
    values = {parameter: 0.1 + 0.8 * rng.random() for parameter in circuit.parameters}
    return circuit.assign_parameters(values)


def _qaoa_from_edges(size: int, edges: list[tuple[int, int]], seed: int) -> QuantumCircuit:
    operator = SparsePauliOp.from_sparse_list(
        [("ZZ", [left, right], 1.0) for left, right in edges],
        num_qubits=size,
    )
    circuit = qaoa_ansatz(operator, reps=1, flatten=True)
    return _bind_parameters(circuit, seed).decompose(reps=10)


def _near_patch_edges(size: int, tree_edges: list[tuple[int, int]], seed: int):
    edges = {tuple(sorted(edge)) for edge in tree_edges}
    degrees = [0] * size
    for left, right in edges:
        degrees[left] += 1
        degrees[right] += 1
    candidates = [
        (left, right)
        for left in range(size)
        for right in range(left + 1, size)
        if (left, right) not in edges and degrees[left] < 3 and degrees[right] < 3
    ]
    if candidates:
        edges.add(candidates[seed % len(candidates)])
    return sorted(edges)


def build_circuit(spec: CircuitSpec, target) -> QuantumCircuit:
    if spec.family not in FAMILIES:
        raise ValueError(f"Unknown circuit family: {spec.family}")
    if spec.size < 2:
        raise ValueError("Circuit size must be at least two")

    planted_mapping = None
    if spec.family == "ring":
        circuit = _graph_circuit(spec.size, _ring_edges(spec.size), f"ring_{spec.size}")
    elif spec.family == "star":
        circuit = _graph_circuit(spec.size, _star_edges(spec.size), f"star_{spec.size}")
    elif spec.family in {"planted_patch", "planted_tree", "near_patch", "qaoa_planted"}:
        selected, induced, tree = _connected_patch(target, spec.size, spec.seed)
        chosen = induced if spec.family in {"planted_patch", "qaoa_planted"} else tree
        logical_edges, planted_mapping = _logical_edges_from_physical(
            selected, chosen, spec.seed
        )
        if spec.family == "near_patch":
            logical_edges = _near_patch_edges(spec.size, logical_edges, spec.seed)
        if spec.family == "qaoa_planted":
            circuit = _qaoa_from_edges(spec.size, logical_edges, spec.seed)
        else:
            circuit = _graph_circuit(
                spec.size,
                logical_edges,
                f"{spec.family}_{spec.size}",
            )
    elif spec.family == "efficient_su2_circular":
        circuit = efficient_su2(
            spec.size,
            entanglement="circular",
            reps=2,
            insert_barriers=True,
        ).decompose(reps=10)
        circuit = _bind_parameters(circuit, spec.seed)
    elif spec.family == "excitation_preserving_pairwise":
        circuit = excitation_preserving(spec.size, entanglement="pairwise", reps=2)
        circuit = _bind_parameters(circuit, spec.seed).decompose(reps=2)
    elif spec.family == "zz_feature_map_linear":
        circuit = _bind_parameters(
            zz_feature_map(spec.size, entanglement="linear", reps=2), spec.seed
        )
    elif spec.family == "hidden_linear_grid":
        circuit = hidden_linear_function(_grid_adjacency(spec.size))
    elif spec.family == "graph_state_path":
        circuit = _library_graph_state(spec.size, ladder=False)
    elif spec.family == "graph_state_ladder":
        circuit = _library_graph_state(spec.size, ladder=True)
    elif spec.family == "pauli_feature_map_zzz":
        if spec.size < 3:
            raise ValueError("The three-qubit Pauli feature map requires at least three qubits")
        circuit = pauli_feature_map(
            spec.size, paulis=["Z", "ZZZ"], entanglement="linear", reps=2
        )
        circuit = _bind_parameters(circuit, spec.seed)
    elif spec.family == "real_amplitudes_stride":
        circuit = _real_amplitudes_stride(spec.size, spec.seed)
    elif spec.family == "qaoa_3regular":
        circuit = _qaoa_from_edges(spec.size, _three_regular_edges(spec.size), spec.seed)
    elif spec.family == "modular_adder":
        if spec.size % 2:
            raise ValueError("Modular-adder benchmark requires an even circuit size")
        circuit = QuantumCircuit(spec.size, name=f"modular_adder_{spec.size}")
        gate = ModularAdderGate(spec.size // 2)
        circuit.append(gate, range(spec.size))
        circuit = circuit.decompose(reps=10)
    elif spec.family == "ripple_carry_full_adder":
        if spec.size < 4 or spec.size % 2:
            raise ValueError("Full-adder width must be even and at least four")
        # Two equal input registers plus carry-in and carry-out.
        circuit = FullAdderGate((spec.size - 2) // 2).definition.decompose(reps=10)
    elif spec.family == "integer_comparator_ripple":
        if spec.size % 2:
            raise ValueError("The ripple comparator requires an even total width")
        # The two's-complement implementation allocates one flag and
        # state_width - 1 work wires alongside the state register.
        state_width = spec.size // 2
        cutoff = int(("10" * ((state_width + 1) // 2))[:state_width], 2)
        circuit = synth_integer_comparator_2s(state_width, cutoff).decompose(reps=2)
    elif spec.family == "qft":
        circuit = QuantumCircuit(spec.size, name=f"qft_{spec.size}")
        circuit.append(QFTGate(spec.size), range(spec.size))
        circuit = circuit.decompose(reps=10)
    elif spec.family == "qft_approx_local":
        phase_range = min(4, spec.size - 1)
        circuit = synth_qft_full(
            spec.size,
            do_swaps=False,
            approximation_degree=spec.size - 1 - phase_range,
        )
        circuit.metadata = {
            **(circuit.metadata or {}),
            "maximum_phase_wire_distance": phase_range,
            "output_order": "reversed",
        }
    elif spec.family in {"quantum_volume", "quantum_volume_full"}:
        layers = 10 if spec.family == "quantum_volume" else spec.size
        circuit = quantum_volume(spec.size, depth=layers, seed=spec.seed).decompose()
        if spec.family == "quantum_volume_full":
            circuit.metadata = {**(circuit.metadata or {}), "library_layers": layers}
    elif spec.family == "random_iqp":
        circuit = random_iqp(spec.size, seed=spec.seed).decompose(reps=2)
    elif spec.family in {
        "pauli_two_design",
        "pauli_two_design_one_layer",
        "pauli_two_design_quarter_depth",
    }:
        layers = {
            "pauli_two_design": spec.size,
            "pauli_two_design_one_layer": 1,
            "pauli_two_design_quarter_depth": max(1, spec.size // 4),
        }[spec.family]
        circuit = pauli_two_design(spec.size, reps=layers, seed=spec.seed)
        circuit = _bind_parameters(circuit, spec.seed).decompose(reps=2)
        circuit.metadata = {**(circuit.metadata or {}), "library_layers": layers}
    else:  # pragma: no cover - protected by the registry check above.
        raise AssertionError(spec.family)

    circuit.name = f"{spec.family}_{spec.size}_seed{spec.seed}"
    circuit.metadata = {
        **(circuit.metadata or {}),
        "benchmark_family": spec.family,
        "benchmark_size": spec.size,
        "benchmark_seed": spec.seed,
        "planted_physical_to_logical": planted_mapping,
    }
    if circuit.num_qubits != spec.size:
        raise RuntimeError(
            f"{spec.family} produced {circuit.num_qubits} qubits, expected {spec.size}"
        )
    return circuit
