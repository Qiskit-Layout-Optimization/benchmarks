"""Circuit and interaction-graph structural metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any


def is_two_qubit(instruction) -> bool:
    return (
        len(instruction.qubits) == 2
        and instruction.operation.name not in {"barrier", "measure", "delay"}
    )


def circuit_metrics(circuit) -> dict[str, Any]:
    return {
        "num_qubits": circuit.num_qubits,
        "num_clbits": circuit.num_clbits,
        "depth": circuit.depth(),
        "two_qubit_depth": circuit.depth(filter_function=is_two_qubit),
        "two_qubit_gates": sum(is_two_qubit(item) for item in circuit.data),
        "operations": dict(circuit.count_ops()),
    }


def interaction_graph_metrics(circuit) -> dict[str, Any]:
    weighted_edges: Counter[tuple[int, int]] = Counter()
    one_qubit_operations = 0
    unsupported_multi_qubit = 0

    for instruction in circuit.data:
        if instruction.operation.name in {"barrier", "measure", "delay"}:
            continue
        indices = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        if len(indices) == 1:
            one_qubit_operations += 1
        elif len(indices) == 2:
            weighted_edges[tuple(sorted(indices))] += 1
        elif len(indices) > 2:
            unsupported_multi_qubit += 1

    degrees = [0] * circuit.num_qubits
    adjacency = [set() for _ in range(circuit.num_qubits)]
    for left, right in weighted_edges:
        degrees[left] += 1
        degrees[right] += 1
        adjacency[left].add(right)
        adjacency[right].add(left)

    active = {node for edge in weighted_edges for node in edge}
    components = 0
    remaining = set(active)
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            node = stack.pop()
            unseen = adjacency[node] & remaining
            remaining -= unseen
            stack.extend(unseen)

    possible_edges = circuit.num_qubits * (circuit.num_qubits - 1) / 2
    return {
        "logical_qubits": circuit.num_qubits,
        "active_interaction_qubits": len(active),
        "unique_interaction_edges": len(weighted_edges),
        "weighted_two_qubit_operations": sum(weighted_edges.values()),
        "one_qubit_operations": one_qubit_operations,
        "maximum_degree": max(degrees, default=0),
        "mean_degree": sum(degrees) / circuit.num_qubits if circuit.num_qubits else 0.0,
        "density": len(weighted_edges) / possible_edges if possible_edges else 0.0,
        "connected_components_with_edges": components,
        "unsupported_multi_qubit_operations": unsupported_multi_qubit,
        "edge_weights": {f"{left}-{right}": count for (left, right), count in sorted(weighted_edges.items())},
    }
