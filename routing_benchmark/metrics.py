"""Circuit and interaction-graph structural metrics."""

from __future__ import annotations

import math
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


def _instruction_duration(instruction, qargs, target) -> float | None:
    operation = instruction.operation
    if operation.name == "delay":
        duration = float(operation.duration)
        unit = getattr(operation, "unit", "dt")
        if unit == "dt":
            return duration * target.dt if target.dt else None
        scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}.get(unit)
        return None if scale is None else duration * scale
    properties_map = target.get(operation.name) or {}
    properties = properties_map.get(qargs, properties_map.get(None))
    duration = None if properties is None else properties.duration
    return None if duration is None or math.isnan(float(duration)) else float(duration)


def idle_relaxation_nll(idle_seconds: float, t1: float, t2: float) -> float:
    """-log of the average gate fidelity of a thermal-relaxation channel.

    F_avg = (3 + exp(-t/T1) + 2 exp(-t/T2)) / 6, the same fidelity measure as the
    calibrated (randomized-benchmarking) gate errors. T2 is capped at 2 T1.
    """
    if idle_seconds <= 0:
        return 0.0
    t2 = min(t2, 2 * t1)
    fidelity = (3 + math.exp(-idle_seconds / t1) + 2 * math.exp(-idle_seconds / t2)) / 6
    return -math.log(fidelity)


def idle_metrics(circuit, target) -> dict[str, Any]:
    """Decoherence of idle qubits under an as-late-as-possible schedule.

    Gate errors from calibration already include decoherence during the gate, so
    only idle time is added. Each instruction takes its calibrated duration; RZ is
    virtual (zero). A barrier aligns its qubits. A qubit is idle between its first
    and last operation whenever it is not busy: before its first gate it is still
    in |0>, which does not decay. Scheduling the reversed circuit as soon as
    possible gives the as-late-as-possible schedule, which IBM backends use.

    ``idle_nll`` is None when the target has no T1/T2 for an active qubit.
    """
    num_qubits = circuit.num_qubits
    available = [0.0] * num_qubits
    first = [None] * num_qubits  # in the reversed schedule: the qubit's last operation
    last = [0.0] * num_qubits
    busy = [0.0] * num_qubits
    missing_duration = 0
    for instruction in reversed(circuit.data):
        if not instruction.qubits:
            continue
        indices = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        operation = instruction.operation
        if operation.name == "barrier":
            aligned = max(available[q] for q in indices)
            for q in indices:
                available[q] = aligned
            continue
        if getattr(operation, "_directive", False):
            continue
        duration = _instruction_duration(instruction, tuple(indices), target)
        if duration is None:
            missing_duration += 1
            duration = 0.0
        start = max(available[q] for q in indices)
        end = start + duration
        for q in indices:
            if first[q] is None:
                first[q] = start
            available[q] = end
            last[q] = end
            if operation.name != "delay":
                busy[q] += duration

    active = [q for q in range(num_qubits) if first[q] is not None]
    idle = {q: max(0.0, last[q] - first[q] - busy[q]) for q in active}
    properties = target.qubit_properties
    missing_coherence = [
        q for q in active
        if properties is None or q >= len(properties) or properties[q] is None
        or not getattr(properties[q], "t1", None) or not getattr(properties[q], "t2", None)
    ]
    idle_nll = None
    if not missing_coherence:
        idle_nll = math.fsum(
            idle_relaxation_nll(idle[q], properties[q].t1, properties[q].t2) for q in active)
    return {
        "idle_nll": idle_nll,
        "circuit_duration_seconds": max(available, default=0.0),
        "idle_seconds_total": math.fsum(idle.values()),
        "missing_duration_count": missing_duration,
        "missing_coherence_qubits": len(missing_coherence),
    }


def error_metrics(circuit, target) -> dict[str, Any]:
    """Calibration score of a compiled circuit: the old harness's NLL model.

    Each non-directive instruction contributes -log(1 - error) for its operation
    on its physical qubits (lower is better; estimated_fidelity = exp(-nll)).
    Instructions without a calibrated error count as error-free and are
    counted in missing_error_count. An error >= 1 ("dead" hardware) makes nll
    infinite; nll_excluding_dead leaves those instructions out so such
    circuits can still be compared.

    When the target has T1/T2 and durations, ``nll_with_idle`` adds the
    decoherence of idle qubits (see ``idle_metrics``); otherwise it is None.
    """
    total = []
    live = []
    missing = 0
    dead = 0
    for instruction in circuit.data:
        operation = instruction.operation
        if getattr(operation, "_directive", False) or not instruction.qubits:
            continue
        qargs = tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
        properties_map = target.get(operation.name) or {}
        properties = properties_map.get(qargs, properties_map.get(None))
        error = None if properties is None else properties.error
        if error is None or math.isnan(float(error)):
            missing += 1
            continue
        error = float(error)
        if error >= 1.0:
            dead += 1
            total.append(math.inf)
        elif error > 0.0:
            term = -math.log1p(-error)
            total.append(term)
            live.append(term)
    nll = math.fsum(total)
    live_nll = math.fsum(live)
    idle = idle_metrics(circuit, target)
    idle_nll = idle["idle_nll"]
    with_idle = None if idle_nll is None else nll + idle_nll
    return {
        "nll": nll,
        "estimated_fidelity": 0.0 if math.isinf(nll) else math.exp(-nll),
        "nll_excluding_dead": live_nll,
        "dead_operation_count": dead,
        "missing_error_count": missing,
        **idle,
        "nll_with_idle": with_idle,
        "nll_with_idle_excluding_dead": None if idle_nll is None else live_nll + idle_nll,
        "estimated_fidelity_with_idle": (
            None if with_idle is None else 0.0 if math.isinf(with_idle) else math.exp(-with_idle)),
    }
