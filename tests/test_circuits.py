from __future__ import annotations

import hashlib
import io
import unittest
from collections import defaultdict

from qiskit import qpy
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Clifford
from qiskit.transpiler import CouplingMap

from routing_benchmark.circuits import FAMILIES, CircuitSpec, build_circuit
from routing_benchmark.metrics import interaction_graph_metrics


class CircuitCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        coupling_map = CouplingMap.from_heavy_hex(3)
        cls.target = GenericBackendV2(
            num_qubits=coupling_map.size(),
            coupling_map=coupling_map,
            seed=123,
        ).target

    def test_all_families_build_exact_size(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                circuit = build_circuit(CircuitSpec(family, 10, 2026), self.target)
                self.assertEqual(circuit.num_qubits, 10)
                self.assertEqual(circuit.metadata["benchmark_family"], family)

    def test_generators_are_deterministic(self):
        def qpy_hash(circuit):
            stream = io.BytesIO()
            qpy.dump([circuit], stream)
            return hashlib.sha256(stream.getvalue()).hexdigest()

        for family in FAMILIES:
            with self.subTest(family=family):
                left = build_circuit(CircuitSpec(family, 10, 2026), self.target)
                right = build_circuit(CircuitSpec(family, 10, 2026), self.target)
                self.assertEqual(qpy_hash(left), qpy_hash(right))

    def test_ring_and_star_graph_features(self):
        ring = interaction_graph_metrics(
            build_circuit(CircuitSpec("ring", 10), self.target)
        )
        star = interaction_graph_metrics(
            build_circuit(CircuitSpec("star", 10), self.target)
        )
        self.assertEqual(ring["unique_interaction_edges"], 10)
        self.assertEqual(ring["maximum_degree"], 2)
        self.assertEqual(star["unique_interaction_edges"], 9)
        self.assertEqual(star["maximum_degree"], 9)

    def test_library_graph_states_are_clifford_with_the_requested_edges(self):
        for family, edges in (("graph_state_path", 9), ("graph_state_ladder", 13)):
            with self.subTest(family=family):
                circuit = build_circuit(CircuitSpec(family, 10), self.target)
                self.assertEqual(circuit.count_ops(), {"h": 10, "cz": edges})
                self.assertEqual(Clifford(circuit).num_qubits, 10)

    def test_wide_library_workloads_have_bound_gates_at_1000_qubits(self):
        for family in (
            "graph_state_path",
            "graph_state_ladder",
            "qft_approx_local",
            "pauli_feature_map_zzz",
            "real_amplitudes_stride",
            "integer_comparator_ripple",
        ):
            with self.subTest(family=family):
                circuit = build_circuit(CircuitSpec(family, 1000), self.target)
                self.assertEqual(circuit.num_qubits, 1000)
                self.assertEqual(circuit.num_parameters, 0)
                graph = interaction_graph_metrics(circuit)
                # The even comparator cutoff means its input LSB is idle.
                active = 999 if family == "integer_comparator_ripple" else 1000
                self.assertEqual(graph["active_interaction_qubits"], active)
                self.assertEqual(graph["unsupported_multi_qubit_operations"], 0)
                if family == "qft_approx_local":
                    for pair in graph["edge_weights"]:
                        left, right = map(int, pair.split("-"))
                        self.assertLessEqual(right - left, 4)

    def test_full_quantum_volume_grows_with_width(self):
        size = 12
        fixed = build_circuit(CircuitSpec("quantum_volume", size), self.target)
        full = build_circuit(CircuitSpec("quantum_volume_full", size), self.target)
        self.assertEqual(full.metadata["library_layers"], size)
        self.assertGreater(full.depth(), fixed.depth())
        self.assertGreater(
            interaction_graph_metrics(full)["weighted_two_qubit_operations"],
            interaction_graph_metrics(fixed)["weighted_two_qubit_operations"],
        )

    def test_pauli_two_design_repeats_a_sparse_interaction_pattern(self):
        size = 12
        circuit = build_circuit(CircuitSpec("pauli_two_design", size), self.target)
        graph = interaction_graph_metrics(circuit)
        self.assertEqual(circuit.num_parameters, 0)
        self.assertEqual(circuit.metadata["library_layers"], size)
        self.assertEqual(graph["maximum_degree"], 2)
        self.assertEqual(graph["unique_interaction_edges"], size - 1)
        self.assertEqual(graph["weighted_two_qubit_operations"], size * (size - 1))

    def test_pauli_depth_controls_share_the_seeded_operation_prefix(self):
        def wire_operations(circuit):
            operations = defaultdict(list)
            for instruction in circuit.data:
                wires = tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
                for wire in wires:
                    operations[wire].append(
                        (instruction.operation.name, wires, instruction.operation.params)
                    )
            return operations

        size = 12
        full = build_circuit(CircuitSpec("pauli_two_design", size), self.target)
        full_operations = wire_operations(full)
        for family, layers in (
            ("pauli_two_design_one_layer", 1),
            ("pauli_two_design_quarter_depth", size // 4),
        ):
            with self.subTest(family=family):
                short = build_circuit(CircuitSpec(family, size), self.target)
                self.assertEqual(short.metadata["library_layers"], layers)
                self.assertLess(short.depth(), full.depth())
                self.assertEqual(
                    interaction_graph_metrics(short)["unique_interaction_edges"], size - 1
                )
                for wire, operations in wire_operations(short).items():
                    self.assertEqual(operations, full_operations[wire][: len(operations)])


if __name__ == "__main__":
    unittest.main()
