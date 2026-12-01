from __future__ import annotations

from math import pi
import unittest

from qiskit import QuantumCircuit, transpile
from qiskit.providers.fake_provider import GenericBackendV2

from routing_benchmark.validation import validate_compilation


def line_target(width):
    coupling = [(a, b) for i in range(width - 1) for a, b in ((i, i + 1), (i + 1, i))]
    return GenericBackendV2(
        width, basis_gates=["x", "sx", "rz", "cz"], coupling_map=coupling, seed=42,
    ).target


class ValidationTests(unittest.TestCase):
    def test_routed_clifford_with_terminal_measurement(self):
        source = QuantumCircuit(3)
        source.h(0)
        source.cx(0, 1)
        source.cx(0, 2)
        source.measure_all()
        target = line_target(5)
        compiled = transpile(
            source, target=target, initial_layout=[0, 2, 4],
            optimization_level=3, seed_transpiler=42,
        )
        self.assertNotEqual(
            compiled.layout.initial_index_layout(filter_ancillas=True),
            compiled.layout.final_index_layout(),
        )
        result = validate_compilation(source, compiled, target)
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["equivalence_method"], "clifford_generators")
        self.assertEqual(result["measurement_mapping"], "passed")

    def test_illegal_edge_and_wrong_logical_gate(self):
        target = line_target(5)
        source = QuantumCircuit(5)
        wrong = source.copy()
        wrong.cz(0, 4)
        illegal = validate_compilation(source, wrong, target)
        self.assertEqual(illegal["status"], "failed")
        self.assertEqual(illegal["target_legality"], "failed")

        wrong = source.copy()
        wrong.x(0)
        legal = validate_compilation(source, wrong, target)
        self.assertEqual(legal["status"], "failed")
        self.assertEqual(legal["target_legality"], "passed")
        self.assertEqual(legal["logical_equivalence"], "failed")

    def test_ancilla_leakage_detected_on_arbitrary_logical_inputs(self):
        target = line_target(5)
        source = QuantumCircuit(1)
        compiled = transpile(source, target=target, initial_layout=[0], optimization_level=0)
        compiled.sx(1)
        compiled.cz(0, 1)
        result = validate_compilation(source, compiled, target)
        self.assertEqual(result["equivalence_method"], "clifford_generators")
        self.assertEqual(result["logical_equivalence"], "failed")

    def test_two_native_non_clifford_gates_form_one_clifford(self):
        source = QuantumCircuit(10)
        source.s(0)
        source.cz(0, 1)
        compiled = QuantumCircuit(10)
        compiled.rz(0.123, 0)
        compiled.rz(pi / 2 - 0.123, 0)
        compiled.cz(0, 1)
        result = validate_compilation(source, compiled, line_target(10))
        self.assertEqual(result["equivalence_method"], "clifford_generators")
        self.assertEqual(result["logical_equivalence"], "passed", result)

    def test_small_matrix_ignores_measurement_invisible_phase(self):
        source = QuantumCircuit(2, 1)
        source.sx(0)
        source.cz(0, 1)
        source.rz(0.345, 0)
        source.measure(0, 0)
        expected = QuantumCircuit(2, 1)
        expected.sx(0)
        expected.cz(0, 1)
        expected.measure(0, 0)
        target = line_target(2)
        result = validate_compilation(source, expected, target)
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["equivalence_method"], "small_matrix_channel")

        wrong = QuantumCircuit(2, 1)
        wrong.sx(0)
        wrong.cz(0, 1)
        wrong.rz(0.345, 1)
        wrong.measure(0, 0)
        corrupt = validate_compilation(source, wrong, target)
        self.assertEqual(corrupt["logical_equivalence"], "failed", corrupt)

    def test_wrong_classical_wire_mapping_detected(self):
        target = line_target(2)
        source = QuantumCircuit(2, 2)
        source.measure([0, 1], [0, 1])
        wrong = QuantumCircuit(2, 2)
        wrong.measure([0, 1], [1, 0])
        result = validate_compilation(source, wrong, target)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["measurement_mapping"], "failed")

    def test_large_non_clifford_result_is_partial(self):
        source = QuantumCircuit(10)
        source.rz(0.345, 0)
        result = validate_compilation(source, source.copy(), line_target(10))
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["target_legality"], "passed")
        self.assertEqual(result["logical_equivalence"], "not_checked")
