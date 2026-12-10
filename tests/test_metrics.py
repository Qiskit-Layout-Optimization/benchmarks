from __future__ import annotations

import math
import unittest

from qiskit import QuantumCircuit
from qiskit.circuit import Measure
from qiskit.circuit.library import CZGate, SXGate
from qiskit.providers import QubitProperties
from qiskit.transpiler import InstructionProperties, Target

from routing_benchmark.metrics import error_metrics, idle_relaxation_nll


class ErrorMetricsTests(unittest.TestCase):
    def _target(self):
        target = Target(num_qubits=3)
        target.add_instruction(SXGate(), {(0,): InstructionProperties(error=0.01), (1,): InstructionProperties(error=None),
                                          (2,): InstructionProperties(error=0.0)})
        target.add_instruction(CZGate(), {(0, 1): InstructionProperties(error=0.1), (1, 2): InstructionProperties(error=1.0)})
        return target

    def test_sums_negative_log_fidelity_and_counts_missing_errors(self):
        circuit = QuantumCircuit(3)
        circuit.sx(0)
        circuit.sx(1)
        circuit.sx(2)
        circuit.cz(0, 1)
        circuit.barrier()
        result = error_metrics(circuit, self._target())
        expected = -math.log(0.99) - math.log(0.9)
        self.assertAlmostEqual(result["nll"], expected)
        self.assertAlmostEqual(result["estimated_fidelity"], 0.99 * 0.9)
        self.assertEqual(result["missing_error_count"], 1)
        self.assertEqual(result["dead_operation_count"], 0)

    def test_dead_hardware_is_infinite_but_live_part_is_kept(self):
        circuit = QuantumCircuit(3)
        circuit.cz(0, 1)
        circuit.cz(1, 2)
        result = error_metrics(circuit, self._target())
        self.assertTrue(math.isinf(result["nll"]))
        self.assertEqual(result["estimated_fidelity"], 0.0)
        self.assertEqual(result["dead_operation_count"], 1)
        self.assertAlmostEqual(result["nll_excluding_dead"], -math.log(0.9))


class IdleDecoherenceTests(unittest.TestCase):
    T1, T2 = 100e-6, 80e-6

    def _target(self, coherence=True):
        properties = [QubitProperties(t1=self.T1, t2=self.T2)] * 2 if coherence else None
        target = Target(num_qubits=2, qubit_properties=properties)
        target.add_instruction(SXGate(), {(q,): InstructionProperties(error=0.001, duration=100e-9) for q in (0, 1)})
        target.add_instruction(CZGate(), {(0, 1): InstructionProperties(error=0.01, duration=300e-9)})
        target.add_instruction(Measure(), {(q,): InstructionProperties(error=0.02, duration=1e-6) for q in (0, 1)})
        return target

    def _circuit(self):
        # q1 waits 1 us (ten SX gates on q0) between its CZ and the aligned measurements.
        circuit = QuantumCircuit(2, 2)
        circuit.cz(0, 1)
        for _ in range(10):
            circuit.sx(0)
        circuit.barrier()
        circuit.measure([0, 1], [0, 1])
        return circuit

    def test_idle_time_under_as_late_as_possible_schedule(self):
        result = error_metrics(self._circuit(), self._target())
        self.assertAlmostEqual(result["circuit_duration_seconds"], 2.3e-6)
        self.assertAlmostEqual(result["idle_seconds_total"], 1e-6)
        expected_idle = idle_relaxation_nll(1e-6, self.T1, self.T2)
        self.assertAlmostEqual(result["idle_nll"], expected_idle)
        self.assertAlmostEqual(result["nll_with_idle"], result["nll"] + expected_idle)
        self.assertAlmostEqual(result["estimated_fidelity_with_idle"], math.exp(-result["nll_with_idle"]))

    def test_qubits_wait_in_ground_state_before_their_first_gate(self):
        # Scheduled as late as possible, q1's lone SX runs just before the end: no idle time.
        circuit = QuantumCircuit(2)
        for _ in range(10):
            circuit.sx(0)
        circuit.sx(1)
        result = error_metrics(circuit, self._target())
        self.assertAlmostEqual(result["idle_seconds_total"], 0.0)
        self.assertEqual(result["idle_nll"], 0.0)

    def test_without_coherence_times_the_idle_term_is_unavailable(self):
        result = error_metrics(self._circuit(), self._target(coherence=False))
        self.assertIsNone(result["idle_nll"])
        self.assertIsNone(result["nll_with_idle"])
        self.assertEqual(result["missing_coherence_qubits"], 2)

    def test_relaxation_fidelity(self):
        self.assertEqual(idle_relaxation_nll(0.0, self.T1, self.T2), 0.0)
        t = 10e-6
        fidelity = (3 + math.exp(-t / self.T1) + 2 * math.exp(-t / self.T2)) / 6
        self.assertAlmostEqual(idle_relaxation_nll(t, self.T1, self.T2), -math.log(fidelity))
        # T2 above 2*T1 is unphysical and capped.
        self.assertAlmostEqual(idle_relaxation_nll(t, self.T1, 1.0), idle_relaxation_nll(t, self.T1, 2 * self.T1))


if __name__ == "__main__":
    unittest.main()
