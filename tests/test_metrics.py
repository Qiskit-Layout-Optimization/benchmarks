from __future__ import annotations

import math
import unittest

from qiskit import QuantumCircuit
from qiskit.circuit.library import CZGate, SXGate
from qiskit.transpiler import InstructionProperties, Target

from routing_benchmark.metrics import error_metrics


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


if __name__ == "__main__":
    unittest.main()
