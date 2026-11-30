"""Independently check native target conformance and logical semantics."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, ControlFlowOp, Delay, Gate, Measure
from qiskit.circuit.library import UnitaryGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Collect1qRuns, Collect2qBlocks, ConsolidateBlocks


_MATRIX_LIMIT = 8
_NUMERIC_TOLERANCE = 1e-8


class _UnsupportedCircuit(Exception):
    """The check cannot certify this circuit's semantics."""


def _target_error(circuit, target, physical_wires=None):
    if physical_wires is None:
        if target.num_qubits is not None and circuit.num_qubits > target.num_qubits:
            return f"Compiled width {circuit.num_qubits} exceeds target width {target.num_qubits}"
        physical_wires = range(circuit.num_qubits)

    for offset, instruction in enumerate(circuit.data):
        operation = instruction.operation
        if isinstance(operation, Barrier):
            continue
        qargs = tuple(physical_wires[circuit.find_bit(wire).index] for wire in instruction.qubits)
        parameters = None if isinstance(operation, ControlFlowOp) else operation.params
        if not target.instruction_supported(
            operation_name=operation.name, qargs=qargs, parameters=parameters,
        ):
            return f"Instruction {offset}: {operation.name}{qargs} is unsupported by the target"
        if isinstance(operation, ControlFlowOp):
            for block in operation.blocks:
                if error := _target_error(block, target, qargs):
                    return error
    return None


def _layout_indices(source, compiled):
    if compiled.layout is None:
        if source.num_qubits != compiled.num_qubits:
            raise _UnsupportedCircuit("Width changed without an exposed qubit layout")
        return list(range(source.num_qubits)), list(range(source.num_qubits))

    initial = compiled.layout.initial_index_layout(filter_ancillas=True)
    final = compiled.layout.final_index_layout(filter_ancillas=True)
    for mapping in (initial, final):
        if len(mapping) != source.num_qubits or any(
            not isinstance(i, int) or i < 0 or i >= compiled.num_qubits for i in mapping
        ) or len(set(mapping)) != len(mapping):
            raise ValueError("Initial or final layout is not an injection of the source qubits")
    return initial, final


def _unitary_body(circuit):
    """Extract the ideal gates and terminal measurements of a static circuit."""
    body = QuantumCircuit(circuit.num_qubits)
    measured_qubits = set()
    measurement_map = {}
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, (Barrier, Delay)):
            continue
        qubits = tuple(circuit.find_bit(q).index for q in instruction.qubits)
        if isinstance(operation, Measure):
            classical = circuit.find_bit(instruction.clbits[0]).index
            if classical in measurement_map:
                raise _UnsupportedCircuit("Repeated writes to a classical bit")
            measured_qubits.add(qubits[0])
            measurement_map[classical] = qubits[0]
            continue
        if not isinstance(operation, Gate) or instruction.clbits:
            raise _UnsupportedCircuit(f"Logical check does not support {operation.name}")
        if measured_qubits.intersection(qubits):
            raise _UnsupportedCircuit("Nonterminal measurement on an active qubit")
        body.append(operation, qubits, copy=False)
    return body, measurement_map


def _inverse_clifford(circuit):
    try:
        return Clifford(circuit.inverse())
    except QiskitError:
        # Native Euler decompositions may use non-Clifford gates inside an
        # overall Clifford block. Consolidate only 1Q/2Q blocks, then require
        # that every consolidated operator is actually a Clifford.
        consolidated = PassManager([
            Collect2qBlocks(), Collect1qRuns(), ConsolidateBlocks(force_consolidate=True),
        ]).run(circuit)
        normal = QuantumCircuit(circuit.num_qubits)
        for instruction in consolidated.data:
            operation = instruction.operation
            qubits = [consolidated.find_bit(q).index for q in instruction.qubits]
            if isinstance(operation, UnitaryGate) and operation.num_qubits <= 2:
                local_clifford = Clifford.from_matrix(operation.to_matrix())
                # Applying small primitive circuits avoids composing a full
                # width tableau separately for every two-qubit block.
                normal.compose(local_clifford.to_circuit(), qubits, inplace=True)
            else:
                normal.append(operation, qubits, copy=False)
        return Clifford(normal.inverse())


def _clifford_equivalence(source, compiled, initial, final, measured):
    """Compare backward generators of the ideal observable algebra.

    Logical inputs are arbitrary. Additional physical wires start in |0> and
    are discarded at output. For every measured wire only its Z observable is
    accessible. Other logical outputs have both X and Z generators. All
    backward images must preserve the clean-ancilla input space, so checking
    generators also verifies their products and joint correlations.
    """
    src_inverse = _inverse_clifford(source)
    out_inverse = _inverse_clifford(compiled)
    source_x = [q for q in range(source.num_qubits) if q not in measured]
    src_rows = source_x + list(range(source.num_qubits, 2 * source.num_qubits))
    out_rows = [final[q] for q in source_x] + [compiled.num_qubits + q for q in final]
    out_x, out_z = out_inverse.x[out_rows], out_inverse.z[out_rows]

    # X or Y on a |0> input ancilla projects to zero, whereas I and Z
    # project to +1. Check that every observable preserves the input space.
    ancillas = sorted(set(range(compiled.num_qubits)) - set(initial))
    if out_x[:, ancillas].any():
        return False
    return all((
        np.array_equal(src_inverse.x[src_rows], out_x[:, initial]),
        np.array_equal(src_inverse.z[src_rows], out_z[:, initial]),
        np.array_equal(src_inverse.phase[src_rows], out_inverse.phase[out_rows]),
    ))


def _basis_indices(wires):
    indices = np.arange(1 << len(wires), dtype=np.intp)
    result = np.zeros_like(indices)
    for shift, wire in enumerate(wires):
        result |= ((indices >> shift) & 1) << wire
    return result


def _matrix_equivalence(source, compiled, initial, final, measured):
    """Check small logical channels numerically with arbitrary input states."""
    active = set(initial) | set(final)
    for instruction in compiled.data:
        active.update(compiled.find_bit(wire).index for wire in instruction.qubits)
    if len(active) > _MATRIX_LIMIT:
        raise _UnsupportedCircuit(f"Non-Clifford matrix check supports up to {_MATRIX_LIMIT} active wires")
    if source.num_parameters or compiled.num_parameters:
        raise _UnsupportedCircuit("Numerical equivalence requires bound parameters")

    compact_index = {physical: i for i, physical in enumerate(sorted(active))}
    compact = QuantumCircuit(len(active))
    for instruction in compiled.data:
        compact.append(
            instruction.operation,
            [compact_index[compiled.find_bit(wire).index] for wire in instruction.qubits],
            copy=False,
        )
    input_columns = _basis_indices([compact_index[wire] for wire in initial])
    output_logical = [compact_index[wire] for wire in final]
    output_ancillas = sorted(set(range(len(active))) - set(output_logical))
    output_rows = _basis_indices(output_ancillas)[:, None] | _basis_indices(output_logical)
    actual = Operator(compact).data[output_rows[:, :, None], input_columns]
    expected = Operator(source).data

    # Within each classical result, every environment branch must be a scalar
    # times the reference block. This checks the joint post-measurement state
    # on the unmeasured outputs, allowing arbitrary discarded ancilla states.
    mask = sum(1 << wire for wire in measured)
    basis = np.arange(len(expected))
    for outcome in np.unique(basis & mask):
        selected = (basis & mask) == outcome
        reference = expected[selected]
        observed = actual[:, selected]
        coefficients = np.einsum("aoi,oi->a", observed, reference.conj()) / selected.sum()
        if not np.allclose(
            observed, coefficients[:, None, None] * reference,
            atol=_NUMERIC_TOLERANCE, rtol=0,
        ) or not np.isclose(np.vdot(coefficients, coefficients).real, 1, atol=_NUMERIC_TOLERANCE, rtol=0):
            return False
    return True


def validate_compilation(source, compiled, target) -> dict:
    """Return separate conformance, measurement, and semantic check results."""
    result = {
        "status": "partial",
        "target_legality": "not_checked",
        "logical_equivalence": "not_checked",
        "equivalence_method": None,
        "measurement_mapping": "not_checked",
        "detail": None,
    }
    error = _target_error(compiled, target)
    if error is not None:
        return {**result, "status": "failed", "target_legality": "failed", "detail": error}
    result["target_legality"] = "passed"
    try:
        initial, final = _layout_indices(source, compiled)
    except _UnsupportedCircuit as error:
        return {**result, "detail": str(error)}
    except (KeyError, TypeError, ValueError) as error:
        return {**result, "status": "failed", "detail": f"Invalid qubit layout: {error}"}

    try:
        source_body, source_measurement = _unitary_body(source)
        compiled_body, compiled_measurement = _unitary_body(compiled)
    except _UnsupportedCircuit as error:
        return {**result, "detail": str(error)}
    mapped = {bit: final[wire] for bit, wire in source_measurement.items()}
    if source.num_clbits != compiled.num_clbits or mapped != compiled_measurement:
        return {
            **result, "status": "failed", "measurement_mapping": "failed",
            "detail": "Terminal measurements do not preserve the logical-to-classical mapping",
        }
    result["measurement_mapping"] = "passed" if mapped else "not_applicable"

    measured = set(source_measurement.values())
    method = "clifford_generators"
    try:
        equivalent = _clifford_equivalence(source_body, compiled_body, initial, final, measured)
    except QiskitError:
        method = "small_matrix_channel"
        try:
            equivalent = _matrix_equivalence(source_body, compiled_body, initial, final, measured)
        except (_UnsupportedCircuit, QiskitError) as error:
            return {**result, "detail": str(error)}

    return {
        **result,
        "status": "passed" if equivalent else "failed",
        "logical_equivalence": "passed" if equivalent else "failed",
        "equivalence_method": method,
        "detail": None if equivalent else "Compiled circuit changes the ideal logical behavior",
    }
