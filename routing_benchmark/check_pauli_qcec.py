"""Independently check the prior 200-qubit Pauli initial-layout results with MQT QCEC."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from .checkpoints import atomic_write_json, read_json


FAMILIES = {
    1: "pauli_two_design_one_layer",
    50: "pauli_two_design_quarter_depth",
    200: "pauli_two_design",
}
BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark_vf2_glasgow_ibm.py"


def _check(repetitions: int, algorithm: str, method: str, deadline: float, mutate: bool, reference: Path | None) -> None:
    from mqt import qcec
    from qiskit import QuantumCircuit, qpy

    from .circuits import CircuitSpec, build_circuit
    from .metrics import circuit_metrics
    from .target_snapshot import make_heavy_hex_target
    from .team_benchmark import load_team_benchmark

    family = FAMILIES[repetitions]
    target = make_heavy_hex_target(11)
    source = build_circuit(CircuitSpec(family, 200, 2026), target)
    team = load_team_benchmark(BENCHMARK)
    compiled = team.build_pipeline(target, 42, f"{algorithm}_vf2").run(source, num_processes=1)

    initial = compiled.layout.initial_index_layout(filter_ancillas=True)
    final = compiled.layout.final_index_layout(filter_ancillas=True)
    if len(initial) != source.num_qubits or len(set(initial)) != len(initial) or initial != final:
        raise ValueError("This verifier requires identical, injective initial and final logical maps")

    physical_to_logical = {physical: logical for logical, physical in enumerate(initial)}
    logical = QuantumCircuit(source.num_qubits, global_phase=compiled.global_phase)
    for instruction in compiled.data:
        if instruction.operation.name == "barrier":
            continue
        wires = [physical_to_logical[compiled.find_bit(qubit).index] for qubit in instruction.qubits]
        logical.append(instruction.operation, wires)
    if mutate:
        logical.x(0)

    source_qpy = io.BytesIO()
    qpy.dump(source, source_qpy)
    source_hash = hashlib.sha256(source_qpy.getvalue()).hexdigest()
    final_metrics = circuit_metrics(compiled)
    prior_case = None
    if reference is not None:
        (prior_file,) = (reference / "cases").glob(f"initial__{family}__q200__{algorithm}__seed42__*.json")
        prior = read_json(prior_file)
        if source_hash != prior["source_qpy_sha256"] or final_metrics != prior["final_metrics"]:
            raise ValueError("Regenerated circuit differs from the saved source hash or final metrics")
        prior_case = prior_file.name

    print(json.dumps({
        "input_depth": source.depth(),
        "source_qpy_sha256": source_hash,
        "final_metrics": final_metrics,
        "prior_case": prior_case,
        "logical_output_width": logical.num_qubits,
        "qiskit_version": version("qiskit"),
        "qcec_version": version("mqt-qcec"),
        "mqt_core_version": version("mqt-core"),
    }), flush=True)
    result = qcec.verify(source, logical, method=method, timeout=deadline, parallel=False, nthreads=1)
    print(json.dumps({"verdict": str(result.equivalence)}), flush=True)


def _run_case(case: tuple[int, str, bool], method: str, deadline: float, reference: Path | None) -> dict:
    repetitions, algorithm, mutate = case
    result = {
        "family": FAMILIES[repetitions],
        "repetitions": repetitions,
        "algorithm": algorithm,
        "mutated": mutate,
        "method": method,
        "process_timeout_seconds": deadline,
    }
    command = [
        sys.executable, "-m", __spec__.name, "--method", method, "--timeout", str(deadline),
        "--check-case", str(repetitions), algorithm, str(int(mutate)),
    ]
    if reference is not None:
        command.extend(["--reference-run", str(reference)])
    environment = {
        **os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    }
    try:
        proc = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=deadline)
    except subprocess.TimeoutExpired as error:
        output = error.stdout.decode(errors="replace") if error.stdout else ""
        status = {"verdict": "process_timeout"}
    else:
        output = proc.stdout
        status = {"verdict": "process_failed", "stderr": proc.stderr} if proc.returncode else {}

    for line in output.splitlines():
        try:
            result.update(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {**result, **status}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("alternating", "zx"), default="alternating")
    parser.add_argument("--repetitions", type=int, choices=tuple(FAMILIES), nargs="+", default=list(FAMILIES))
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--reference-run", type=Path, help="Optional saved seed-42 run whose metrics must match")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-case", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.check_case:
        reps, algorithm, mutate = args.check_case
        _check(int(reps), algorithm, args.method, args.timeout, mutate == "1", args.reference_run)
        return
    if args.output is None:
        parser.error("--output is required")

    cases = [(reps, algorithm, False) for reps in args.repetitions for algorithm in ("vf2", "glasgow")]
    if args.negative_control:
        cases.insert(0, (1, "glasgow", True))

    completed = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = executor.map(lambda case: _run_case(case, args.method, args.timeout, args.reference_run), cases)
        for result in pending:
            completed.append(result)
            atomic_write_json(args.output, completed)
            print(result["family"], result["algorithm"], result["mutated"], result["verdict"])


if __name__ == "__main__":
    main()
