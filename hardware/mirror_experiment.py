"""Test on real hardware whether calibration-aware layouts raise measured success.

Each benchmark circuit C becomes a mirror circuit, C, then a barrier, then C^-1, then
measurements. Its ideal output is all zeros, so the measured success probability
P(0...0) can be compared across layout configurations and with the predicted
fidelity exp(-NLL) at any width. The barrier stops the optimizer cancelling C
against C^-1.

Three steps, each writing into one run directory:

  prepare  Compile every circuit under every configuration against a target and
           save the circuits, the predicted fidelities and a fixed, shuffled
           submission order. No jobs are sent. With --backend the target is read
           from IBM Quantum (metadata only); with --target-snapshot it is offline.
  submit   Send the prepared circuits with SamplerV2 in one Batch. It prints a
           plan and sends nothing unless --yes is given. This uses QPU time.
  collect  Fetch the finished jobs into measured.json, then score them.
  score    Re-score measured.json without contacting IBM, for example after
           adding T1/T2 with fetch-coherence.
  fetch-coherence
           Save T1/T2 per qubit from the backend's calibration history at the
           time the target was captured (metadata only), as coherence.json.

Predictions use the NLL model in routing_benchmark.metrics: calibrated gate and
readout errors, plus the decoherence of idle qubits when T1/T2 are known.

Dynamical decoupling arms: every compiled circuit is submitted once per arm, by
default with DD off ("dd_off") and with IBM Runtime's DD on ("dd_on"). The arms
share the compiled circuits and alternate job by job inside one Batch, so drift
affects both alike. Scoring reports each arm separately and the paired DD effect,
including whether DD helps more where the predicted idle error is larger.

Configurations are those of benchmark_vf2_glasgow_ibm.build_pipeline, plus
"blind_vf2": stock VF2 compiled against the same target with its error rates
removed but dead qubits and couplers still marked. It is the calibration-blind
control.

Compile against a fresh target shortly before submitting. Calibration changes
daily, and a stale target makes the predicted fidelities and the
calibration-aware layouts stale too.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import json
import math
import random
import resource
import time
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from qiskit import QuantumCircuit, qpy

from routing_benchmark.checkpoints import atomic_write_json, read_json, sha256_file
from routing_benchmark.circuits import FAMILIES, CircuitSpec, build_circuit
from routing_benchmark.metrics import circuit_metrics, error_metrics
from routing_benchmark.target_snapshot import (
    load_target_snapshot,
    snapshot_qubit_properties,
    target_from_json_snapshot,
)
from routing_benchmark.team_benchmark import load_team_benchmark
from routing_benchmark.validation import validate_compilation

REPO = Path(__file__).resolve().parents[1]
TEAM_BENCHMARK = REPO / "benchmark_vf2_glasgow_ibm.py"
BLIND = "blind_vf2"  # stock VF2 without error rates; dead hardware still avoided
DEFAULT_CONFIGS = (BLIND, "vf2_vf2", "vf2_glasgow", "vf2_vf3")
# Families and widths where the layout solvers disagreed on the Nighthawk snapshot
# and whose mirror circuits are shallow enough to leave a measurable signal.
DEFAULT_CIRCUITS = tuple(
    f"{family}:{size}"
    for family in (
        "ring", "graph_state_path", "pauli_two_design_one_layer", "zz_feature_map_linear",
        "efficient_su2_circular", "planted_tree", "star", "excitation_preserving_pairwise",
    )
    for size in (20, 40, 60)
)
MEASURE_REGISTER = "meas"
PROJECT_TAG = "capstone-layout"  # IBM Runtime job tag applied to every submitted job
DD_SEQUENCES = ("XX", "XpXm", "XY4")
LEGACY_ARM = "dd_off"  # runs prepared before DD arms existed were all DD off


def _arms(text: str, sequence: str) -> list[dict]:
    arms = []
    for name in dict.fromkeys(part.strip() for part in text.split(",") if part.strip()):
        if name == "off":
            arms.append({"name": "dd_off", "dynamical_decoupling": False})
        elif name == "on":
            arms.append({"name": "dd_on", "dynamical_decoupling": True, "sequence_type": sequence})
        else:
            raise SystemExit(f"--dd-arms takes off and/or on, not {name!r}")
    if not arms:
        raise SystemExit("--dd-arms needs at least one of off, on")
    return arms


def _manifest_arms(manifest) -> list[dict]:
    return manifest.get("arms") or [{"name": LEGACY_ARM, "dynamical_decoupling": False}]


def _submission_orders(manifest) -> dict[str, list[int]]:
    orders = manifest["submission_order"]
    return orders if isinstance(orders, dict) else {LEGACY_ARM: orders}


def _parse_circuit(text: str) -> tuple[str, int]:
    family, _, width = text.partition(":")
    if family not in FAMILIES or not width.isdecimal():
        raise argparse.ArgumentTypeError(f"Use FAMILY:WIDTH with a family from circuits.FAMILIES, not {text!r}")
    return family, int(width)


def _qpy_bytes(circuit) -> bytes:
    stream = io.BytesIO()
    qpy.dump(circuit, stream)
    return stream.getvalue()


def _blind_target(snapshot: dict):
    """The same device without error rates, except that dead hardware stays marked.

    Errors below 1 are removed (durations kept). Errors of 1 or more stay, so the
    control avoids dead qubits and couplers like any working compiler would. The
    comparison then measures the value of error rates, not of avoiding dead hardware.
    """
    data = json.loads(json.dumps(snapshot))
    for entries in data["operations"].values():
        for entry in entries:
            if entry["error"] is not None and entry["error"] < 1.0:
                entry["error"] = None
    return target_from_json_snapshot(data)


def _mirror(source: QuantumCircuit) -> QuantumCircuit:
    body = source.remove_final_measurements(inplace=False)
    if any(inst.operation.name in {"measure", "reset"} or inst.clbits for inst in body.data):
        raise ValueError("has mid-circuit measurement, reset or classical control")
    unitary = QuantumCircuit(body.num_qubits, name=f"{source.name}_mirror")
    unitary.compose(body, qubits=range(body.num_qubits), inplace=True)
    unitary.barrier()
    unitary.compose(body.inverse(), inplace=True)
    unitary.measure_all(add_bits=True)
    if unitary.cregs[-1].name != MEASURE_REGISTER:
        raise ValueError("unexpected measurement register name")
    return unitary


def _best_estimate(metrics: dict) -> float:
    """Idle-inclusive estimated fidelity when T1/T2 are known, else gate-only."""
    with_idle = metrics.get("estimated_fidelity_with_idle")
    return metrics["estimated_fidelity"] if with_idle is None else with_idle


def _load_target(args):
    team = load_team_benchmark(TEAM_BENCHMARK)
    if args.backend:
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService(name=args.account_name) if args.account_name else QiskitRuntimeService()
        backend = service.backend(args.backend)
        target = backend.target
        snapshot = {
            "backend": backend.name,
            "captured_utc": datetime.now(timezone.utc).isoformat(),
            "target": {**team.snapshot_target(target),
                       "qubit_properties": snapshot_qubit_properties(target)},
        }
        return team, target, snapshot
    target, metadata = load_target_snapshot(args.target_snapshot)
    if args.target_snapshot.suffix == ".json":
        snapshot = read_json(args.target_snapshot)
    else:
        snapshot = {"backend": metadata.get("simulator_name"), "captured_utc": None,
                    "target": {**team.snapshot_target(target),
                               "qubit_properties": snapshot_qubit_properties(target)}}
    return team, target, snapshot


def prepare(args) -> int:
    out: Path = args.output
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds a prepared experiment; choose a fresh --output")
    out.mkdir(parents=True, exist_ok=True)
    configs = tuple(args.configs.split(","))
    team = load_team_benchmark(TEAM_BENCHMARK)
    known = team.CONFIGS + team.VF3_CONFIGS + team.VF3_STANDARD_CONFIGS
    unknown = [c for c in configs if c != BLIND and c not in known]
    if unknown:
        raise SystemExit(f"Unknown configurations: {unknown}")

    team, target, snapshot = _load_target(args)
    atomic_write_json(out / "target.json", snapshot)
    blind_target = _blind_target(snapshot["target"]) if BLIND in configs else None

    unique: list[QuantumCircuit] = []
    unique_index: dict[str, int] = {}
    entries, skipped = [], []
    for family, size in dict.fromkeys(args.circuit or map(_parse_circuit, DEFAULT_CIRCUITS)):
        label = f"{family}:{size}"
        try:
            mirror = _mirror(build_circuit(CircuitSpec(family, size, args.circuit_seed), target))
        except Exception as error:  # noqa: BLE001 - recorded and reported
            skipped.append({"circuit": label, "reason": f"mirror: {error}"})
            print(f"skip    {label:40} cannot mirror: {error}")
            continue
        compiled_by_config, cost = {}, {}
        logical = circuit_metrics(mirror)
        for config in configs:
            wall, cpu = time.perf_counter(), time.process_time()
            pipeline = (
                team.build_pipeline(blind_target, args.compiler_seed, "vf2_vf2") if config == BLIND
                else team.build_pipeline(target, args.compiler_seed, config)
            )
            compiled = pipeline.run(mirror, num_processes=1)
            cost[config] = {"compile_seconds": time.perf_counter() - wall,
                            "compile_cpu_seconds": time.process_time() - cpu,
                            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
            check = validate_compilation(mirror, compiled, target)
            if check["status"] == "failed":
                raise RuntimeError(f"{label} {config} failed validation: {check.get('detail')}")
            compiled_by_config[config] = compiled

        predicted = {c: error_metrics(compiled, target) for c, compiled in compiled_by_config.items()}
        best = max(_best_estimate(p) for p in predicted.values())
        if best < args.min_predicted_fidelity:
            skipped.append({"circuit": label, "reason": f"best predicted fidelity {best:.3g} below threshold"})
            print(f"skip    {label:40} best predicted fidelity {best:.3g}")
            continue

        for config, compiled in compiled_by_config.items():
            # One name per circuit, so configurations that compile identically share one submission.
            compiled.name = f"{family}_{size}"
            digest = hashlib.sha256(_qpy_bytes(compiled)).hexdigest()
            if digest not in unique_index:
                unique_index[digest] = len(unique)
                unique.append(compiled)
            layout = compiled.layout.initial_index_layout(filter_ancillas=True) if compiled.layout else None
            metrics = circuit_metrics(compiled)
            entries.append({
                "circuit": label, "family": family, "size": size, "config": config,
                "unique_index": unique_index[digest], "qpy_sha256": digest,
                "num_measured": mirror.num_clbits,
                "predicted": predicted[config],
                "two_qubit_gates": metrics["two_qubit_gates"], "depth": metrics["depth"],
                "operations": metrics.get("operations"),
                "logical_two_qubit_gates": logical["two_qubit_gates"], "logical_depth": logical["depth"],
                "logical_operations": logical.get("operations"),
                **cost[config],
                "initial_layout": layout,
            })
        line = "  ".join(f"{c}={_best_estimate(predicted[c]):.3f}" for c in configs)
        print(f"keep    {label:40} predicted {line}")

    with (out / "circuits.qpy").open("wb") as stream:
        qpy.dump(unique, stream)

    arms = _arms(args.dd_arms, args.dd_sequence)
    orders = {}
    for offset, arm in enumerate(arms):
        order = [index for index in range(len(unique)) for _ in range(args.repeats)]
        random.Random(args.order_seed + offset).shuffle(order)
        orders[arm["name"]] = order
    manifest = {
        "schema": "mirror-experiment-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": snapshot.get("backend"),
        "target_captured_utc": snapshot.get("captured_utc"),
        "target_sha256": sha256_file(out / "target.json"),
        "circuits_sha256": sha256_file(out / "circuits.qpy"),
        "configs": list(configs), "compiler_seed": args.compiler_seed, "circuit_seed": args.circuit_seed,
        "shots": args.shots, "repeats": args.repeats, "order_seed": args.order_seed,
        "min_predicted_fidelity": args.min_predicted_fidelity,
        "arms": arms, "submission_order": orders, "entries": entries, "skipped": skipped,
    }
    atomic_write_json(out / "manifest.json", manifest)
    total = sum(len(order) for order in orders.values())
    print(f"\n{len(entries)} circuit/config pairs, {len(unique)} distinct compiled circuits, "
          f"{len(arms)} arm(s) ({', '.join(a['name'] for a in arms)}): {total} submissions x {args.shots} shots. "
          f"Prepared in {out}. Nothing was submitted.")
    return 0


def _load_prepared(out: Path):
    manifest = read_json(out / "manifest.json")
    if sha256_file(out / "circuits.qpy") != manifest["circuits_sha256"]:
        raise SystemExit("circuits.qpy changed after prepare")
    with (out / "circuits.qpy").open("rb") as stream:
        circuits = qpy.load(stream)
    return manifest, circuits


def _service(args):
    from qiskit_ibm_runtime import QiskitRuntimeService

    return QiskitRuntimeService(name=args.account_name) if args.account_name else QiskitRuntimeService()


def submit(args) -> int:
    out: Path = args.output
    manifest, circuits = _load_prepared(out)
    if (out / "jobs.json").exists():
        raise SystemExit(f"{out}/jobs.json exists: this experiment was already submitted")
    arms = _manifest_arms(manifest)
    orders = _submission_orders(manifest)
    per_arm = {
        arm["name"]: [orders[arm["name"]][i:i + args.max_circuits_per_job]
                      for i in range(0, len(orders[arm["name"]]), args.max_circuits_per_job)]
        for arm in arms
    }
    # Alternate arms job by job (off, on, off, on, ...) so drift during the batch hits both alike.
    chunks = [(arm["name"], per_arm[arm["name"]][i])
              for i in range(max(len(c) for c in per_arm.values()))
              for arm in arms if i < len(per_arm[arm["name"]])]
    created = datetime.fromisoformat(manifest["created_utc"])
    age_hours = (datetime.now(timezone.utc) - created).total_seconds() / 3600
    print(f"Backend {manifest['backend']}; target captured {manifest['target_captured_utc']}; "
          f"prepared {age_hours:.1f} h ago")
    for arm in arms:
        order = orders[arm["name"]]
        dd = f"DD on ({arm.get('sequence_type')})" if arm["dynamical_decoupling"] else "DD off"
        print(f"  {arm['name']:7} {dd:15} {len(order)} circuits x {manifest['shots']} shots "
              f"in {len(per_arm[arm['name']])} job(s), {len(set(order))} distinct circuits")
    total = sum(len(chunk) for _, chunk in chunks)
    print(f"Job tag: {args.job_tag}")
    print(f"Total {total} circuits x {manifest['shots']} shots = {total * manifest['shots']:,} shots "
          f"in {len(chunks)} job(s); configs {manifest['configs']}")
    if age_hours > args.max_age_hours:
        print(f"WARNING: prepared more than {args.max_age_hours} h ago. Calibration has probably changed; "
              "re-run prepare against the live backend.")
    if not args.yes:
        print("Dry run: nothing submitted. Add --yes to send these jobs and use QPU time.")
        return 0

    from qiskit_ibm_runtime import Batch, SamplerV2

    backend = _service(args).backend(manifest["backend"])
    jobs = []
    with Batch(backend=backend) as batch:
        samplers = {}
        for arm in arms:
            sampler = SamplerV2(mode=batch)
            sampler.options.default_shots = manifest["shots"]
            sampler.options.dynamical_decoupling.enable = arm["dynamical_decoupling"]
            if arm["dynamical_decoupling"]:
                sampler.options.dynamical_decoupling.sequence_type = arm["sequence_type"]
            sampler.options.twirling.enable_gates = False
            sampler.options.twirling.enable_measure = False
            sampler.options.environment.job_tags = [args.job_tag]
            samplers[arm["name"]] = sampler
        for arm_name, chunk in chunks:
            job = samplers[arm_name].run([circuits[index] for index in chunk])
            jobs.append({"job_id": job.job_id(), "arm": arm_name, "unique_indices": chunk})
            print(f"submitted {job.job_id()} [{arm_name}] ({len(chunk)} circuits)")
            atomic_write_json(out / "jobs.json", {
                "backend": manifest["backend"], "batch_id": batch.session_id, "job_tag": args.job_tag,
                "submitted_utc": datetime.now(timezone.utc).isoformat(), "jobs": jobs,
            })
    return 0


def _rank(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def _spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = _rank(x), _rank(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return sxy / (sx * sy) if sx and sy else None


def collect(args) -> int:
    out: Path = args.output
    manifest, _ = _load_prepared(out)
    jobs = read_json(out / "jobs.json")
    service = _service(args)

    measured: dict[str, dict[int, list[float]]] = {}
    raw_counts: dict[str, dict[int, list[dict]]] = {}
    width = {e["unique_index"]: e["num_measured"] for e in manifest["entries"]}
    for record in jobs["jobs"]:
        job = service.job(record["job_id"])
        status = str(job.status())
        if "DONE" not in status.upper():
            raise SystemExit(f"Job {record['job_id']} is {status}; collect again later")
        result = job.result()
        for index, pub in zip(record["unique_indices"], result):
            counts = getattr(pub.data, MEASURE_REGISTER).get_counts()
            shots = sum(counts.values())
            arm = measured.setdefault(record.get("arm", LEGACY_ARM), {})
            arm.setdefault(index, []).append(counts.get("0" * width[index], 0) / shots)
            raw_counts.setdefault(record.get("arm", LEGACY_ARM), {}).setdefault(index, []).append(counts)
    atomic_write_json(out / "counts.json", {
        arm: {str(index): values for index, values in sorted(by_index.items())}
        for arm, by_index in raw_counts.items()
    })
    atomic_write_json(out / "measured.json", {
        "job_ids": [record["job_id"] for record in jobs["jobs"]],
        "success_by_arm": {
            arm: {str(index): values for index, values in sorted(by_index.items())}
            for arm, by_index in measured.items()
        },
    })
    return score(args)


class _TargetBackend:
    """Minimal BackendV2 around a saved Target, so Aer can build its noise model from it."""

    def __new__(cls, target):
        from qiskit.providers import BackendV2, Options

        class TargetBackend(BackendV2):
            def __init__(self, inner):
                super().__init__(name="calibration-snapshot")
                self._inner = inner

            @property
            def target(self):
                return self._inner

            @property
            def max_circuits(self):
                return None

            @classmethod
            def _default_options(cls):
                return Options()

            def run(self, *args, **kwargs):
                raise NotImplementedError

        return TargetBackend(target)


def _with_idle_delays(circuit, target):
    """Schedule ALAP and pad idle time with delays, on the qubits the circuit uses only.

    Aer applies T1/T2 relaxation to delays, so the simulation sees the same idle periods as
    the idle term of the NLL model. Delays on unused qubits are dropped, so Aer can still
    truncate the 120-qubit device to the active qubits.
    """
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay

    active = {circuit.find_bit(q).index for inst in circuit.data
              if inst.operation.name not in ("barrier", "delay") for q in inst.qubits}
    padded = PassManager([ALAPScheduleAnalysis(target=target), PadDelay(target=target)]).run(circuit)
    kept = padded.copy_empty_like()
    for inst in padded.data:
        if inst.operation.name == "delay" and padded.find_bit(inst.qubits[0]).index not in active:
            continue
        kept.append(inst)
    return kept, len(active)


def simulate(args) -> int:
    """Noisy Aer simulation of the prepared circuits up to --max-width qubits.

    The noise model comes from the same calibration the circuits were compiled against
    (gate and readout errors, gate durations, T1/T2), so simulated and measured success
    refer to identical compiled circuits. Resumable: results are saved after each circuit.
    """
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    out: Path = args.output
    manifest, circuits = _load_prepared(out)
    target = _scoring_target(out)
    configs = set(args.configs.split(",")) if args.configs else set(manifest["configs"])
    wanted = sorted({e["unique_index"] for e in manifest["entries"]
                     if e["size"] <= args.max_width and e["config"] in configs})
    path = out / "simulated.json"
    done = read_json(path) if path.is_file() else {}
    settings = {"shots": args.shots, "method": args.method, "idle_delays": not args.no_idle,
                "seed": args.seed}
    if done and done.get("settings") != settings:
        raise SystemExit(f"{path} was made with {done.get('settings')}; use the same settings or delete it")
    done.setdefault("settings", settings)
    results = done.setdefault("circuits", {})

    wall, cpu = time.perf_counter(), time.process_time()
    noise_model = NoiseModel.from_backend(_TargetBackend(target))
    done["noise_model_seconds"] = time.perf_counter() - wall
    done["noise_model_cpu_seconds"] = time.process_time() - cpu
    simulator = AerSimulator(noise_model=noise_model, method=args.method)
    width = {e["unique_index"]: e["num_measured"] for e in manifest["entries"]}
    import platform
    done["environment"] = {"machine": platform.machine(), "processor": platform.processor(),
                           "cpus": os.cpu_count()}

    todo = [i for i in wanted if str(i) not in results]
    print(f"{len(wanted)} circuits up to {args.max_width} qubits; {len(todo)} to simulate "
          f"({args.shots} shots, {args.method}, idle delays {'off' if args.no_idle else 'on'})")
    for index in todo:
        circuit = circuits[index]
        if args.no_idle:
            run_circuit = circuit
            active = len({circuit.find_bit(q).index for inst in circuit.data
                          if inst.operation.name not in ("barrier", "delay") for q in inst.qubits})
        else:
            run_circuit, active = _with_idle_delays(circuit, target)
        wall, cpu = time.perf_counter(), time.process_time()
        result = simulator.run(run_circuit, shots=args.shots, seed_simulator=args.seed + index).result()
        elapsed, cpu_used = time.perf_counter() - wall, time.process_time() - cpu
        counts = result.get_counts()
        metadata = result.results[0].metadata
        results[str(index)] = {
            "active_qubits": active,
            "success": counts.get("0" * width[index], 0) / args.shots,
            "counts": counts,
            "wall_seconds": elapsed,
            "cpu_seconds": cpu_used,
            "required_memory_mb": metadata.get("required_memory_mb"),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "method": metadata.get("method"),
        }
        atomic_write_json(path, done)
        print(f"  [{index:3}] {circuit.name:40} {active:3} qubits  success {results[str(index)]['success']:.3f}  "
              f"{elapsed:7.1f} s wall  {cpu_used:7.1f} s CPU")

    _write_simulation_table(out, manifest, results)
    return 0


def _write_simulation_table(out: Path, manifest, results) -> None:
    measured = {}
    if (out / "measured.json").is_file():
        raw = read_json(out / "measured.json")
        by_arm = raw.get("success_by_arm") or {LEGACY_ARM: raw["success_by_unique_index"]}
        measured = {arm: {int(k): statistics.fmean(v) for k, v in values.items() if v}
                    for arm, values in by_arm.items()}
    rows = []
    for entry in manifest["entries"]:
        sim = results.get(str(entry["unique_index"]))
        if sim is None:
            continue
        row = {
            "circuit": entry["circuit"], "family": entry["family"], "size": entry["size"],
            "config": entry["config"], "unique_index": entry["unique_index"],
            "active_qubits": sim["active_qubits"],
            "predicted_fidelity": entry["predicted"]["estimated_fidelity"],
            "predicted_fidelity_with_idle": entry["predicted"].get("estimated_fidelity_with_idle"),
            "simulated_success": sim["success"],
            "sim_wall_seconds": sim["wall_seconds"], "sim_cpu_seconds": sim["cpu_seconds"],
            "sim_memory_mb": sim["required_memory_mb"],
        }
        for arm, values in measured.items():
            row[f"measured_{arm}"] = values.get(entry["unique_index"])
        rows.append(row)
    if rows:
        with (out / "simulation.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {out / 'simulation.csv'} ({len(rows)} rows)")


def fetch_coherence(args) -> int:
    """Save T1/T2 per qubit from the calibration in force when the target was captured."""
    out: Path = args.output
    manifest = read_json(out / "manifest.json")
    when = datetime.fromisoformat(args.datetime or manifest["target_captured_utc"])
    backend = _service(args).backend(manifest["backend"])
    target = backend.target_history(datetime=when)
    properties = snapshot_qubit_properties(target)
    if not properties:
        raise SystemExit("The backend returned no qubit properties for that time")
    atomic_write_json(out / "coherence.json", {
        "backend": manifest["backend"], "requested_utc": when.isoformat(),
        "qubit_properties": properties,
    })
    t1 = [p["t1"] for p in properties if p and p.get("t1")]
    print(f"Saved T1/T2 for {len(t1)} qubits (median T1 {statistics.median(t1) * 1e6:.0f} us) to {out / 'coherence.json'}")
    return 0


def _scoring_target(out: Path):
    snapshot = read_json(out / "target.json")["target"]
    coherence = out / "coherence.json"
    if not snapshot.get("qubit_properties") and coherence.is_file():
        snapshot = {**snapshot, "qubit_properties": read_json(coherence)["qubit_properties"]}
    return target_from_json_snapshot(snapshot)


def _agreement(rows, by_circuit, baseline, key):
    """How well a prediction ranks circuits, and orders layouts of the same circuit."""
    scored = [r for r in rows if r["measured_success"] is not None and r[key] is not None]
    predicted_gaps, measured_gaps = [], []
    for group in by_circuit.values():
        base = group.get(baseline)
        if base is None or base[key] is None or base["measured_success"] is None:
            continue
        for config, row in group.items():
            if config == baseline or row[key] is None or row["measured_success"] is None:
                continue
            if abs(row[key] - base[key]) > 1e-9:
                predicted_gaps.append(row[key] - base[key])
                measured_gaps.append(row["measured_success"] - base["measured_success"])
    ratios = [r["measured_success"] / r[key] for r in scored if r[key] > 0.02]
    return {
        "spearman_predicted_vs_measured": _spearman(
            [r[key] for r in scored], [r["measured_success"] for r in scored]),
        "layout_pairs": len(predicted_gaps),
        "layout_pairs_sign_agreement": (
            sum((p > 0) == (m > 0) for p, m in zip(predicted_gaps, measured_gaps)) / len(predicted_gaps)
            if predicted_gaps else None),
        "layout_gap_correlation": (
            statistics.correlation(predicted_gaps, measured_gaps) if len(predicted_gaps) > 2 else None),
        "median_measured_over_predicted": statistics.median(ratios) if ratios else None,
    }


def score(args) -> int:
    out: Path = args.output
    manifest, circuits = _load_prepared(out)
    raw = read_json(out / "measured.json")
    by_arm = raw.get("success_by_arm") or {LEGACY_ARM: raw["success_by_unique_index"]}
    measured = {arm: {int(k): v for k, v in values.items()} for arm, values in by_arm.items()}
    arm_names = [arm["name"] for arm in _manifest_arms(manifest) if arm["name"] in measured]
    target = _scoring_target(out)
    metrics = [error_metrics(circuit, target) for circuit in circuits]
    has_idle = any(m["idle_nll"] is not None for m in metrics)

    rows = []
    for arm, entry in ((arm, entry) for arm in arm_names for entry in manifest["entries"]):
        samples = measured[arm].get(entry["unique_index"], [])
        m = metrics[entry["unique_index"]]
        rows.append({
            "arm": arm,
            "circuit": entry["circuit"], "family": entry["family"], "size": entry["size"],
            "config": entry["config"], "unique_index": entry["unique_index"],
            "predicted_fidelity": m["estimated_fidelity"],
            "predicted_fidelity_with_idle": m["estimated_fidelity_with_idle"],
            "predicted_nll": m["nll"],
            "idle_nll": m["idle_nll"],
            "circuit_duration_us": m["circuit_duration_seconds"] * 1e6,
            "dead_operations": m["dead_operation_count"],
            "two_qubit_gates": entry["two_qubit_gates"],
            "measured_success": statistics.fmean(samples) if samples else None,
            "measured_success_stdev": statistics.stdev(samples) if len(samples) > 1 else None,
            "repeats": len(samples),
        })
    with (out / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    configs = manifest["configs"]
    baseline = "vf2_vf2" if "vf2_vf2" in configs else configs[0]
    summary = {"baseline": baseline, "idle_term_available": has_idle, "arms": {}}
    for arm in arm_names:
        arm_rows = [r for r in rows if r["arm"] == arm]
        summary["arms"][arm] = _summarize_arm(arm_rows, configs, baseline, has_idle)
    if "dd_off" in arm_names and "dd_on" in arm_names:
        summary["dd_effect"] = _dd_effect(rows)
    atomic_write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def _dd_effect(rows) -> dict:
    """Paired DD-on minus DD-off success for each distinct compiled circuit."""
    success = {}
    for row in rows:
        if row["measured_success"] is not None:
            success[(row["arm"], row["unique_index"])] = row
    pairs = []
    for (arm, index), off in success.items():
        on = success.get(("dd_on", index))
        if arm == "dd_off" and on is not None:
            pairs.append((on["measured_success"] - off["measured_success"], off))
    gains = [g for g, _ in pairs]
    with_idle = [(g, off["idle_nll"]) for g, off in pairs if off["idle_nll"] is not None]
    signal = [(g, off) for g, off in pairs if off["measured_success"] >= 0.01]
    return {
        "distinct_circuits": len(pairs),
        "mean_success_dd_on_minus_off": statistics.fmean(gains) if gains else None,
        "median_success_dd_on_minus_off": statistics.median(gains) if gains else None,
        "dd_on_better": sum(g > 0 for g in gains),
        "dd_on_worse": sum(g < 0 for g in gains),
        # DD should help most where qubits sit idle longest.
        "spearman_gain_vs_predicted_idle_nll": _spearman([i for _, i in with_idle], [g for g, _ in with_idle]),
        "median_success_ratio_on_over_off": (
            statistics.median((g + off["measured_success"]) / off["measured_success"] for g, off in signal)
            if signal else None),
    }


def _summarize_arm(rows, configs, baseline, has_idle) -> dict:
    by_circuit: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_circuit.setdefault(row["circuit"], {})[row["config"]] = row
    summary = {"configs": {}}
    for config in configs:
        scored = [r for r in rows if r["config"] == config and r["measured_success"] is not None]
        paired = [
            group[config]["measured_success"] - group[baseline]["measured_success"]
            for group in by_circuit.values()
            if config in group and baseline in group
            and group[config]["measured_success"] is not None and group[baseline]["measured_success"] is not None
        ]
        summary["configs"][config] = {
            "circuits": len(scored),
            "mean_measured_success": statistics.fmean(r["measured_success"] for r in scored) if scored else None,
            "mean_predicted_fidelity": statistics.fmean(r["predicted_fidelity"] for r in scored) if scored else None,
            "mean_predicted_fidelity_with_idle": (
                statistics.fmean(with_idle) if (with_idle := [
                    r["predicted_fidelity_with_idle"] for r in scored
                    if r["predicted_fidelity_with_idle"] is not None]) else None),
            f"mean_success_minus_{baseline}": statistics.fmean(paired) if paired else None,
            f"wins_vs_{baseline}": sum(d > 0 for d in paired),
            f"losses_vs_{baseline}": sum(d < 0 for d in paired),
        }
    summary["model_gate_only"] = _agreement(rows, by_circuit, baseline, "predicted_fidelity")
    if has_idle:
        summary["model_with_idle"] = _agreement(rows, by_circuit, baseline, "predicted_fidelity_with_idle")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--account-name", help="Saved IBM Runtime account name, if not the default")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Compile mirror circuits. Sends no jobs.")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--backend", help="Read the live target of this IBM backend (metadata only)")
    source.add_argument("--target-snapshot", type=Path, help="Offline target: JSON snapshot or trusted pickle")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--circuit", type=_parse_circuit, action="append",
                   help="FAMILY:WIDTH; repeat to select several. Defaults to a fixed 24-circuit set.")
    p.add_argument("--configs", default=",".join(DEFAULT_CONFIGS))
    p.add_argument("--compiler-seed", type=int, default=42)
    p.add_argument("--circuit-seed", type=int, default=2026)
    p.add_argument("--min-predicted-fidelity", type=float, default=0.02,
                   help="Drop a circuit when no configuration predicts at least this success rate")
    p.add_argument("--shots", type=int, default=4000)
    p.add_argument("--repeats", type=int, default=2, help="Submissions of each distinct circuit, for drift")
    p.add_argument("--order-seed", type=int, default=2026)
    p.add_argument("--dd-arms", default="off,on",
                   help="Dynamical decoupling arms to run: off, on, or off,on (default). Each arm repeats every circuit")
    p.add_argument("--dd-sequence", choices=DD_SEQUENCES, default="XX",
                   help="IBM Runtime DD sequence for the 'on' arm (default XX, Runtime's default)")
    p.set_defaults(func=prepare)

    s = sub.add_parser("submit", help="Send prepared circuits. Dry run unless --yes.")
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--yes", action="store_true", help="Actually submit and use QPU time")
    s.add_argument("--max-circuits-per-job", type=int, default=100)
    s.add_argument("--max-age-hours", type=float, default=6.0)
    s.add_argument("--job-tag", default=PROJECT_TAG, help="IBM Runtime tag applied to every job")
    s.set_defaults(func=submit)

    c = sub.add_parser("collect", help="Fetch finished jobs and score them")
    c.add_argument("--output", type=Path, required=True)
    c.set_defaults(func=collect)

    r = sub.add_parser("score", help="Re-score measured.json offline")
    r.add_argument("--output", type=Path, required=True)
    r.set_defaults(func=score)

    m = sub.add_parser("simulate", help="Noisy Aer simulation of prepared circuits (classical only)")
    m.add_argument("--output", type=Path, required=True)
    m.add_argument("--max-width", type=int, default=20)
    m.add_argument("--configs", default=None, help="Comma-separated configs; default all prepared")
    m.add_argument("--shots", type=int, default=1000)
    m.add_argument("--method", default="statevector")
    m.add_argument("--seed", type=int, default=2026)
    m.add_argument("--no-idle", action="store_true", help="Do not pad idle time with delays")
    m.set_defaults(func=simulate)

    f = sub.add_parser("fetch-coherence", help="Save historical T1/T2 for the prepared target (metadata only)")
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--datetime", help="ISO time; defaults to when the target was captured")
    f.set_defaults(func=fetch_coherence)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
