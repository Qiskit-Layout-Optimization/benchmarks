# Running the hardware simulation

The noisy simulation runs the compiled mirror circuits of a hardware experiment on
Qiskit Aer instead of the quantum computer. Its noise model comes from the same
calibration snapshot the circuits were compiled against: gate and readout errors,
gate durations, and per-qubit T1 and T2. Idle periods are padded with delays, so
qubits also relax while they wait. This is the simulation in the report's "Noisy
Simulation and Shot Scaling" section.

Everything here runs on your own machine. It needs no IBM Quantum account and sends
nothing to IBM.

## Requirements

- Python 3.12
- Qiskit
- Numpy
- Aer

## Install

From the repository root (the folder with `README.md`):

```sh
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt qiskit-aer==0.17.0 scipy==1.18.0 python-dateutil==2.9.0.post0
python -c "import qiskit, qiskit_aer; print(qiskit.__version__, qiskit_aer.__version__)"
```

## Re-run the report's simulation (run D)

`report/results-bundle/hw-mirror-scaling-202612092252` holds run D's compiled circuits
(`circuits.qpy.gz`), the calibration snapshot they were compiled against
(`target.json`), and the report's simulation results. Work on a copy in `results/`,
which Git ignores, so the bundle stays unchanged:

```sh
mkdir -p results
cp -r report/results-bundle/hw-mirror-scaling-202612092252 results/sim-run-d
gunzip results/sim-run-d/circuits.qpy.gz
mv results/sim-run-d/simulated.json results/sim-run-d/simulated.report.json
rm results/sim-run-d/simulation.csv
python -m hardware.mirror_experiment simulate --output results/sim-run-d --max-width 12
```

`simulate` skips circuits that are already in `simulated.json`, so the report's copy is
moved aside first. `--max-width 12` simulates only the 10- and 12-qubit circuits, a
quick check. Leave it out to simulate all 43 distinct circuits of 10 to 20 qubits, as
the report did. Results are saved after every circuit, so an interrupted run continues
where it stopped when you repeat the command.

The other defaults match the report: 1,000 shots, the statevector method, idle delays
on, and seed 2026 (circuit *i* uses seed 2026 + *i*).

`simulate` writes two files to the run folder:

- `simulated.json`: for each distinct circuit, the number of active qubits, the
  simulated success P(0…0), the counts, and the wall time, CPU time, and memory.
- `simulation.csv`: one row per circuit and layout configuration, with the predicted
  fidelity (gate errors only, and with idle decoherence), the simulated success, and
  the success measured on hardware with dynamical decoupling off and on.

To compare with the report's results:

```sh
python - <<'EOF'
import json
new = json.load(open("results/sim-run-d/simulated.json"))["circuits"]
old = json.load(open("results/sim-run-d/simulated.report.json"))["circuits"]
same = sum(new[k]["counts"] == old[k]["counts"] for k in new)
print(f"{same} of {len(new)} circuits match the report's counts exactly")
EOF
```

### Shot scaling

The hardware counts are archived in `counts.json.gz`. With them unzipped,
`shot_scaling` resamples both the hardware and the simulated counts at 25 to 4,000
shots and compares the spread with the binomial prediction:

```sh
gunzip results/sim-run-d/counts.json.gz
python -m hardware.shot_scaling results/sim-run-d
```

It writes `shot_scaling.csv` and `shot_scaling_summary.json` to the run folder.

## Simulate new circuits

`prepare` compiles mirror circuits against a saved calibration snapshot. With
`--target-snapshot` it runs offline and sends nothing. Use the snapshot that includes
T1 and T2, so that the simulation models idle relaxation:

```sh
python -m hardware.mirror_experiment prepare \
  --target-snapshot targets/ibm_rensselaer-20261123-coherence.json \
  --configs blind_vf2,vf2_vf2 \
  --circuit ring:10 --circuit planted_tree:12 \
  --output results/sim-new
python -m hardware.mirror_experiment simulate --output results/sim-new
```

## `simulate` options

| Option | Default | Meaning |
|---|---|---|
| `--max-width N` | 20 | Simulate only circuits of at most N qubits. |
| `--configs A,B` | all prepared | Simulate only these layout configurations. |
| `--shots N` | 1000 | Shots per circuit. |
| `--method M` | `statevector` | Aer simulation method. |
| `--seed N` | 2026 | Base seed; circuit *i* uses N + *i*. |
| `--no-idle` | off | Do not pad idle periods with delays. |

To change `--shots`, `--method`, `--seed`, or `--no-idle` for a folder that already has
results, delete its `simulated.json` or use a fresh copy: `simulate` refuses to mix
settings in one file.
