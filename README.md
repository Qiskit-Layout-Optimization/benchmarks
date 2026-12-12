# Quantum circuit layout and routing benchmarks

This repository compares compiler passes on reproducible circuit inputs and
Qiskit targets. The benchmark compiles offline and writes one resumable checkpoint
per case. Circuit files live in a local data directory and are generated or
downloaded separately.

## Setup

From the repository root, use Python 3.14 and the pinned SDK dependencies:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Compare routing algorithms

This example compares Qiskit’s `sabre`, `basic`, and `lookahead` routers on the
same input, target, initial physical layout, and compiler seed. The first router
listed is the baseline. Other installed Qiskit routing-stage plugins can be
selected by entry-point name.

```sh
python -m routing_benchmark.runner \
  --synthetic-heavy-hex 3 --circuit star:8 \
  --routing-methods sabre,basic,lookahead --compiler-seed 42 --validate \
  --output results/router-smoke
python -m routing_benchmark.analyze results/router-smoke
```

See `results/router-smoke/routing_comparisons.csv` for paired differences. The
explicit SWAP delta measures the change across the routing stage. Routers that
emit swaps already decomposed into native gates can affect the native gate
count without increasing this explicit SWAP count.

### Compare VF2 and Glasgow layouts

The layout experiment switches either the initial-layout or post-layout solver
in the existing benchmark pipeline and uses LightSABRE for routing. To build
the Glasgow plugin, install Git, CMake 3.21 or later, a C++20 compiler, and GMP
with its development headers. From the active venv and repository root:

```sh
python -m pip install setuptools==84.2.1
mkdir -p .deps
git clone https://github.com/Qiskit-Layout-Optimization/glasgow-subgraph-solver.git .deps/glasgow-subgraph-solver
git clone https://github.com/Qiskit-Layout-Optimization/plugins.git .deps/plugins
git -C .deps/glasgow-subgraph-solver checkout --detach 6f3e7e4e34ac5ddec867aeec1c9e52aeb19f9b1c
git -C .deps/plugins checkout --detach eeef61cef6e4d795316cfe5dbf987a104c8e17b9
cmake -S .deps/glasgow-subgraph-solver -B .deps/glasgow-subgraph-solver/build -DCMAKE_BUILD_TYPE=Release
cmake --build .deps/glasgow-subgraph-solver/build --target glasgow_subgraphs --parallel 4
GLASGOW_SOLVER_DIR="$PWD/.deps/glasgow-subgraph-solver" \
  python -m pip install --no-build-isolation --no-deps ./.deps/plugins
```

```sh
python -m routing_benchmark.runner \
  --synthetic-heavy-hex 11 --circuit pauli_two_design:200 \
  --algorithms vf2,glasgow --modes initial,post --validate \
  --case-timeout 90 --output results/layout-200
python -m routing_benchmark.analyze results/layout-200
```

To add VF3, also clone the Qiskit-Layout-Optimization fork of vf3lib next to
the plugins checkout, move the plugins checkout to the commit that adds VF3,
and reinstall the plugin. vf3lib is header-only, so there is nothing to build.
That plugin commit needs vf3lib to install, so the Glasgow-only setup above
keeps the earlier plugin pin.

```sh
git clone https://github.com/Qiskit-Layout-Optimization/vf3lib.git .deps/vf3lib
git -C .deps/vf3lib checkout --detach c3fd66925faa3888daf47a0acb2fa28ebc313fd4
git -C .deps/plugins checkout --detach 5e30139b238a6cfe79c254b6e3e5b31ccfbf020e
GLASGOW_SOLVER_DIR="$PWD/.deps/glasgow-subgraph-solver" VF3LIB_DIR="$PWD/.deps/vf3lib" \
  python -m pip install --no-build-isolation --no-deps ./.deps/plugins
python -m routing_benchmark.runner \
  --synthetic-heavy-hex 11 --circuit pauli_two_design:200 \
  --algorithms vf2,glasgow,vf3 --modes initial,post --validate \
  --case-timeout 90 --output results/layout-200-vf3
python -m routing_benchmark.analyze results/layout-200-vf3
```

Each candidate is compared with VF2: Glasgow in `comparisons.csv`, VF3 in
`comparisons_vf3.csv`, and `findings.json` lists VF3 under `candidates`.

To add standard VF3 (`vf3_standard`), move the plugins checkout to the commit
that adds it, reinstall the plugin the same way, and add `vf3_standard` to
`--algorithms`. That commit still includes `glasgow` and `vf3`, so one run can
compare all of them:

```sh
git -C .deps/plugins checkout --detach 2b0ea8aca994d859856d63a980a1bc3c45343392
GLASGOW_SOLVER_DIR="$PWD/.deps/glasgow-subgraph-solver" VF3LIB_DIR="$PWD/.deps/vf3lib" \
  python -m pip install --no-build-isolation --no-deps ./.deps/plugins
python -m routing_benchmark.runner \
  --synthetic-heavy-hex 11 --circuit pauli_two_design:200 \
  --algorithms vf2,vf3,vf3_standard --modes initial,post --validate \
  --case-timeout 90 --output results/layout-200-vf3-standard
python -m routing_benchmark.analyze results/layout-200-vf3-standard
```

Standard VF3 is compared with VF2 in `comparisons_vf3_standard.csv`, and
`findings.json` lists it under `candidates`.

For a stock VF2-only baseline, pass `--algorithms vf2`. Each two-solver run
writes `comparisons.csv` with input depth, final depth, two-qubit operations,
explicit routing SWAPs, timings, and validation status. The legacy entry point
`benchmark_vf2_glasgow_ibm.py` remains available and compares all four
initial/post-layout combinations. Its `build_pipeline` also accepts `vf3_vf2`,
`vf2_vf3` and `vf3_vf3`, and the standard-VF3 equivalents `vf3_standard_vf2`,
`vf2_vf3_standard` and `vf3_standard_vf3_standard`.

## Circuit sources

All sources can be used with the layout or routing experiment above. Use a
synthetic target that fits the requested width. Heavy-hex distances 3, 11, 15,
and 21 provide 19, 291, 547, and 1,081 physical wires, respectively.

| Source | Prepare and select |
|---|---|
| Generated Qiskit library and graph controls | Use `--circuit FAMILY:WIDTH` once per input. The runner also accepts `--families F1,F2 --sizes N1,N2` for a Cartesian sweep. Find family names under `FAMILIES` in `routing_benchmark/circuits.py`. |
| Original Sanjay suite | Add `--team-suite smoke --families ''` or `--team-suite full --families ''` to generate only that suite. The larger suite includes measurements and new source circuits are written locally for reproducible reuse. |
| QASMBench fixed circuits | Run the pinned downloader below. Use `python -m routing_benchmark.third_party list` for the exact family/width pairs. |
| MQT Bench W-state | Use `--circuit mqtbench_wstate:1000` on a target with at least 1,000 wires. It is generated from a pinned upstream implementation. |
| Mendeley Circuit Mapping v1 | Download or verify the three feature CSVs, build a seeded inventory, then pass it with `--dataset-profiles`. |

### QASMBench

```sh
python -m routing_benchmark.third_party download
python -m routing_benchmark.runner \
  --synthetic-heavy-hex 11 --circuit qasmbench_bv:140 --circuit qasmbench_ghz:255 \
  --routing-methods sabre,basic --validate --case-timeout 90 \
  --output results/qasmbench-routing
python -m routing_benchmark.analyze results/qasmbench-routing
```

The downloader uses the commit and file hashes in
[the source manifest](third_party/qasmbench/sources.json). It defaults to
`data/qasmbench/`. To reuse a shared cache, set `ROUTING_BENCHMARK_DATA` to the
directory containing `qasmbench/`. Pass `download --family FAMILY` to fetch one
file. The compilation runner loads local files and checks their hashes.

### Mendeley

```sh
python -m routing_benchmark.mendeley download data/mendeley
python -m routing_benchmark.mendeley inventory data/mendeley \
  --seed 2026 --examples-per-stratum 1 --output data/mendeley-inventory.json
python -m routing_benchmark.runner \
  --synthetic-heavy-hex 3 --dataset-profiles data/mendeley-inventory.json \
  --routing-methods sabre,basic --validate --workers 4 --case-timeout 60 \
  --output results/mendeley-routing
python -m routing_benchmark.analyze results/mendeley-routing
```

If the publisher rejects a direct download, get `dataset.zip` from the
[version-1 dataset page](https://data.mendeley.com/datasets/pmycgb2bt7/1) and use
`python -m routing_benchmark.mendeley unpack path/to/dataset.zip data/mendeley`.
For already extracted files, run `python -m routing_benchmark.mendeley verify data/mendeley`.
The converter samples by source
backend, qubit width, and interaction topology. The CSVs record CX pair counts
and measurement counts. Proxy circuits use a deterministic CX schedule because
the files omit the original gate sequence and depth. For one inspectable input,
`python -m routing_benchmark.mendeley export data/mendeley/Melbourne.csv 1 data/example.qpy`
exports the proxy for data row 1. The archive is about 58 MB and the extracted
CSV files take about 364 MB.

## Targets, validation, and reruns

The seeded synthetic targets run without an external account. For an optional
IBM backend target, install `qiskit-ibm-runtime==0.52.1` and use your existing
saved Runtime account:

```sh
python -m routing_benchmark.capture_target ibm_rensselaer data/rensselaer-target.pkl
```

Then replace `--synthetic-heavy-hex DISTANCE` with
`--target-snapshot data/rensselaer-target.pkl`. Use only trusted local snapshots.
Calibration and target properties can change, so a fresh snapshot is a new
experiment. The historical snapshots used in the archived results are identified
by hash and are kept outside this repository.

`--target-snapshot` also reads the JSON calibration snapshots written by
`benchmark_vf2_glasgow_ibm.py` (`backend_snapshot.json`). These need no account
and no pickle. Only standard operations are rebuilt (`cz`, `ecr`, `id`, `rz`,
`sx`, `x`, `measure`, `reset`, `delay`). Backend-specific extras such as
`xslow`, `measure_2` and `if_else` are dropped. Dead qubits and couplers keep
their reported error of 1.0.

`targets/ibm_rensselaer-20261123.json` is an IBM Nighthawk square-lattice
snapshot: 120 qubits in a 12 × 10 grid with 218 couplers, captured on
2026-11-23. It has six dead qubits (3, 68, 80, 100, 110, 111) and 14 dead
couplers:

```sh
python -m routing_benchmark.runner \
  --target-snapshot targets/ibm_rensselaer-20261123.json \
  --algorithms vf2,glasgow,vf3 --modes initial,post --validate
```

Use `--validate` to record physical gate legality and, where supported, logical
equivalence. Larger Clifford circuits can use an algebraic check. The general
numeric check is limited to small active circuits. A structural check can pass
while logical equivalence remains unchecked. Failed checks invalidate the case;
timeouts remain incomplete. Use the same invocation and output directory to
resume from the saved case checkpoints. Use a fresh output directory when
changing parameters or rerunning timed-out cases.

Run the software tests with `python -m unittest discover -s tests -v`.

## Combining seeds

Repeat a layout run with several `--compiler-seed` values, then aggregate the run
folders. Runs are grouped by target, and each solver is paired with VF2 per mode,
circuit and seed:

```sh
python -m routing_benchmark.aggregate results/final-seed*-nighthawk --output results/final-aggregate-nighthawk
```

A pair is scored by operations on dead hardware first, then NLL on live hardware.
Circuits are the statistical unit: the summary reports better, tied and worse
circuits, a sign test, the mean relative NLL change with a bootstrap 95%
interval, seed consistency, and the same split by width. `pairs.csv` and
`circuits.csv` hold the detail. Passing two runs with the same target and seed
is an error.

## Hardware check (optional, uses QPU time)

`hardware/mirror_experiment.py` tests whether lower predicted NLL means higher
measured success. It compiles mirror circuits (C, a barrier, then C⁻¹), whose
ideal output is all zeros, under each layout configuration and a
calibration-blind control. It then measures P(0…0) on the device:

```sh
python -m hardware.mirror_experiment prepare --backend ibm_rensselaer --output results/hw-mirror-YYYYMMDD
python -m hardware.mirror_experiment submit --output results/hw-mirror-YYYYMMDD        # dry run
python -m hardware.mirror_experiment submit --output results/hw-mirror-YYYYMMDD --yes  # sends jobs
python -m hardware.mirror_experiment collect --output results/hw-mirror-YYYYMMDD
```

`prepare` reads only backend metadata. `--target-snapshot` runs it fully offline.
Submit soon after preparing, because calibration drifts.

By default every circuit runs twice: once with dynamical decoupling (DD) off and
once with IBM Runtime's DD on. The two arms alternate job by job in one Batch.
`--dd-arms off` keeps the old DD-off-only experiment (half the QPU time), and
`--dd-sequence` picks the DD sequence (`XX`, `XpXm` or `XY4`). `summary.json`
reports each arm separately. Its `dd_effect` section gives the paired DD-on
minus DD-off success, and whether the gain grows with predicted idle error.

## Archived results and sources

[The compact results archive](report/benchmark_results.json) records **18 runs,
472 paired comparisons**, and the separate equivalence probes. It contains run
settings, circuit and target fingerprints, and metrics. The runs cover different
targets, seeds, and controls and should be interpreted individually.
[The exporter](report/export_results.py) rebuilds the report from saved checkpoints.

The optional MQT QCEC probe checks regenerated 200-qubit Pauli Two Design
circuits. Install the probe dependencies in the Glasgow environment:

```sh
python -m pip install mqt-qcec==3.12.0 mqt-core==3.12.0 nanobind-backend==1.0.0
python -m routing_benchmark.check_pauli_qcec --repetitions 1 --negative-control \
  --output results/pauli-qcec.json
```

Use `--reference-run` with a locally saved seed-42 layout benchmark if you
also want the probe to compare regenerated source hashes and output metrics.

- [IBM Qiskit 2.5 Circuit Library](https://quantum.cloud.ibm.com/docs/en/api/qiskit/2.5/circuit_library)
- [QASMBench](https://github.com/pnnl/QASMBench) and its [license](third_party/qasmbench/LICENSE)
- [MQT Bench W-state](https://github.com/munich-quantum-toolkit/bench/blob/766e136256bde436d2aa91c5fb984d2c9ac7f288/src/mqt/bench/benchmarks/wstate.py) and its [license](third_party/mqtbench/LICENSE)
- Roberto Schiattarella and Giovanni Acampora, [Dataset for Quantum Circuits Mapping v1](https://doi.org/10.17632/pmycgb2bt7.1), Mendeley Data, CC BY 4.0
