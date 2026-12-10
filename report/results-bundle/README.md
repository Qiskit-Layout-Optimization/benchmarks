# Results bundle

The saved results behind every table and figure in `../report.tex`. To rebuild the figures from
this folder alone:

    python ../figures/make_figures.py          # defaults to this folder

All eight figure PDFs in `../figures/` come out pixel-identical when rebuilt this way.

## Where each result was produced

Timings from different machines are never compared directly. The report quotes absolute times only
from the ngh02 runs; from laptop runs it reports only ratios between methods measured side by side.

| Folders | Machine | What it holds |
|---|---|---|
| `final-seed4{2..6}-*`, `final-aggregate-*` | Laptop (Intel i9-12900H, 8 workers) | Five-seed layout benchmark on four suites: estimated-error results and paired compile-time ratios. |
| `idle-seed4{2..6}-*`, `idle-aggregate-*` | Laptop | The same layouts rescored with the idle-decoherence term. |
| `tl-seed42-*`, `tl-aggregate-*`, `tl-node-info.txt` | ngh02 (Arm Neoverse-V2, 8 workers pinned to 8 dedicated cores) | Seed-42 rerun with the 20 s Glasgow time limit. Source of every absolute compile time and memory figure in the report. `tl-node-info.txt` is the node's `lscpu` output. |
| `hw-mirror-20261204` (run A), `hw-mirror-202612041800` (run B), `hw-mirror-dd-202612041901` (run C), `hw-mirror-scaling-202612092252` (run D) | Compiled and submitted from the laptop; executed on IBM `ibm_rensselaer` | Mirror-circuit hardware runs. |
| `hw-mirror-scaling-202612092252/simulat*` | ngh02 (cores 8–71) | Noisy Aer simulation of run D's 10–20-qubit circuits. |
| `hw-teammate-jobs` | Compiled and submitted from a teammate's laptop (Apple M3 Pro); executed on `ibm_rensselaer` | IBM job records for pilot experiments P1–P4. |

Each `*-aggregate-*.txt` file is the printed summary for the matching aggregate folder.

## Files in a hardware run folder

| File | Contents |
|---|---|
| `manifest.json` | The circuits, their layouts and estimated errors, and the run configuration. |
| `target.json` | The backend calibration snapshot the run was compiled against. Run A also has `coherence.json`, the T1/T2 snapshot. |
| `circuits.qpy.gz` | The compiled circuits as submitted, in gzipped QPY. |
| `jobs.json` | IBM job IDs for each arm (`dd_off`, `dd_on`). |
| `counts.json.gz` | Raw measurement counts, `{arm: {circuit index: [counts per repeat]}}`. Runs A–C predate DD arms, so their counts are filed under `dd_off`. |
| `measured.json`, `results.csv`, `summary.json` | Success probabilities computed from the counts, joined with the estimates. |
| `job_records.json` | IBM job metadata: status, tags, queue and run timestamps, and QPU usage. |

Run D also has:

| File | Contents |
|---|---|
| `simulated.json`, `simulation.csv`, `simulate.log` | Aer simulation results, with CPU time, wall time and peak memory per circuit. |
| `shot_scaling.csv` | Resampled success estimates at each shot count. |
| `shot_scaling_summary.json` | Summary across all arms. It includes the simulated arm, so the report's shot-scaling figure is built from the hardware rows of `shot_scaling.csv` instead. |

## Left out or changed

- The per-case checkpoints and per-seed manifests of the benchmark runs are omitted. Each
  `summary.csv` holds every per-case result the aggregates and figures use.
- Absolute home-directory paths in `RUN_COMPLETE.json` and `summary.csv` were rewritten to
  `results/<run>`, and the IBM instance CRN in `job_records.json` was replaced with
  `<redacted-instance-crn>`. No numbers were changed.
- Counts for runs A–C were fetched from IBM after those runs were collected. They reproduce
  every success probability in the matching `measured.json` exactly.
