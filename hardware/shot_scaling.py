"""Shot-count scaling of the success estimate, from saved raw counts.

For each measured circuit (RUN_DIR/counts.json, written by `collect`) and each simulated
circuit (RUN_DIR/simulated.json, written by `simulate`), the full set of shots is resampled
without replacement at smaller shot counts. For each shot count this reports the mean and
standard deviation of the estimated success P(0...0) over the resamples, next to the
binomial standard error sqrt(p(1-p)/n) at the full-shot p.

It also compares the two repeat submissions of each hardware circuit: if their difference
is no larger than shot noise predicts, drift between submissions is negligible.

  python -m hardware.shot_scaling RUN_DIR [--resamples 200]

Writes RUN_DIR/shot_scaling.csv and RUN_DIR/shot_scaling_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

LADDER = (25, 50, 100, 250, 500, 1000, 2000, 4000, 8000)


def _successes(counts: dict, width: int) -> tuple[int, int]:
    shots = sum(counts.values())
    return counts.get("0" * width, 0), shots


def _resample(hits: int, shots: int, n: int, resamples: int, rng) -> np.ndarray:
    # Drawing n of the shots without replacement: the hit count is hypergeometric.
    return rng.hypergeometric(hits, shots - hits, n, size=resamples) / n


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--resamples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    manifest = json.loads((args.run / "manifest.json").read_text())
    entries = {}
    for entry in manifest["entries"]:
        entries.setdefault(entry["unique_index"], entry)
    rng = np.random.default_rng(args.seed)

    sources = []  # (arm, index, repeat, counts)
    counts_path = args.run / "counts.json"
    if counts_path.is_file():
        for arm, by_index in json.loads(counts_path.read_text()).items():
            for index, repeats in by_index.items():
                for repeat, counts in enumerate(repeats):
                    sources.append((arm, int(index), repeat, counts))
    sim_path = args.run / "simulated.json"
    if sim_path.is_file():
        for index, record in json.loads(sim_path.read_text())["circuits"].items():
            sources.append(("simulation", int(index), 0, record["counts"]))
    if not sources:
        raise SystemExit(f"No counts.json or simulated.json in {args.run}")

    rows = []
    for arm, index, repeat, counts in sources:
        entry = entries[index]
        hits, shots = _successes(counts, entry["num_measured"])
        p = hits / shots
        for n in (n for n in LADDER if n <= shots):
            estimates = _resample(hits, shots, n, args.resamples, rng)
            rows.append({
                "arm": arm, "unique_index": index, "circuit": entry["circuit"], "size": entry["size"],
                "config": entry["config"], "repeat": repeat, "total_shots": shots, "shots": n,
                "success_full": p, "estimate_mean": float(estimates.mean()),
                "estimate_std": float(estimates.std(ddof=1)),
                "binomial_std": math.sqrt(p * (1 - p) / n),
            })
    with (args.run / "shot_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"resamples": args.resamples, "by_shots": {}, "repeat_drift": None}
    for n in sorted({r["shots"] for r in rows}):
        group = [r for r in rows if r["shots"] == n and 0.02 < r["success_full"] < 0.98]
        if group:
            summary["by_shots"][n] = {
                "circuits": len(group),
                "median_std": statistics.median(r["estimate_std"] for r in group),
                "median_binomial_std": statistics.median(r["binomial_std"] for r in group),
            }

    # Drift: difference between the two repeat submissions, in units of their combined shot noise.
    z = []
    by_key = {}
    for arm, index, repeat, counts in sources:
        if arm != "simulation":
            by_key.setdefault((arm, index), []).append(_successes(counts, entries[index]["num_measured"]))
    for pairs in by_key.values():
        if len(pairs) >= 2:
            (h1, n1), (h2, n2) = pairs[:2]
            p1, p2 = h1 / n1, h2 / n2
            se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
            if se > 0:
                z.append((p1 - p2) / se)
    if z:
        summary["repeat_drift"] = {
            "pairs": len(z),
            "rms_z": math.sqrt(statistics.fmean(v * v for v in z)),
            "fraction_abs_z_over_2": sum(abs(v) > 2 for v in z) / len(z),
            "note": "rms_z near 1 means repeat differences match shot noise; well above 1 means drift",
        }
    (args.run / "shot_scaling_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
