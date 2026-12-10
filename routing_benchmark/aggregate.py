"""Aggregate layout-benchmark runs across compiler seeds.

Pass any number of run directories, for example every
``results/final-seed*-nighthawk`` folder. Runs are grouped by target: the snapshot
hash, or the synthetic heavy-hex distance. Within a target, each solver is paired
with VF2 on the same mode, circuit and compiler seed.

Score per pair: fewer operations on dead hardware first, then lower NLL on live
hardware. The NLL includes idle-qubit decoherence (``nll_with_idle_excluding_dead``)
when both cases of the pair have it, otherwise it is gate-only
(``nll_excluding_dead``). Equal NLL within ``TIE_TOLERANCE`` (relative) is a tie.

Statistics treat the circuit as the unit, because the seeds of one circuit are
correlated:

* circuit verdict: the mean of +1 (better), 0 (tie) and -1 (worse) over its seeds.
  It is "better" or "worse" when the mean is positive or negative.
* sign test: two-sided exact binomial test over circuits with a non-zero verdict.
* relative NLL change: (candidate - VF2) / VF2 per pair with equal dead counts,
  averaged over seeds per circuit. Negative is better. Reported as the mean over
  circuits with a 95% percentile-bootstrap interval that resamples circuits, the
  median over circuits, and the median over circuits whose change is non-zero
  (most circuits tie exactly, which pins the plain median at zero).
* seed consistency: among circuits not tied in every seed, the fraction whose
  non-tie seeds all agree in direction.

Outputs ``pairs.csv``, ``circuits.csv`` and ``summary.json`` in ``--output``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .checkpoints import atomic_write_json, read_json

TIE_TOLERANCE = 1e-9
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 2026
SIZE_BANDS = ((0, 30, "<=30"), (31, 60, "31-60"), (61, 10**9, ">60"))


def _target_label(run_dir: Path, cases: list[dict]) -> str:
    manifest = run_dir / "manifest.json"
    config = read_json(manifest)["config"] if manifest.is_file() else {}
    if config.get("synthetic_heavy_hex"):
        label = f"heavy-hex-{config['synthetic_heavy_hex']}"
    elif config.get("target_snapshot_sha256"):
        label = f"{Path(config['target_snapshot']).stem}@{config['target_snapshot_sha256'][:12]}"
    else:
        target = next((case["target"] for case in cases if case.get("target")), {})
        if target.get("synthetic_heavy_hex"):
            label = f"heavy-hex-{target['synthetic_heavy_hex']}"
        else:
            label = f"snapshot@{str(target.get('snapshot_sha256', 'unknown'))[:12]}"
    if config.get("clifford_target"):
        label += "-clifford"
    return label


def _circuit_key(case: dict) -> str:
    spec = case.get("circuit_spec") or {}
    profile = spec.get("profile") or {}
    identity = spec.get("circuit_id") or profile.get("profile_id") or ""
    key = f"{spec.get('family')}:{spec.get('size')}"
    return f"{key}:{identity}" if identity else key


def _score(case: dict, with_idle: bool = False):
    if case.get("status") != "completed":
        return None
    metrics = case.get("error_metrics") or {}
    key = "nll_with_idle_excluding_dead" if with_idle else "nll_excluding_dead"
    dead, nll = metrics.get("dead_operation_count"), metrics.get(key)
    if dead is None or nll is None or math.isnan(nll):
        return None
    return dead, nll


def _has_idle(case: dict) -> bool:
    return (case.get("error_metrics") or {}).get("nll_with_idle_excluding_dead") is not None


def _outcome(baseline, candidate) -> int:
    """+1 if the candidate is better than VF2, -1 if worse, 0 if tied."""
    if baseline[0] != candidate[0]:
        return 1 if candidate[0] < baseline[0] else -1
    scale = max(abs(baseline[1]), abs(candidate[1]))
    if abs(baseline[1] - candidate[1]) <= TIE_TOLERANCE * scale:
        return 0
    return 1 if candidate[1] < baseline[1] else -1


def _relative(baseline: float, candidate: float):
    return (candidate - baseline) / baseline if baseline > 0 else None


def _sign_test(wins: int, losses: int):
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _bootstrap_mean(values: list[float]):
    if not values:
        return None, None
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_SAMPLES))
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def _summarize(circuits: list[dict]) -> dict:
    verdicts = [c["verdict"] for c in circuits if c["verdict"] is not None]
    wins = sum(v > 0 for v in verdicts)
    losses = sum(v < 0 for v in verdicts)
    relative = [c["mean_relative_nll_change"] for c in circuits if c["mean_relative_nll_change"] is not None]
    low, high = _bootstrap_mean(relative)
    changed = [value for value in relative if value != 0]
    mixed = [c for c in circuits if c["better_seeds"] or c["worse_seeds"]]
    consistent = [c for c in mixed if not (c["better_seeds"] and c["worse_seeds"])]
    ratios = [c["median_compile_ratio"] for c in circuits if c["median_compile_ratio"] is not None]
    return {
        "circuits": len(circuits),
        "circuits_scored": len(verdicts),
        "circuits_better": wins,
        "circuits_tied": len(verdicts) - wins - losses,
        "circuits_worse": losses,
        "sign_test_p": _sign_test(wins, losses),
        "pairs_better": sum(c["better_seeds"] for c in circuits),
        "pairs_tied": sum(c["tied_seeds"] for c in circuits),
        "pairs_worse": sum(c["worse_seeds"] for c in circuits),
        "pairs_incomplete": sum(c["incomplete_seeds"] for c in circuits),
        "mean_relative_nll_change": statistics.fmean(relative) if relative else None,
        "mean_relative_nll_change_ci95": [low, high],
        "median_relative_nll_change": statistics.median(relative) if relative else None,
        "circuits_changed": len(changed),
        "median_relative_nll_change_when_changed": statistics.median(changed) if changed else None,
        "seed_consistency": len(consistent) / len(mixed) if mixed else None,
        "median_compile_time_ratio": statistics.median(ratios) if ratios else None,
    }


def aggregate(run_dirs: list[Path], output: Path) -> dict:
    # (target, mode, circuit) -> seed -> algorithm -> case
    table: dict[tuple, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    sources: dict[tuple, set] = defaultdict(set)
    run_targets: dict[str, list[str]] = defaultdict(list)
    for run_dir in run_dirs:
        cases = [read_json(path) for path in sorted((run_dir / "cases").glob("*.json"))]
        cases = [case for case in cases if case.get("algorithm") and case.get("mode") != "routing"]
        if not cases:
            continue
        target = _target_label(run_dir, cases)
        run_targets[target].append(str(run_dir))
        for case in cases:
            key = (target, case["mode"], _circuit_key(case))
            seed = int(case.get("compiler_seed", -1))
            if case["algorithm"] in table[key][seed]:
                raise ValueError(f"Duplicate case {key} seed {seed} {case['algorithm']} in {run_dir}")
            table[key][seed][case["algorithm"]] = case
            if case.get("source_qpy_sha256"):
                sources[key].add(case["source_qpy_sha256"])

    mismatched = sorted(f"{t}/{m}/{c}" for (t, m, c), hashes in sources.items() if len(hashes) > 1)
    candidates = sorted({a for seeds in table.values() for algs in seeds.values() for a in algs} - {"vf2"})

    pair_rows, circuit_rows = [], []
    for (target, mode, circuit), seeds in sorted(table.items()):
        size = next(
            (case.get("circuit_spec", {}).get("size") for algs in seeds.values() for case in algs.values()), None)
        for candidate in candidates:
            outcomes, relative, ratios = [], [], []
            incomplete = 0
            for seed, algs in sorted(seeds.items()):
                if candidate not in algs and "vf2" not in algs:
                    continue
                base, other = algs.get("vf2", {}), algs.get(candidate, {})
                with_idle = _has_idle(base) and _has_idle(other)
                base_score, other_score = _score(base, with_idle), _score(other, with_idle)
                row = {
                    "target": target, "mode": mode, "circuit": circuit, "size": size,
                    "candidate": candidate, "seed": seed,
                    "nll_model": "with_idle" if with_idle else "gate_only",
                    "vf2_status": base.get("status"), "candidate_status": other.get("status"),
                    "vf2_dead": base_score[0] if base_score else None,
                    "candidate_dead": other_score[0] if other_score else None,
                    "vf2_nll_live": base_score[1] if base_score else None,
                    "candidate_nll_live": other_score[1] if other_score else None,
                    "outcome": None, "relative_nll_change": None,
                    "vf2_two_qubit_gates": (base.get("final_metrics") or {}).get("two_qubit_gates"),
                    "candidate_two_qubit_gates": (other.get("final_metrics") or {}).get("two_qubit_gates"),
                    "vf2_compile_seconds": base.get("compile_wall_seconds"),
                    "candidate_compile_seconds": other.get("compile_wall_seconds"),
                }
                if base_score is None or other_score is None:
                    incomplete += 1
                else:
                    row["outcome"] = _outcome(base_score, other_score)
                    outcomes.append(row["outcome"])
                    if base_score[0] == other_score[0]:
                        row["relative_nll_change"] = _relative(base_score[1], other_score[1])
                        if row["relative_nll_change"] is not None:
                            relative.append(row["relative_nll_change"])
                    if row["vf2_compile_seconds"] and row["candidate_compile_seconds"]:
                        ratios.append(row["candidate_compile_seconds"] / row["vf2_compile_seconds"])
                pair_rows.append(row)
            if not outcomes and not incomplete:
                continue
            circuit_rows.append({
                "target": target, "mode": mode, "circuit": circuit, "size": size, "candidate": candidate,
                "seeds": len(outcomes) + incomplete,
                "better_seeds": sum(o > 0 for o in outcomes),
                "tied_seeds": sum(o == 0 for o in outcomes),
                "worse_seeds": sum(o < 0 for o in outcomes),
                "incomplete_seeds": incomplete,
                "verdict": statistics.fmean(outcomes) if outcomes else None,
                "mean_relative_nll_change": statistics.fmean(relative) if relative else None,
                "median_compile_ratio": statistics.median(ratios) if ratios else None,
            })

    summary: dict = {
        "runs": dict(run_targets),
        "candidates": candidates,
        "baseline": "vf2",
        "scoring": "dead-hardware operations first, then NLL on live hardware",
        "source_mismatches": mismatched,
        "targets": {},
    }
    groups = defaultdict(list)
    for row in circuit_rows:
        groups[(row["target"], row["mode"], row["candidate"])].append(row)
    for (target, mode, candidate), rows in sorted(groups.items()):
        entry = _summarize(rows)
        entry["seeds"] = sorted({r["seed"] for r in pair_rows
                                 if r["target"] == target and r["mode"] == mode and r["candidate"] == candidate})
        entry["pairs_with_idle_model"] = sum(
            1 for r in pair_rows if r["target"] == target and r["mode"] == mode
            and r["candidate"] == candidate and r["nll_model"] == "with_idle" and r["outcome"] is not None)
        entry["by_size"] = {
            label: _summarize(band)
            for low, high, label in SIZE_BANDS
            if (band := [r for r in rows if r["size"] is not None and low <= r["size"] <= high])
        }
        summary["targets"].setdefault(target, {}).setdefault(mode, {})[candidate] = entry

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs.csv", pair_rows), ("circuits.csv", circuit_rows)):
        with (output / name).open("w", newline="") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    atomic_write_json(output / "summary.json", summary)
    return summary


def _format(summary: dict) -> str:
    lines = []
    for target, modes in summary["targets"].items():
        lines.append(f"== {target}  ({len(summary['runs'][target])} runs)")
        for mode, candidates in modes.items():
            for candidate, s in candidates.items():
                p = s["sign_test_p"]
                mean = s["mean_relative_nll_change"]
                low, high = s["mean_relative_nll_change_ci95"]
                changed = s["median_relative_nll_change_when_changed"]
                consistency = s["seed_consistency"]
                lines.append(
                    f"  {mode:7} {candidate:8} seeds={len(s['seeds'])} circuits "
                    f"better/tie/worse={s['circuits_better']}/{s['circuits_tied']}/{s['circuits_worse']} "
                    f"p={'n/a' if p is None else f'{p:.2g}'} "
                    f"mean dNLL={'n/a' if mean is None else f'{mean:+.2%}'}"
                    + ("" if low is None else f" [{low:+.2%}, {high:+.2%}]")
                    + f" median dNLL when changed={'n/a' if changed is None else f'{changed:+.2%}'}"
                    f" (n={s['circuits_changed']})"
                    + f" consistent={'n/a' if consistency is None else f'{consistency:.0%}'}"
                    + f" idle-model pairs={s['pairs_with_idle_model']}"
                    f" incomplete pairs={s['pairs_incomplete']}"
                )
    if summary["source_mismatches"]:
        lines.append(f"WARNING: {len(summary['source_mismatches'])} circuits differ between runs: "
                     + ", ".join(summary["source_mismatches"][:5]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = aggregate([path.resolve() for path in args.run_dirs], args.output.resolve())
    print(_format(summary))


if __name__ == "__main__":
    main()
