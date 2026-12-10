"""Record IBM Runtime job metadata for hardware runs, and optionally add the project tag.

For every job listed in RUN_DIR/jobs.json this reads, from IBM Runtime:
  - backend, instance (CRN), status, tags
  - creation, start and finish timestamps, giving queue time and run time
  - billed QPU seconds and on-device circuit execution time
  - the client software versions the job was submitted with
and writes them to RUN_DIR/job_records.json. That needs only read access.

With --apply it also adds --tag to every job that lacks it (existing tags are kept).
Run jobs submitted before tagging existed can be brought in line this way without
rerunning them.

  python -m hardware.job_records RUN_DIR [RUN_DIR ...]            # read only
  python -m hardware.job_records RUN_DIR [RUN_DIR ...] --apply    # also tag

Jobs that have no run directory (for example ones submitted from another machine)
can be given by ID; their records go to --output:

  python -m hardware.job_records --job-ids ID [ID ...] --output DIR/job_records.json [--apply]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

PROJECT_TAG = "capstone-layout"


def _iso(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _seconds(start: str | None, end: str | None) -> float | None:
    a, b = _parse(start), _parse(end)
    return None if a is None or b is None else (b - a).total_seconds()


def record_job(job) -> dict:
    metrics = job.metrics() or {}
    stamps = metrics.get("timestamps", {})
    usage = metrics.get("usage", {})
    created = _iso(stamps.get("created")) or _iso(job.creation_date)
    running = _iso(stamps.get("running"))
    finished = _iso(stamps.get("finished"))
    return {
        "job_id": job.job_id(),
        "backend": job.backend().name,
        "instance": getattr(job, "instance", None),
        "status": str(job.status()),
        "tags": list(job.tags or []),
        "created": created,
        "running": running,
        "finished": finished,
        "queue_seconds": _seconds(created, running),
        "run_seconds": _seconds(running, finished),
        # Billed QPU time; older service versions reported it as quantum_seconds.
        "qpu_seconds": usage.get("qpu_charge_time_seconds", usage.get("quantum_seconds")),
        "circuit_execution_seconds": (metrics["circuits_execution_time_ns"] / 1e9
                                      if metrics.get("circuits_execution_time_ns") is not None else None),
        "software_versions": metrics.get("qiskit_version"),
    }


def _record(service, job_id: str, tag: str, apply: bool, arm=None) -> dict:
    job = service.job(job_id)
    if apply and tag not in (job.tags or []):
        job.update_tags(sorted(set(job.tags or []) | {tag}))
        job = service.job(job_id)
    record = record_job(job)
    record["arm"] = arm
    print(f"{record['job_id']} {record['status']} tags={record['tags']} "
          f"queue={record['queue_seconds']} run={record['run_seconds']} qpu={record['qpu_seconds']} "
          f"exec={record['circuit_execution_seconds']}")
    return record


def _write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2) + "\n")
    print(f"  -> {path}  instances={len({r['instance'] for r in records})}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, help="hardware run directories containing jobs.json")
    parser.add_argument("--job-ids", nargs="+", default=[], help="individual job IDs (needs --output)")
    parser.add_argument("--output", type=Path, help="where to write records for --job-ids")
    parser.add_argument("--tag", default=PROJECT_TAG)
    parser.add_argument("--apply", action="store_true", help="add the tag to jobs that lack it")
    parser.add_argument("--account-name", default=None)
    args = parser.parse_args(argv)
    if not args.runs and not args.job_ids:
        parser.error("give at least one RUN_DIR or --job-ids")
    if args.job_ids and args.output is None:
        parser.error("--job-ids needs --output")

    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService(name=args.account_name) if args.account_name else QiskitRuntimeService()
    for run in args.runs:
        print(run.name)
        jobs = json.loads((run / "jobs.json").read_text())["jobs"]
        _write(run / "job_records.json",
               [_record(service, e["job_id"], args.tag, args.apply, e.get("arm")) for e in jobs])
    if args.job_ids:
        _write(args.output, [_record(service, j, args.tag, args.apply) for j in args.job_ids])


if __name__ == "__main__":
    main()
