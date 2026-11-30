"""Save a local Qiskit Target for offline compilation from IBM backend metadata."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import pickle

from .checkpoints import atomic_write_json, sha256_file


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("backend", help="IBM Quantum backend name")
    parser.add_argument("output", type=Path, help="Local target pickle path")
    parser.add_argument("--account-name", help="Optional saved IBM Runtime account name")
    args = parser.parse_args()

    output = args.output
    metadata_path = output.with_suffix(output.suffix + ".json")
    if output.exists() or metadata_path.exists():
        parser.error("Choose a fresh output path for this snapshot")
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        parser.error("Install qiskit-ibm-runtime==0.52.1 to capture an IBM target")

    service = QiskitRuntimeService(name=args.account_name) if args.account_name else QiskitRuntimeService()
    target = service.backend(args.backend).target
    snapshot = pickle.dumps(target, protocol=5)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(snapshot)
    atomic_write_json(metadata_path, {
        "backend": args.backend,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "target_num_qubits": target.num_qubits,
        "qiskit_version": version("qiskit"),
        "snapshot_sha256": sha256_file(output),
    })
    print(output)


if __name__ == "__main__":
    main()
