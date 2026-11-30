"""Use the team's measured pass pipeline from a pinned benchmark checkout."""

import importlib.util
import sys
from pathlib import Path


def load_team_benchmark(path: Path):
    spec = importlib.util.spec_from_file_location("team_qiskit_benchmark", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load benchmark at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
