"""Availability and selector handling for layout algorithms."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Availability:
    name: str
    available: bool
    reason: str
    executable: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def availability(name: str, *, team_plugin: bool = False) -> Availability:
    if name == "vf2":
        return Availability(name, True, "Built into the checked-out Qiskit fork")

    if name == "glasgow":
        if team_plugin:
            from importlib.util import find_spec

            available = find_spec("glasgow_module") is not None
            return Availability(name, available, "Team Glasgow plugin" if available else "Team Glasgow plugin is missing")
        value = os.environ.get("QISKIT_GLASGOW_EXECUTABLE")
        if not value:
            return Availability(name, False, "QISKIT_GLASGOW_EXECUTABLE is unset")
        executable = Path(value)
        if not executable.is_file() or not os.access(executable, os.X_OK):
            return Availability(name, False, "Configured Glasgow executable is not executable")
        return Availability(name, True, "External Glasgow solver is available", str(executable))

    if name == "vf3":
        if team_plugin:
            from importlib.util import find_spec

            available = find_spec("vf3_module") is not None
            return Availability(name, available, "Team VF3 plugin" if available else "Team VF3 plugin is missing")
        value = os.environ.get("QISKIT_VF3_EXECUTABLE")
        try:
            from qiskit.transpiler.passes import VF3Layout, VF3PostLayout  # type: ignore

            _ = (VF3Layout, VF3PostLayout)
        except ImportError:
            return Availability(
                name,
                False,
                "This Qiskit fork has no VF3Layout/VF3PostLayout adapter; no VF3 result was fabricated",
                value,
            )
        if not value or not Path(value).is_file() or not os.access(value, os.X_OK):
            return Availability(name, False, "QISKIT_VF3_EXECUTABLE is unavailable", value)
        return Availability(name, True, "External VF3 adapter is available", value)

    if name == "vf3_standard":
        if team_plugin:
            from importlib.util import find_spec

            available = find_spec("vf3_standard_module") is not None
            return Availability(
                name,
                available,
                "Team VF3 standard plugin" if available else "Team VF3 standard plugin is missing",
            )
        return Availability(
            name,
            False,
            "Standard VF3 runs only through the team plugin pipeline; no VF3 result was fabricated",
        )

    return Availability(name, False, f"Unknown algorithm: {name}")


def selectors(mode: str, algorithm: str) -> tuple[str, str]:
    if mode == "initial":
        return algorithm, "vf2"
    if mode == "post":
        return "vf2", algorithm
    raise ValueError(f"Unknown experiment mode: {mode}")
