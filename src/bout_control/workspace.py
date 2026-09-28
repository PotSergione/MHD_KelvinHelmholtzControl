"""Utilities for creating isolated BOUT++ run directories."""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path


def prepare_run_directory(
    input_file: str | Path,
    runs_root: str | Path = "runs",
    label: str = "run",
) -> Path:
    """Create a unique run directory and copy the selected input as ``BOUT.inp``."""

    source = Path(input_file).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "run"
    destination = Path(runs_root).expanduser().resolve() / f"{safe_label}-{timestamp}"
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source, destination / "BOUT.inp")
    return destination


def update_bout_options(
    input_file: str | Path,
    changes: Mapping[str, Mapping[str, object]],
) -> None:
    """Update existing options in a BOUT.inp file while preserving its layout.

    ``changes`` maps section names to option/value mappings. Use an empty section name for
    top-level options. Missing sections or keys are appended.
    """

    path = Path(input_file)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    remaining = {section: dict(values) for section, values in changes.items()}
    output: list[str] = []
    section = ""

    def append_missing(current: str) -> None:
        values = remaining.pop(current, {})
        for key, value in values.items():
            output.append(f"{key} = {value}\n")

    option_pattern = re.compile(r"^(\s*)([A-Za-z_][\w:]*)\s*=.*$")
    section_pattern = re.compile(r"^\s*\[([^]]+)]")
    for line in lines:
        section_match = section_pattern.match(line)
        if section_match:
            append_missing(section)
            section = section_match.group(1).strip()
            output.append(line)
            continue
        option_match = option_pattern.match(line)
        if option_match and section in remaining:
            key = option_match.group(2)
            if key in remaining[section]:
                output.append(f"{option_match.group(1)}{key} = {remaining[section].pop(key)}\n")
                continue
        output.append(line)

    append_missing(section)
    for missing_section, values in remaining.items():
        output.append(f"\n[{missing_section}]\n" if missing_section else "\n")
        for key, value in values.items():
            output.append(f"{key} = {value}\n")
    path.write_text("".join(output), encoding="utf-8")
