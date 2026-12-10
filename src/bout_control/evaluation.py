"""Scalar records for the Kelvin–Helmholtz evaluation commands."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .protocol import normalise_action

SCALAR_OUTPUT_OPTIONS = {
    "output": {"enabled": "false"},
    "restart_files": {"enabled": "false"},
    "evaluation": {"record": "true"},
}
TRAJECTORY_COLUMNS = (
    "control_step", "output_step", "time", "action_time", "probe_amplitude", "action",
    "current_position", "intensity", "reward", "terminated", "truncated", "termination_reason",
)


def termination_reason(finite: bool, terminated: bool, truncated: bool) -> str | None:
    if terminated:
        return "amplitude_threshold" if finite else "nonfinite_observation"
    return "episode_limit" if truncated else None


def checkpoint_path(path: Path) -> Path:
    """Resolve the same optional .zip suffix as Stable-Baselines3."""
    return path if path.is_file() else Path(f"{path}.zip")


def _git(directory: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(directory), *args],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sample_marker(simulator) -> tuple[int | None, float | None]:
    line = simulator.last_ready_line or ""
    step = re.search(r"\bstep[ =]+(-?\d+)", line)
    time = re.search(r"\btime[ =]+([-+\d.eE]+)", line)
    return (int(step[1]) if step else None, float(time[1]) if time else None)


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _write_record(directory: Path, metadata: dict, rows: list[dict]) -> None:
    log = directory / "BOUT.log.0"
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                version = re.search(r"BOUT\+\+ version\s+(\S+)", line)
                if version:
                    metadata["bout_version"] = version[1]
                    revision = re.search(r"\+g([0-9a-f]+)", version[1])
                    metadata["bout_revision"] = revision[1] if revision else None
                    break
    trace = directory / "applied_control.csv"
    if trace.is_file():
        with trace.open(newline="", encoding="utf-8") as stream:
            amplitudes = [float(row["applied_amplitude"]) for row in csv.DictReader(stream)]
        if amplitudes:
            metadata["applied_control"] = {
                "path": trace.name,
                "samples": len(amplitudes),
                "sum_squared_amplitude": _finite(math.fsum(value**2 for value in amplitudes)),
            }
    with (directory / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRAJECTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (directory / "run.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def evaluate_episode(
    env, choose_action, *, regime: str, seed: int, controller: dict,
    source_directory: Path, model: Path | None = None,
) -> float:
    """Run one rollout and save its settings and scalar outputs beside BOUT.inp."""
    revision = _git(source_directory, "rev-parse", "HEAD")
    status = _git(source_directory, "status", "--porcelain") if revision else None
    metadata = {
        "regime": regime,
        "seed": seed,
        "controller": controller,
        "code_revision": revision,
        "code_dirty": bool(status) if status is not None else None,
        "bout_version": None,
        "bout_revision": None,
        "mpi_ranks": env.nproc,
        "executable": str(env.executable.resolve()),
        "input_file": "BOUT.inp",
        "trajectory": "trajectory.csv",
        "applied_control": None,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if model is not None:
        with model.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        metadata["policy"] = {"file": model.name, "sha256": digest.hexdigest()}

    started = perf_counter()
    rows = []
    total_reward = 0.0
    try:
        observation, info = env.reset(seed=seed)
        output_step, time = _sample_marker(env.simulator)
        rows.append({"control_step": 0, "output_step": output_step, "time": time,
                     "probe_amplitude": _finite(info["amplitude"])})
        while True:
            action = choose_action(observation, info)
            action_time = time
            observation, reward, terminated, truncated, info = env.step(action)
            output_step, time = _sample_marker(env.simulator)
            total_reward += reward
            rows.append({
                "control_step": len(rows), "output_step": output_step, "time": time,
                "action_time": action_time, "probe_amplitude": _finite(info.get("amplitude")),
                "action": json.dumps(normalise_action(action)),
                "current_position": info.get("current_position"), "intensity": info.get("intensity"),
                "reward": _finite(reward), "terminated": terminated, "truncated": truncated,
                "termination_reason": info.get("termination_reason"),
            })
            actuator = ""
            if "current_position" in info:
                actuator = f" position={info['current_position']} intensity={info['intensity']}"
            print(f"step={len(rows) - 1} time={time} amplitude={info.get('amplitude')} "
                  f"action={action} reward={reward:.8g}{actuator}")
            if terminated or truncated:
                metadata["termination_reason"] = info.get("termination_reason")
                if "error" in info:
                    metadata["error"] = info["error"]
                break
    except BaseException as error:
        metadata["termination_reason"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        )
        metadata["error"] = str(error)
        raise
    finally:
        metadata["wall_time_seconds"] = perf_counter() - started
        env.close()
        if env.run_directory is not None:
            metadata.update(env.run_parameters)
            metadata["total_reward"] = _finite(total_reward) if rows else None
            _write_record(env.run_directory, metadata, rows)
            print(f"run_directory={env.run_directory}")
            if regime == "inductionless" and rows and metadata["applied_control"] is None:
                print("No applied-control samples. Rebuild the inductionless model to record them.",
                      file=sys.stderr)
    return total_reward
