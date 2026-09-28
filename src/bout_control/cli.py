"""Command-line smoke runner for any model implementing the control protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .launcher import BoutProcess
from .protocol import ObservationSpec
from .workspace import prepare_run_directory


def parse_shape(value: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape must be comma-separated integers") from error
    if not shape or any(item < 1 for item in shape):
        raise argparse.ArgumentTypeError("all shape dimensions must be positive")
    return shape


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="BOUT.inp template")
    parser.add_argument("--observation-file", default="observation.bin")
    parser.add_argument("--shape", required=True, type=parse_shape)
    parser.add_argument("--dtype", default="float64")
    parser.add_argument("--action", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--mpiexec")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = prepare_run_directory(args.input, args.runs_root, "smoke")
    spec = ObservationSpec("observation", args.observation_file, args.shape, args.dtype)
    simulator = BoutProcess(
        args.executable,
        run_dir,
        [spec],
        nproc=args.nproc,
        mpiexec=args.mpiexec,
        timeout=args.timeout,
    )
    try:
        observations = simulator.start()
        values = observations["observation"]
        print(f"step=0 mean={np.mean(values):.8g} max_abs={np.max(np.abs(values)):.8g}")
        for step in range(1, args.steps + 1):
            observations = simulator.step(args.action)
            values = observations["observation"]
            print(f"step={step} mean={np.mean(values):.8g} max_abs={np.max(np.abs(values)):.8g}")
    finally:
        simulator.close()
    print(f"run_directory={run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
