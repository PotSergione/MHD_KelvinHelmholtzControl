"""Plot the scalar trajectory and final vorticity from a KH evaluation directory."""

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_episode(directory: Path) -> None:
    record = json.loads((directory / "run.json").read_text())
    reason = record["termination_reason"]
    if reason not in {"episode_limit", "amplitude_threshold"}:
        raise RuntimeError(f"{directory}: {reason}: {record.get('error', 'see run.json')}")

    with (directory / "trajectory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    nx, nz = record["grid"]["nx"], record["grid"]["nz"]
    field = np.fromfile(directory / "data.bin", dtype=np.float64).reshape(nx, nz)
    amplitudes = [float(row["probe_amplitude"]) for row in rows]
    if not np.isfinite(field).all() or not np.isfinite(amplitudes).all():
        raise ValueError(f"Nonfinite evaluation output in {directory}")

    fig, (trace, snapshot) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    times = [float(row["time"]) for row in rows]
    trace.plot(times, amplitudes)
    trace.set(xlabel="Simulation time", ylabel="Mean |transverse velocity| at probes")
    limit = np.abs(field).max()
    image = snapshot.imshow(field, origin="lower", aspect="auto", cmap="RdBu_r",
                            vmin=-limit, vmax=limit)
    snapshot.set(
        xlabel="z grid index", ylabel="x grid index", title=f"Vorticity at t = {times[-1]:g}"
    )
    fig.colorbar(image, ax=snapshot)
    initial = record["initial_conditions"]
    fig.suptitle(
        f"{record['regime'].capitalize()}   ·   {nx} × {nz}   ·   "
        f"x₀ = {initial['x0']:g}   ·   phase = {initial['phase']:.3f} rad"
    )
    fig.savefig(directory / "evaluation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_episode(Path(sys.argv[1]))
