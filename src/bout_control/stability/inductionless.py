"""Solve the inductionless Kelvin-Helmholtz modal eigenvalue problem."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import dominant_mode, finite_spectrum, output_directory, wavenumbers


def solve(
    *,
    reynolds: float,
    hartmann: float,
    delta: float,
    length: float,
    resolution: int,
    shear_position: float,
    ks: np.ndarray,
    save_full_spectrum: bool = False,
):
    import dedalus.public as d3
    import pandas as pd

    coordinate = d3.Coordinate("x")
    distributor = d3.Distributor(coordinate, dtype=np.complex128)
    basis = d3.Legendre(coordinate, size=resolution, bounds=(0, length), dealias=1.5)
    phi = distributor.Field(name="phi", bases=basis)
    velocity = distributor.Field(name="velocity", bases=basis)
    velocity_xx = distributor.Field(name="velocity_xx", bases=basis)
    tau1, tau2, tau3, tau4 = (distributor.Field(name=f"tau{i}") for i in range(1, 5))
    phase_speed = distributor.Field(name="phase_speed")
    x = distributor.local_grid(basis)
    velocity["g"] = np.tanh((x - shear_position) / delta)
    velocity_xx["g"] = (
        -2 * np.tanh((x - shear_position) / delta)
        * (1 - np.tanh((x - shear_position) / delta) ** 2)
        / delta**2
    )
    dx = lambda field: d3.Differentiate(field, coordinate)
    lift_basis = basis.derivative_basis(1)
    lift = lambda field: d3.Lift(field, lift_basis, -1)
    phi_x = dx(phi) + lift(tau1)
    phi_xx = dx(phi_x) + lift(tau2)
    phi_xxx = dx(phi_xx) + lift(tau3)
    phi_xxxx = dx(phi_xxx) + lift(tau4)

    summaries: list[dict[str, float]] = []
    spectra: list[np.ndarray] = []
    for k in ks:
        namespace = {**locals()}
        problem = d3.EVP(
            [phi, tau1, tau2, tau3, tau4], eigenvalue=phase_speed, namespace=namespace
        )
        problem.add_equation(
            "-reynolds*1j*k*((velocity-phase_speed)*(phi_xx-k**2*phi)"
            "-velocity_xx*phi) + k**2*hartmann**2*phi"
            "+phi_xxxx-2*k**2*phi_xx+k**4*phi = 0"
        )
        problem.add_equation("phi(x=0) = 0")
        problem.add_equation("phi(x=length) = 0")
        problem.add_equation("phi_x(x=0) = 0")
        problem.add_equation("phi_x(x=length) = 0")
        solver = problem.build_solver()
        solver.solve_dense(solver.subproblems[0])
        clean = finite_spectrum(solver.eigenvalues)
        eigenvalue, growth = dominant_mode(clean, float(k))
        summaries.append(
            {
                "k": float(k),
                "k_delta": float(k * delta),
                "phase_speed_real": float(eigenvalue.real),
                "phase_speed_imag": float(eigenvalue.imag),
                "growth_rate": growth,
                "growth_rate_delta": growth * delta,
            }
        )
        spectra.append(clean)
    summary = pd.DataFrame(summaries)
    if not save_full_spectrum:
        return summary, None
    width = max((len(values) for values in spectra), default=0)
    padded = np.full((len(spectra), width), np.nan + 1j * np.nan, dtype=np.complex128)
    for row, values in enumerate(spectra):
        padded[row, : len(values)] = values
    spectrum = pd.DataFrame(padded, index=ks, columns=[f"eig_{i}" for i in range(width)])
    spectrum.index.name = "k"
    return summary, spectrum


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--re", type=float, default=1000)
    parser.add_argument("--ha", type=float, required=True)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--length", type=float, default=1.0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--shear-position", type=float, default=0.5)
    parser.add_argument("--k-min", type=float, default=0.01, help="minimum k*delta")
    parser.add_argument("--k-max", type=float, default=1.0, help="maximum k*delta")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("runs/stability"))
    parser.add_argument("--save-full-spectrum", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ks = wavenumbers(args.k_min, args.k_max, args.count, args.delta)
    summary, spectrum = solve(
        reynolds=args.re,
        hartmann=args.ha,
        delta=args.delta,
        length=args.length,
        resolution=args.resolution,
        shear_position=args.shear_position,
        ks=ks,
        save_full_spectrum=args.save_full_spectrum,
    )
    destination = output_directory(args.output)
    stem = f"inductionless_Re{args.re:g}_Ha{args.ha:g}"
    summary.to_csv(destination / f"{stem}_summary.csv", index=False)
    if spectrum is not None:
        spectrum.to_csv(destination / f"{stem}_spectrum.csv")
    best = summary.loc[summary["growth_rate"].idxmax()]
    print(
        f"max_growth={best.growth_rate:.8g} at k_delta={best.k_delta:.8g}; "
        f"saved={destination / f'{stem}_summary.csv'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
