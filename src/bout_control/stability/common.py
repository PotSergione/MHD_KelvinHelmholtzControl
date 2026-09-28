from __future__ import annotations

from pathlib import Path

import numpy as np


def wavenumbers(k_min: float, k_max: float, count: int, delta: float) -> np.ndarray:
    if delta <= 0 or count < 1 or k_min < 0 or k_max <= k_min:
        raise ValueError("Require delta > 0, count > 0, and 0 <= k_min < k_max")
    return np.linspace(k_min / delta, k_max / delta, count)


def finite_spectrum(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.complex128)
    return values[np.isfinite(values.real) & np.isfinite(values.imag)]


def dominant_mode(values: np.ndarray, wavenumber: float) -> tuple[complex, float]:
    clean = finite_spectrum(values)
    if clean.size == 0:
        return complex(np.nan, np.nan), float("nan")
    growth = wavenumber * clean.imag
    index = int(np.argmax(growth))
    return complex(clean[index]), float(growth[index])


def output_directory(value: str | Path) -> Path:
    path = Path(value).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
