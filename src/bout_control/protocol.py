"""File and stream primitives used by the BOUT++ control protocol."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class ProtocolError(RuntimeError):
    """Raised when an action or observation violates the protocol contract."""


@dataclass(frozen=True)
class ObservationSpec:
    """Description of one raw observation file written by BOUT++ rank 0."""

    name: str
    filename: str
    shape: tuple[int, ...]
    dtype: str | np.dtype = np.float64

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def read(self, directory: str | Path) -> np.ndarray:
        path = Path(directory) / self.filename
        if not path.is_file():
            raise ProtocolError(f"Observation file was not created: {path}")
        values = np.fromfile(path, dtype=self.numpy_dtype)
        if values.size != self.size:
            raise ProtocolError(
                f"{path} contains {values.size} values; expected {self.size} "
                f"for shape {self.shape}"
            )
        return values.reshape(self.shape)


def normalise_action(action: float | Iterable[float] | np.ndarray) -> tuple[float, ...]:
    """Convert a scalar or one-dimensional action to finite Python floats."""

    array = np.asarray(action, dtype=float)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1 or array.size == 0:
        raise ProtocolError("Actions must be a scalar or a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ProtocolError("Actions must contain only finite values")
    return tuple(float(value) for value in array)


def encode_action(action: float | Iterable[float] | np.ndarray) -> str:
    """Encode one action value per line for C++ formatted extraction."""

    return "".join(f"{value:.17g}\n" for value in normalise_action(action))
