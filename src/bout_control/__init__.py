"""Reusable control interface for BOUT++ simulations."""

from .launcher import BoutProcess
from .protocol import ObservationSpec, ProtocolError
from .workspace import prepare_run_directory, update_bout_options

__all__ = [
    "BoutProcess",
    "ObservationSpec",
    "ProtocolError",
    "prepare_run_directory",
    "update_bout_options",
]
__version__ = "0.1.0"
