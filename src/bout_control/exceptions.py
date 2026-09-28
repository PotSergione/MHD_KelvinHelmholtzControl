class BoutControlError(RuntimeError):
    """Base exception for the control interface."""


class SimulatorExited(BoutControlError):
    """Raised when the controlled process exits before the next handshake."""


class ProtocolTimeout(BoutControlError):
    """Raised when no protocol handshake arrives before the configured timeout."""
