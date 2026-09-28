from __future__ import annotations

import numpy as np


class PID:
    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        *,
        dt: float = 1.0,
        limits: tuple[float, float] = (0.0, 1.0),
        integral_limit: float = 10.0,
    ) -> None:
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt
        self.minimum, self.maximum = limits
        self.integral_limit = integral_limit
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.previous_error = 0.0

    def step(self, error: float) -> np.ndarray:
        self.integral = float(
            np.clip(self.integral + error * self.dt, -self.integral_limit, self.integral_limit)
        )
        derivative = (error - self.previous_error) / self.dt
        unconstrained = self.kp * error + self.ki * self.integral + self.kd * derivative
        output = float(np.clip(unconstrained, self.minimum, self.maximum))
        if output != unconstrained and self.ki > 0:
            self.integral = float(
                np.clip(
                    (output - self.kp * error - self.kd * derivative) / self.ki,
                    -self.integral_limit,
                    self.integral_limit,
                )
            )
        self.previous_error = error
        return np.array([output], dtype=np.float32)
