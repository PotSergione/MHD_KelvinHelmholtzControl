"""A small Gymnasium adapter around :class:`bout_control.BoutProcess`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from .launcher import BoutProcess

try:
    import gymnasium as gym
except ImportError as error:  # pragma: no cover - exercised only without the optional extra
    gym = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


if gym is not None:

    class BoutGymEnv(gym.Env):
        """Generic episodic wrapper for a controlled BOUT++ process.

        Paper-specific environments subclass this adapter to define rewards, termination
        criteria, and observation preprocessing.
        """

        metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

        def __init__(
            self,
            simulator_factory: Callable[[], BoutProcess],
            observation_space: gym.Space,
            action_space: gym.Space,
            observation_adapter: Callable[[dict[str, np.ndarray]], np.ndarray],
            *,
            max_steps: int,
        ) -> None:
            super().__init__()
            self.simulator_factory = simulator_factory
            self.observation_space = observation_space
            self.action_space = action_space
            self.observation_adapter = observation_adapter
            self.max_steps = max_steps
            self.simulator: BoutProcess | None = None
            self.steps = 0

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            super().reset(seed=seed)
            self.close()
            self.simulator = self.simulator_factory()
            self.steps = 0
            raw = self.simulator.start()
            return self.observation_adapter(raw), {}

        def step(self, action):
            if self.simulator is None:
                raise RuntimeError("reset() must be called before step()")
            raw = self.simulator.step(action)
            self.steps += 1
            observation = self.observation_adapter(raw)
            terminated = False
            truncated = self.steps >= self.max_steps
            return observation, 0.0, terminated, truncated, {}

        def close(self) -> None:
            if self.simulator is not None:
                self.simulator.close()
                self.simulator = None

else:

    class BoutGymEnv:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("Install bout-control with the 'rl' extra") from _IMPORT_ERROR
