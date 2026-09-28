from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np

from bout_control import BoutProcess, ObservationSpec, prepare_run_directory, update_bout_options
from bout_control.exceptions import BoutControlError


class InductiveKHEnv(gym.Env):
    """Gymnasium environment for localized current control in inductive MHD."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(
        self,
        executable: str | Path,
        input_file: str | Path,
        *,
        runs_root: str | Path = "runs/inductive",
        nproc: int = 1,
        mpiexec: str | None = None,
        grid: tuple[int, int] = (256, 128),
        shear_position: float | None = None,
        environment_index: int = 0,
        timeout: float = 120.0,
        max_steps: int = 10,
    ) -> None:
        super().__init__()
        self.executable = Path(executable)
        self.input_file = Path(input_file)
        self.runs_root = Path(runs_root)
        self.nproc = nproc
        self.mpiexec = mpiexec
        self.grid = grid
        self.requested_shear_position = shear_position
        self.environment_index = environment_index
        self.timeout = timeout
        self.max_steps = max_steps
        self.positions = np.array([0.4, 0.5, 0.6])
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(1, 12, 16), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete([3, 2])
        scale_x = grid[0] / 128
        scale_z = grid[1] / 64
        self.probes_x = np.linspace(int(42 * scale_x), int(86 * scale_x), 12).astype(int)
        self.probes_z = np.linspace(0, int(64 * scale_z), 16, endpoint=False).astype(int)
        self.index = np.ix_(self.probes_x, self.probes_z)
        self.simulator: BoutProcess | None = None
        self.steps = 0
        self.previous_position = 0.5
        self.previous_amplitude: float | None = None

    def _observation(self, raw: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        self.vorticity = raw["vorticity"]
        self.velocity = raw["velocity"]
        observation = np.clip(self.vorticity[self.index].astype(np.float32) / 20.0, 0, 1)
        amplitude = float(np.mean(np.abs(self.velocity[self.index])))
        return observation.reshape(1, 12, 16), amplitude

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.close()
        self.run_directory = prepare_run_directory(self.input_file, self.runs_root, "episode")
        shear_position = (
            self.requested_shear_position
            if self.requested_shear_position is not None
            else float(self.positions[self.environment_index % len(self.positions)])
        )
        phase = float(self.np_random.uniform(np.pi / 2, 3 * np.pi / 2))
        update_bout_options(
            self.run_directory / "BOUT.inp",
            {
                "mesh": {"nx": self.grid[0], "nz": self.grid[1]},
                "solver": {"type": "pvode"},
                "mhd": {"Re": 1000, "Rem": 100, "Al": 3.0, "x_position": shear_position},
                "omega": {
                    "delta": 0.05,
                    "epsilon": 0.005,
                    "phase": phase,
                    "x0": shear_position,
                    "va": 1.0,
                },
                "Apar": {"ba": 0.0, "x0": shear_position},
            },
        )
        specs = [
            ObservationSpec("vorticity", "data.bin", self.grid),
            ObservationSpec("velocity", "vx.bin", self.grid),
        ]
        self.simulator = BoutProcess(
            self.executable,
            self.run_directory,
            specs,
            nproc=self.nproc,
            mpiexec=self.mpiexec,
            timeout=self.timeout,
        )
        raw = self.simulator.start()
        self.steps = 0
        self.previous_position = shear_position
        self.previous_amplitude = None
        observation, amplitude = self._observation(raw)
        self.shear_position = shear_position
        return observation, {"amplitude": amplitude, "shear_position": shear_position}

    def _reward(self, amplitude: float, position: float, intensity: int) -> float:
        epsilon = 1e-8
        reference = 0.01
        reward = -float(np.clip(np.log((amplitude + epsilon) / reference), -1, 1))
        if self.previous_amplitude is not None:
            growth = np.log((amplitude + epsilon) / (self.previous_amplitude + epsilon))
            reward -= 0.5 * float(np.clip(growth, -0.5, 0.5))
        if self.steps >= 1 and position != self.previous_position:
            reward -= 0.1
        if self.steps >= 1:
            reward -= 0.01 * intensity**2
        if self.steps == self.max_steps - 1 and amplitude < reference:
            reward += 2.0
        self.previous_amplitude = amplitude
        self.previous_position = position
        return reward

    def step(self, action):
        if self.simulator is None:
            raise RuntimeError("reset() must be called before step()")
        indices = np.asarray(action, dtype=int).reshape(2)
        position = float(self.positions[indices[0]])
        intensity = int(indices[1])
        try:
            raw = self.simulator.step([intensity, position])
        except BoutControlError as error:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
            return observation, -1.0, False, True, {"error": str(error)}
        observation, amplitude = self._observation(raw)
        reward = self._reward(amplitude, position, intensity)
        self.steps += 1
        failed = not np.isfinite(observation).all() or amplitude >= 1000
        terminated = failed
        truncated = self.steps >= self.max_steps and not failed
        info = {
            "amplitude": amplitude,
            "shear_position": self.shear_position,
            "current_position": position,
            "intensity": intensity,
            "position_action": int(indices[0]),
        }
        return observation, float(reward), terminated, truncated, info

    def close(self) -> None:
        if self.simulator is not None:
            self.simulator.close()
            self.simulator = None
