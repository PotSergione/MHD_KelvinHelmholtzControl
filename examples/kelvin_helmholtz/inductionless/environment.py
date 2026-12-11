from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np

from bout_control import BoutProcess, ObservationSpec, prepare_run_directory, update_bout_options
from bout_control.evaluation import SCALAR_OUTPUT_OPTIONS, termination_reason
from bout_control.exceptions import BoutControlError


def sample_paper_perturbation(
    rng: np.random.Generator, shear_position: float | None = None
) -> tuple[float, float, float]:
    epsilon = float(rng.uniform(0.001, 0.01))
    if shear_position is None:
        shear_position = float(rng.uniform(0.4, 0.6))
    phase = float(rng.uniform(np.pi / 2, 3 * np.pi / 2))
    return epsilon, shear_position, phase


class InductionlessKHEnv(gym.Env):
    """Gymnasium environment for the paper's inductionless KH control problem."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(
        self,
        executable: str | Path,
        input_file: str | Path,
        *,
        runs_root: str | Path = "runs/inductionless",
        nproc: int = 1,
        mpiexec: str | None = None,
        grid: tuple[int, int] = (128, 64),
        shear_position: float | None = None,
        paper_initial_conditions: bool = False,
        timeout: float = 120.0,
        max_steps: int = 99,
        record_evaluation: bool = False,
    ) -> None:
        super().__init__()
        self.executable = Path(executable)
        self.input_file = Path(input_file)
        self.runs_root = Path(runs_root)
        self.nproc = nproc
        self.mpiexec = mpiexec
        self.grid = grid
        self.requested_shear_position = shear_position
        self.paper_initial_conditions = paper_initial_conditions
        self.timeout = timeout
        self.max_steps = max_steps
        self.record_evaluation = record_evaluation
        self.observation_space = gym.spaces.Box(
            low=-100, high=100, shape=(1, 1, 99), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.simulator: BoutProcess | None = None
        self.run_directory: Path | None = None
        self.run_parameters: dict[str, object] = {}
        self.probes_x = np.linspace(42 * grid[0] // 128, 86 * grid[0] // 128, 12).astype(int)
        self.probes_z = np.linspace(0, grid[1], 8, endpoint=False).astype(int)
        self.index = np.ix_(self.probes_x, self.probes_z)
        self.action = np.array([0.0], dtype=np.float32)
        self.previous_action = 0.0
        self.previous_velocity = 1e-4
        self.steps = 0

    def _observation(self, raw: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        vorticity = raw["vorticity"]
        velocity = raw["velocity"]
        amplitude = float(np.mean(np.abs(velocity[self.index])))
        growth = np.log(amplitude / (self.previous_velocity + 1e-10))
        probes = vorticity[self.index].reshape(-1)
        values = np.hstack((probes, self.action, amplitude, growth))
        observation = (values.reshape(1, 1, 99) / 100.0).astype(np.float32)
        self.previous_velocity = amplitude
        self.vorticity = vorticity
        self.velocity = velocity
        return observation, amplitude

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.close()
        self.run_directory = prepare_run_directory(self.input_file, self.runs_root, "episode")
        shear_position = self.requested_shear_position
        if self.paper_initial_conditions:
            epsilon, shear_position, phase = sample_paper_perturbation(self.np_random, shear_position)
        else:
            epsilon = 0.005
            if shear_position is None:
                shear_position = float(self.np_random.choice([0.4, 0.5, 0.6]))
            phase = float(self.np_random.uniform(np.pi / 2, 3 * np.pi / 2))
        initial_conditions = {
            "delta": 0.05, "epsilon": epsilon, "phase": phase, "x0": shear_position, "va": 1.0
        }
        grid = {"nx": self.grid[0], "nz": self.grid[1]}
        self.run_parameters = {
            "grid": grid,
            "Re": 1000,
            "Re_m": None,
            "N_max": 12.0,
            "initial_conditions": initial_conditions,
        }
        update_bout_options(
            self.run_directory / "BOUT.inp",
            {
                "mesh": grid,
                "omega": initial_conditions,
                **(SCALAR_OUTPUT_OPTIONS if self.record_evaluation else {}),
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
        self.action = np.array([0.0], dtype=np.float32)
        self.previous_action = 0.0
        self.previous_velocity = 1e-4
        self.steps = 0
        observation, amplitude = self._observation(raw)
        return observation, {"amplitude": amplitude, "shear_position": shear_position}

    def step(self, action):
        if self.simulator is None:
            raise RuntimeError("reset() must be called before step()")
        self.action = np.clip(np.asarray(action, dtype=np.float32).reshape(1), 0, 1)
        try:
            raw = self.simulator.step(self.action)
        except BoutControlError as error:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
            return observation, -3.0, False, True, {
                "error": str(error),
                "termination_reason": "simulator_error",
                "intensity": float(self.action[0]),
            }
        observation, amplitude = self._observation(raw)
        value = float(self.action[0])
        reward = -amplitude - 0.01 * value**2 - 0.01 * (value - self.previous_action) ** 2
        self.previous_action = value
        self.steps += 1
        finite = bool(np.isfinite(observation).all())
        failed = not finite or amplitude >= 0.02
        terminated = failed
        truncated = (self.steps >= self.max_steps or self.simulator.at_final_output) and not failed
        if failed:
            reward = -3.0
        return observation, float(reward), terminated, truncated, {
            "amplitude": amplitude,
            "intensity": value,
            "termination_reason": termination_reason(finite, terminated, truncated),
        }

    def close(self) -> None:
        if self.simulator is not None:
            self.simulator.close()
            self.simulator = None
