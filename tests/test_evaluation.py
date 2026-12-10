import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bout_control.evaluation import checkpoint_path, evaluate_episode


@pytest.mark.parametrize("simulator_error", [False, True])
def test_evaluation_records_simulator_times_and_partial_runs(tmp_path: Path, simulator_error):
    class Episode:
        executable = tmp_path / "bout"
        run_directory = tmp_path
        nproc = 1
        run_parameters = {"grid": {"nx": 128, "nz": 64}, "initial_conditions": {"phase": 2.5}}
        simulator = SimpleNamespace(last_ready_line=None)

        def reset(self, *, seed):
            assert seed == 4
            (tmp_path / "BOUT.inp").write_text("timestep = 0.01\n", encoding="utf-8")
            (tmp_path / "BOUT.log.0").write_text("BOUT++ version 5.1.2.dev73+g9b6ce3ac6\n",
                                                 encoding="utf-8")
            self.simulator.last_ready_line = "Output monitor, time = 0.0, step 0 of 100 INPUT"
            return None, {"amplitude": 0.001}

        def step(self, action):
            self.simulator.last_ready_line = None
            if simulator_error:
                return None, -3.0, False, True, {
                    "termination_reason": "simulator_error", "error": "exited before handshake"
                }
            self.simulator.last_ready_line = "BOUT_CONTROL_READY step=10 time=0.1"
            (tmp_path / "applied_control.csv").write_text(
                "output_step,time,applied_amplitude\n0,0,0\n1,0.01,0.05\n10,0.1,0.5\n",
                encoding="utf-8",
            )
            return None, 0.3, False, True, {
                "amplitude": 0.0005, "intensity": action[0], "termination_reason": "episode_limit"
            }

        def close(self):
            self.closed = True

    env = Episode()
    model = tmp_path / "policy.zip"
    model.write_bytes(b"checkpoint")
    assert checkpoint_path(model.with_suffix("")) == model
    evaluate_episode(
        env, lambda obs, info: [0.5], regime="inductionless", seed=4,
        controller={"kind": "ppo"}, source_directory=tmp_path, model=model,
    )

    assert env.closed
    assert (tmp_path / "BOUT.inp").read_text(encoding="utf-8") == "timestep = 0.01\n"
    metadata = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert metadata["policy"]["sha256"] == hashlib.sha256(b"checkpoint").hexdigest()
    assert metadata["bout_revision"] == "9b6ce3ac6"
    with (tmp_path / "trajectory.csv").open(newline="", encoding="utf-8") as stream:
        initial, step = csv.DictReader(stream)
    assert initial["time"] == step["action_time"] == "0.0"
    assert json.loads(step["action"]) == [0.5]
    if simulator_error:
        assert step["time"] == step["output_step"] == ""
        assert metadata["termination_reason"] == "simulator_error"
        assert metadata["applied_control"] is None
    else:
        assert (step["time"], step["output_step"]) == ("0.1", "10")
        assert metadata["termination_reason"] == "episode_limit"
        assert metadata["applied_control"]["sum_squared_amplitude"] == pytest.approx(0.2525)
