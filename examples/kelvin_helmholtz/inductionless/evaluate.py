from __future__ import annotations

import argparse
from pathlib import Path

from environment import InductionlessKHEnv
from pid import PID
from stable_baselines3 import PPO

from bout_control.evaluation import checkpoint_path, evaluate_episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an inductionless policy or PID")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("BOUT.inp"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--pid", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", type=int, nargs=2, metavar=("NX", "NZ"))
    parser.add_argument("--paper-initial-conditions", action="store_true",
                        help="Draw the perturbation from the seeded training distribution.")
    parser.add_argument("--shear-position", type=float, choices=[0.4, 0.5, 0.6])
    parser.add_argument("--runs-root", type=Path, default=Path("runs/inductionless"))
    args = parser.parse_args(argv)
    if (args.model is None) == (not args.pid):
        parser.error("select exactly one of --model or --pid")

    env = InductionlessKHEnv(
        args.executable, args.input, runs_root=args.runs_root, record_evaluation=True,
        paper_initial_conditions=args.paper_initial_conditions,
        shear_position=args.shear_position, **({"grid": tuple(args.grid)} if args.grid else {}),
    )
    model = checkpoint_path(args.model) if args.model else None
    if model is not None:
        policy = PPO.load(model, env=env)
        controller = {"kind": "ppo", "deterministic": True}

        def choose_action(observation, info):
            return policy.predict(observation, deterministic=True)[0]

    else:
        gains = {"kp": 78.1466211936341, "ki": 0.5453177274230292, "kd": 7.3850984946705935}
        pid = PID(**gains)
        controller = {
            "kind": "pid",
            **gains,
            "dt": pid.dt,
            "integral_limit": pid.integral_limit,
            "output_limits": [pid.minimum, pid.maximum],
        }

        def choose_action(observation, info):
            return pid.step(float(info["amplitude"]))

    total_reward = evaluate_episode(
        env, choose_action, regime="inductionless", seed=args.seed, controller=controller,
        source_directory=Path(__file__).resolve().parent, model=model,
    )
    print(f"total_reward={total_reward:.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
