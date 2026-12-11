from __future__ import annotations

import argparse
from pathlib import Path

from environment import InductiveKHEnv
from stable_baselines3 import PPO

from bout_control.evaluation import checkpoint_path, evaluate_episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained inductive policy")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("BOUT.inp"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", type=int, nargs=2, metavar=("NX", "NZ"))
    parser.add_argument("--shear-position", type=float, choices=[0.4, 0.5, 0.6])
    parser.add_argument("--runs-root", type=Path, default=Path("runs/inductive"))
    args = parser.parse_args(argv)
    env = InductiveKHEnv(
        args.executable, args.input, shear_position=args.shear_position,
        runs_root=args.runs_root, record_evaluation=True,
        **({"grid": tuple(args.grid)} if args.grid else {}),
    )
    model = checkpoint_path(args.model)
    policy = PPO.load(model, env=env)

    def choose_action(observation, info):
        return policy.predict(observation, deterministic=True)[0]

    total_reward = evaluate_episode(
        env, choose_action, regime="inductive", seed=args.seed,
        controller={"kind": "ppo", "deterministic": True},
        source_directory=Path(__file__).resolve().parent, model=model,
    )
    print(f"total_reward={total_reward:.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
