from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from environment import InductionlessKHEnv
from pid import PID


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an inductionless policy or PID")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("BOUT.inp"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--pid", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if (args.model is None) == (not args.pid):
        parser.error("select exactly one of --model or --pid")

    env = InductionlessKHEnv(args.executable, args.input)
    policy = PPO.load(args.model, env=env) if args.model else None
    pid = PID(78.1466211936341, 0.5453177274230292, 7.3850984946705935)
    observation, info = env.reset(seed=args.seed)
    done = False
    total_reward = 0.0
    try:
        while not done:
            if policy is not None:
                action, _ = policy.predict(observation, deterministic=True)
            else:
                action = pid.step(float(info["amplitude"]))
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            print(
                f"amplitude={info.get('amplitude', float('nan')):.8g} "
                f"action={action} reward={reward:.8g}"
            )
    finally:
        env.close()
    print(f"total_reward={total_reward:.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
