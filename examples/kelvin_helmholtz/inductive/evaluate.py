from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from environment import InductiveKHEnv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained inductive policy")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("BOUT.inp"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shear-position", type=float, choices=[0.4, 0.5, 0.6])
    args = parser.parse_args(argv)
    env = InductiveKHEnv(
        args.executable, args.input, shear_position=args.shear_position
    )
    model = PPO.load(args.model, env=env)
    observation, _ = env.reset(seed=args.seed)
    done = False
    total_reward = 0.0
    try:
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            print(
                f"amplitude={info.get('amplitude', float('nan')):.8g} action={action} "
                f"position={info.get('current_position')} intensity={info.get('intensity')}"
            )
    finally:
        env.close()
    print(f"total_reward={total_reward:.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
