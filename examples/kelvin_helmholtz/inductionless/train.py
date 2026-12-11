from __future__ import annotations

import argparse
from pathlib import Path

from environment import InductionlessKHEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the paper's inductionless PPO policy")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("BOUT.inp"))
    parser.add_argument("--output", type=Path, default=Path("models/inductionless"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs/inductionless"))
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--environments", type=int, default=10)
    parser.add_argument("--nproc-per-environment", type=int, default=1)
    parser.add_argument("--mpiexec")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paper-initial-conditions", action="store_true",
                        help="Sample epsilon, shear position and phase for each training episode.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    def factory(rank: int):
        def create():
            env = InductionlessKHEnv(
                args.executable,
                args.input,
                runs_root=args.runs_root / f"env-{rank}",
                nproc=args.nproc_per_environment,
                mpiexec=args.mpiexec,
                paper_initial_conditions=args.paper_initial_conditions,
            )
            return Monitor(env, filename=str(args.output / f"monitor-{rank}"))

        return create

    environment = SubprocVecEnv([factory(rank) for rank in range(args.environments)])
    model = PPO(
        "MlpPolicy",
        environment,
        n_steps=max(1, 2000 // args.environments),
        batch_size=200,
        n_epochs=5,
        gamma=0.99,
        learning_rate=4e-4,
        ent_coef=0.001,
        clip_range=0.2,
        clip_range_vf=0.2,
        normalize_advantage=True,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [128, 128], "log_std_init": -1.5},
        tensorboard_log=str(args.output / "tensorboard"),
        seed=args.seed,
        verbose=1,
    )
    try:
        model.learn(total_timesteps=args.timesteps)
        model.save(args.output / "ppo_inductionless")
    finally:
        environment.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
