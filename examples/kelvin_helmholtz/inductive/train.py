from __future__ import annotations

import argparse
from pathlib import Path

import torch as th
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv

from environment import InductiveKHEnv


class KHFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        channels = observation_space.shape[0]
        self.convolutions = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1),
            nn.Flatten(),
        )
        with th.no_grad():
            sample = th.as_tensor(observation_space.sample()[None]).float()
            size = self.convolutions(sample).shape[1]
        self.projection = nn.Sequential(nn.Linear(size, features_dim), nn.Tanh())

    def forward(self, observations):
        return self.projection(self.convolutions(observations))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the paper's inductive CNN policy")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("BOUT.inp"))
    parser.add_argument("--output", type=Path, default=Path("models/inductive"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs/inductive"))
    parser.add_argument("--timesteps", type=int, default=70_000)
    parser.add_argument("--environments", type=int, default=10)
    parser.add_argument("--nproc-per-environment", type=int, default=1)
    parser.add_argument("--mpiexec")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    def factory(rank: int):
        def create():
            env = InductiveKHEnv(
                args.executable,
                args.input,
                runs_root=args.runs_root / f"env-{rank}",
                nproc=args.nproc_per_environment,
                mpiexec=args.mpiexec,
                environment_index=rank,
            )
            return Monitor(env, filename=str(args.output / f"monitor-{rank}"))

        return create

    environment = SubprocVecEnv([factory(rank) for rank in range(args.environments)])
    policy_kwargs = {
        "features_extractor_class": KHFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": 128},
        "net_arch": {"pi": [128, 128], "vf": [256, 256]},
        "activation_fn": nn.Tanh,
        "ortho_init": True,
    }
    model = PPO(
        "CnnPolicy",
        environment,
        policy_kwargs=policy_kwargs,
        n_steps=max(1, 500 // args.environments),
        batch_size=100,
        n_epochs=5,
        gamma=0.995,
        gae_lambda=0.98,
        learning_rate=1e-4,
        ent_coef=0.05,
        clip_range=0.2,
        clip_range_vf=0.2,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.02,
        seed=args.seed,
        tensorboard_log=str(args.output / "tensorboard"),
        verbose=1,
    )
    try:
        model.learn(total_timesteps=args.timesteps)
        model.save(args.output / "ppo_inductive")
    finally:
        environment.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
