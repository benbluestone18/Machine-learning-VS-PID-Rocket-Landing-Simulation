"""
Train the 3D machine-learning (PPO) controller and save it to models/.

Usage:
    python scripts/train_rl3d.py                                  # standard practice only
    python scripts/train_rl3d.py --hard-fraction 0.3 --out ppo_lander3d_mixed
    python scripts/train_rl3d.py --steps 100000                   # quick test run

The full runs are meant for GitHub's servers: see .github/workflows/train3d.yml.
They use the same PPO settings as the 2D model (scripts/train_rl.py), so the
only differences are the 3D world and, optionally, the practice mix.

--hard-fraction sets how often a practice landing is drawn from the hard
tier instead of the standard one. The 2D model practised on standard
landings only (0.0). The test landings in scripts/evaluate3d.py use
different seeds from any practice landing either way.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from rocket_sim.env3d import LanderEnv3D  # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3_000_000, help="total training steps")
    parser.add_argument("--envs", type=int, default=4, help="landings simulated in parallel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hard-fraction", type=float, default=0.0,
                        help="share of practice landings drawn from the hard tier (0 to 1)")
    parser.add_argument("--out", default="ppo_lander3d", help="model file name (no extension)")
    parser.add_argument("--checkpoint-every", type=int, default=250_000,
                        help="save a snapshot of the network every N steps")
    args = parser.parse_args()
    if not 0.0 <= args.hard_fraction <= 1.0:
        parser.error("--hard-fraction must be between 0 and 1")

    torch.set_num_threads(1)  # the network is tiny; parallel landings matter more
    env = make_vec_env(LanderEnv3D, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(hard_fraction=args.hard_fraction))
    model = PPO(
        "MlpPolicy", env,
        n_steps=2048, batch_size=512, n_epochs=10,
        learning_rate=3e-4, gamma=0.999, gae_lambda=0.95, clip_range=0.2,
        policy_kwargs=dict(net_arch=[64, 64]),
        seed=args.seed, verbose=1, device="cpu",
    )
    start = time.time()
    checkpoints = CheckpointCallback(save_freq=max(args.checkpoint_every // args.envs, 1),
                                     save_path=str(MODELS / "checkpoints"), name_prefix=args.out)
    model.learn(total_timesteps=args.steps, callback=checkpoints)
    MODELS.mkdir(exist_ok=True)
    model.save(MODELS / f"{args.out}.zip")
    print(f"Trained {args.steps:,} steps (hard fraction {args.hard_fraction}) in "
          f"{(time.time() - start) / 60:.1f} min -> {MODELS / (args.out + '.zip')}")


if __name__ == "__main__":
    main()
