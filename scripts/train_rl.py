"""
Train the machine-learning (PPO) controller and save it to models/.

Usage:
    python scripts/train_rl.py                    # full training run
    python scripts/train_rl.py --steps 200000     # quick test run
    python scripts/train_rl.py --watch            # open a window and watch it learn

Snapshots of the network are saved during training to models/checkpoints/,
so scripts/make_progress_gif.py can show how the landings improved.

PPO ("Proximal Policy Optimization") repeatedly lets the current neural
network fly thousands of landings, then nudges the network's weights so
the actions that led to higher reward become more likely. The nudges are
kept small ("proximal") so learning stays stable.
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

from rocket_sim.env import LanderEnv  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3_000_000, help="total training steps")
    parser.add_argument("--envs", type=int, default=4, help="landings simulated in parallel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="ppo_lander", help="model file name (no extension)")
    parser.add_argument("--priority", choices=["fuel", "soft"], default="fuel",
                        help="reward weights: save fuel (main model) or land softly")
    parser.add_argument("--checkpoint-every", type=int, default=100_000,
                        help="save a snapshot of the network every N steps")
    parser.add_argument("--watch", action="store_true",
                        help="open a live window showing a landing every --watch-every steps")
    parser.add_argument("--watch-every", type=int, default=50_000)
    args = parser.parse_args()

    # gamma = how much the agent cares about the future. The agent decides
    # 20 times a second and a landing takes 10-20 s (200-400 decisions), so
    # gamma must be close to 1: with 0.99 the +100 for landing would look
    # ~10x smaller than it is from the top of the descent.
    torch.set_num_threads(1)  # the network is tiny; parallel landings matter more
    env = make_vec_env(LanderEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(priority=args.priority))
    model = PPO(
        "MlpPolicy", env,
        n_steps=2048, batch_size=512, n_epochs=10,
        learning_rate=3e-4, gamma=0.999, gae_lambda=0.95, clip_range=0.2,
        policy_kwargs=dict(net_arch=[64, 64]),
        seed=args.seed, verbose=1,
    )
    start = time.time()
    callbacks = [CheckpointCallback(save_freq=max(args.checkpoint_every // args.envs, 1),
                                    save_path=str(MODELS / "checkpoints"), name_prefix=args.out)]
    if args.watch:
        from rocket_sim.live_view import LiveViewCallback
        callbacks.append(LiveViewCallback(load_vehicle(), every_steps=args.watch_every))
    model.learn(total_timesteps=args.steps, callback=callbacks)
    MODELS.mkdir(exist_ok=True)
    model.save(MODELS / args.out)
    print(f"Trained {args.steps:,} steps in {(time.time() - start) / 60:.1f} min "
          f"-> {MODELS / (args.out + '.zip')}")


if __name__ == "__main__":
    main()
