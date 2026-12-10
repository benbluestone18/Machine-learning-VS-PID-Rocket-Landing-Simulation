"""
Make a GIF showing how the machine-learning controller improved during
training: the same landing flown by snapshots of the network saved at
different points, side by side.

Usage:
    python scripts/make_progress_gif.py                         # pick 4 snapshots
    python scripts/make_progress_gif.py --steps 100000 1000000 3000000
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO  # noqa: E402

from rocket_sim.env import RLController  # noqa: E402
from rocket_sim.flight import fly  # noqa: E402
from rocket_sim.scenarios import make_scenario  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402
from rocket_sim.visualize import animate_progress  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "models" / "checkpoints"
RESULTS = ROOT / "results"


def find_checkpoints(prefix):
    """{training steps: file} for every saved snapshot of this run."""
    found = {}
    for path in CHECKPOINTS.glob(f"{prefix}_*_steps.zip"):
        match = re.search(r"_(\d+)_steps\.zip$", path.name)
        if match:
            found[int(match.group(1))] = path
    return dict(sorted(found.items()))


def pick_spread(steps, count):
    """`count` snapshots spread from early to late training (always incl. the last)."""
    if len(steps) <= count:
        return steps
    # Roughly logarithmic spacing: most of the visible change happens early.
    picks = {steps[0], steps[-1]}
    for k in range(1, count - 1):
        target = steps[0] * (steps[-1] / steps[0]) ** (k / (count - 1))
        picks.add(min(steps, key=lambda s: abs(s - target)))
    return sorted(picks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="ppo_lander", help="training run name (train_rl.py --out)")
    parser.add_argument("--steps", type=int, nargs="*", help="which snapshots to show")
    parser.add_argument("--count", type=int, default=4, help="snapshots to show if --steps not given")
    parser.add_argument("--seed", type=int, default=7, help="scenario to fly")
    args = parser.parse_args()

    available = find_checkpoints(args.run)
    if not available:
        sys.exit(f"No snapshots in {CHECKPOINTS} for run '{args.run}'. Train first.")
    chosen = args.steps or pick_spread(list(available), args.count)
    missing = [s for s in chosen if s not in available]
    if missing:
        sys.exit(f"No snapshot at {missing}. Available: {list(available)}")

    vehicle = load_vehicle()
    flights = []
    for steps in chosen:
        model = PPO.load(available[steps], device="cpu")
        outcome, log = fly(RLController(model, vehicle), make_scenario(args.seed, vehicle), vehicle)
        result = "landed" if outcome.success else outcome.reason
        print(f"{steps:>10,} steps: {result}")
        flights.append((f"{steps:,} steps", log, outcome))

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "rl_training_progress.gif"
    animate_progress(flights, vehicle, path, "The ML controller learning to land (same scenario)")
    print("Saved", path)


if __name__ == "__main__":
    main()
