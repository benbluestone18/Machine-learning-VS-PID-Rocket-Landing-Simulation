"""
Fly one landing and save a plot and an animation of it.

Usage:
    python scripts/run_landing.py                     # PID controller, demo scenario
    python scripts/run_landing.py --controller ml     # the trained ML controller
    python scripts/run_landing.py --seed 42           # any other random scenario
    python scripts/run_landing.py --difficulty hard   # the harder scenario range
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rocket_sim.flight import CONTROL_EVERY, PHYSICS_DT, fly  # noqa: E402
from rocket_sim.pid_controller import PIDController  # noqa: E402
from rocket_sim.scenarios import DIFFICULTY, make_scenario  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402
from rocket_sim.visualize import COLORS, animate_flight, plot_flight, summary_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "models" / "ppo_lander.zip"
DEMO_SEED = 7


def make_controller(kind, vehicle):
    if kind == "pid":
        return PIDController(vehicle, PHYSICS_DT * CONTROL_EVERY), "PID controller", COLORS["pid"]
    from stable_baselines3 import PPO

    from rocket_sim.env import RLController
    if not MODEL_PATH.exists():
        sys.exit(f"No trained model at {MODEL_PATH}. Run scripts/train_rl.py first.")
    model = PPO.load(MODEL_PATH, device="cpu")
    return RLController(model, vehicle), "ML (PPO) controller", COLORS["rl"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=["pid", "ml"], default="pid")
    parser.add_argument("--seed", type=int, default=DEMO_SEED, help="random scenario number")
    parser.add_argument("--difficulty", choices=list(DIFFICULTY), default="standard")
    parser.add_argument("--no-gif", action="store_true", help="skip the (slower) animation")
    args = parser.parse_args()

    vehicle = load_vehicle()
    controller, name, color = make_controller(args.controller, vehicle)
    scenario = make_scenario(args.seed, vehicle, difficulty=args.difficulty)
    outcome, log = fly(controller, scenario, vehicle)

    print("Result:", "LANDED" if outcome.success else f"FAILED ({outcome.reason})")
    print(summary_text(outcome))

    RESULTS.mkdir(exist_ok=True)
    title = f"{name}, scenario {args.seed}"
    if args.difficulty != "standard":
        title += f" ({args.difficulty})"
    stem = f"{args.controller}_landing"
    plot_flight(log, outcome, RESULTS / f"{stem}.png", title, color=color)
    print("Saved", RESULTS / f"{stem}.png")
    if not args.no_gif:
        animate_flight(log, outcome, vehicle, RESULTS / f"{stem}.gif", title, color=color)
        print("Saved", RESULTS / f"{stem}.gif")


if __name__ == "__main__":
    main()
