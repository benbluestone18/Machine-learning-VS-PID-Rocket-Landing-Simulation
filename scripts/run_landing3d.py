"""
Fly one 3D landing and save an animation of it.

Usage:
    python scripts/run_landing3d.py                        # PID controller, demo scenario
    python scripts/run_landing3d.py --controller ml        # ML, standard practice
    python scripts/run_landing3d.py --controller ml-mixed  # ML, 30% hard practice
    python scripts/run_landing3d.py --seed 42 --difficulty hard

Saves results/<controller>3d_landing.gif. Takes a minute or two: each frame
redraws the rocket in 3D.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rocket_sim.flight3d import CONTROL_EVERY, PHYSICS_DT, fly_3d  # noqa: E402
from rocket_sim.pid3d import PIDController3D  # noqa: E402
from rocket_sim.scenarios import DIFFICULTY  # noqa: E402
from rocket_sim.scenarios3d import make_scenario_3d  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402
from rocket_sim.visualize import COLORS  # noqa: E402
from rocket_sim.visualize3d import animate_flight_3d, summary_text_3d  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = {
    "ml": (ROOT / "models" / "ppo_lander3d.zip", "ML controller, standard practice"),
    "ml-mixed": (ROOT / "models" / "ppo_lander3d_mixed.zip", "ML controller, 30% hard practice"),
}
DEMO_SEED = 7


def make_controller(kind, vehicle):
    if kind == "pid":
        return PIDController3D(vehicle, PHYSICS_DT * CONTROL_EVERY), "3D PID controller", COLORS["pid"]
    from stable_baselines3 import PPO

    from rocket_sim.env3d import RLController3D
    path, name = MODELS[kind]
    if not path.exists():
        sys.exit(f"No trained model at {path}. Download it from the 'Train 3D AI' run first.")
    return RLController3D(PPO.load(path, device="cpu"), vehicle), name, COLORS["rl"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=["pid", *MODELS], default="pid")
    parser.add_argument("--seed", type=int, default=DEMO_SEED, help="random scenario number")
    parser.add_argument("--difficulty", choices=list(DIFFICULTY), default="standard")
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    vehicle = load_vehicle()
    controller, name, color = make_controller(args.controller, vehicle)
    scenario = make_scenario_3d(args.seed, vehicle, difficulty=args.difficulty)
    outcome, log = fly_3d(controller, scenario, vehicle, record=True)
    print("Result:", "LANDED" if outcome.success else f"FAILED ({outcome.reason})")
    print(summary_text_3d(outcome))

    RESULTS.mkdir(exist_ok=True)
    title = f"{name}, 3D scenario {args.seed}"
    if args.difficulty != "standard":
        title += f" ({args.difficulty})"
    path = RESULTS / f"{args.controller.replace('-', '_')}3d_landing.gif"
    animate_flight_3d(log, outcome, vehicle, path, title, fps=args.fps, color=color)
    print("Saved", path)


if __name__ == "__main__":
    main()
