"""
Test the 3D controllers on seeded 3D landings, the same way evaluate.py
tests the 2D controllers. Every controller flies exactly the same landings.

Usage:
    python scripts/evaluate3d.py            # 200 landings per difficulty tier
    python scripts/evaluate3d.py --n 50     # quicker

Writes to results/:
    comparison3d.csv   one row per landing (controller, tier, seed, outcome...)
    comparison3d.md    the summary table used in the README

Then run scripts/plot_results.py to redraw results/comparison3d.png.

The PID is always tested. Each trained 3D model in MODELS that exists is
tested too, so this works before and after the models are trained.
"""

import argparse
import csv
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from rocket_sim.flight3d import CONTROL_EVERY, PHYSICS_DT, fly_3d  # noqa: E402
from rocket_sim.landing import LIMITS  # noqa: E402
from rocket_sim.pid3d import PIDController3D  # noqa: E402
from rocket_sim.scenarios import DIFFICULTY  # noqa: E402
from rocket_sim.scenarios3d import landable_seeds_3d, make_scenario_3d  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIRST_SEED = 10_000  # same starting seed as the 2D evaluation
MODELS = {  # table label -> trained model file
    "ML 3D, standard practice": ROOT / "models" / "ppo_lander3d.zip",
    "ML 3D, 30% hard practice": ROOT / "models" / "ppo_lander3d_mixed.zip",
}
NO_TOUCHDOWN = ("out of fuel", "lost control", "flew away", "timed out")


def summary_row(tier, name, rows):
    """One line of the results table for one controller on one tier."""
    landed = [r for r in rows if r["success"]]
    touchdowns = [r for r in rows if r["reason"] not in NO_TOUCHDOWN]
    speeds = [r["vertical_speed"] for r in touchdowns] or [np.nan]
    miss = np.mean([r["miss_distance"] for r in touchdowns]) if touchdowns else np.nan
    fuel = np.mean([r["fuel_used"] for r in landed]) if landed else np.nan
    failures = Counter(r["reason"] for r in rows if not r["success"])
    main_failure = ", ".join(f"{k} ({v})" for k, v in failures.most_common(2)) or "none"
    def num(x):  # "n/a" instead of "nan" when nothing touched down or landed
        return "n/a" if np.isnan(x) else f"{x:.2f}"

    return (f"| {tier} | {name} | {100 * len(landed) / len(rows):.1f}% ({len(landed)}/{len(rows)}) | "
            f"{num(np.mean(speeds))} / {num(np.percentile(speeds, 95))} | {num(miss)} | "
            f"{num(fuel)} | {main_failure} |")


def load_controllers(vehicle):
    controllers = {"PID 3D": PIDController3D(vehicle, PHYSICS_DT * CONTROL_EVERY)}
    for name, path in MODELS.items():
        if path.exists():
            from stable_baselines3 import PPO

            from rocket_sim.env3d import RLController3D
            controllers[name] = RLController3D(PPO.load(path, device="cpu"), vehicle)
        else:
            print(f"No trained model at {path}; skipping {name}.")
    return controllers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200, help="landings per difficulty tier")
    args = parser.parse_args()

    vehicle = load_vehicle()
    controllers = load_controllers(vehicle)
    RESULTS.mkdir(exist_ok=True)

    rows, skipped = [], {}
    for tier in DIFFICULTY:
        seeds, skipped[tier] = landable_seeds_3d(vehicle, tier, args.n, FIRST_SEED)
        for name, controller in controllers.items():
            for seed in seeds:
                scenario = make_scenario_3d(seed, vehicle, difficulty=tier)
                outcome, _ = fly_3d(controller, scenario, vehicle)
                rows.append({"controller": name, "tier": tier, "seed": seed, **asdict(outcome)})
            print(f"{tier:9s} {name} done")

    with open(RESULTS / "comparison3d.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    lines = [
        f"Each 3D controller flew the same {args.n} seeded 3D landings per tier "
        f"(wind and gusts from any direction, sensor noise and engine thrust error included). "
        f"Scenarios that physics rules out were skipped before flying: "
        + ", ".join(f"{skipped[t]} in {t}" for t in DIFFICULTY) + ".",
        "",
        "| Tier | Controller | Success | Touchdown speed, mean / 95th pct (m/s) "
        "| Miss distance, mean (m) | Fuel per landing (kg) | Main failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for tier in DIFFICULTY:
        for name in controllers:
            lines.append(summary_row(tier, name, [r for r in rows
                                                  if r["tier"] == tier and r["controller"] == name]))
    lines += ["", f"Success limits (same as 2D): vertical < {LIMITS['max_vertical_speed']} m/s, "
              f"sideways < {LIMITS['max_horizontal_speed']} m/s in any direction, "
              f"tilt < {np.degrees(LIMITS['max_tilt']):.0f} deg, "
              f"within {LIMITS['max_miss_distance']} m of the pad."]
    table = "\n".join(lines)
    (RESULTS / "comparison3d.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
