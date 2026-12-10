"""
Retune the PID controller's descent profile for different priorities.

Tries every combination of three settings on 100 *tuning* scenarios
(seeds 30000-30099, never used for testing) and picks:
  * "soft": the lowest touchdown speed that still lands all 100,
  * "fuel": the lowest fuel use that still lands all 100.

The chosen settings are tested on fresh scenarios by
scripts/priority_experiment.py.

Usage:
    python scripts/tune_pid_profile.py
"""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rocket_sim.flight import CONTROL_EVERY, PHYSICS_DT, fly  # noqa: E402
from rocket_sim.pid_controller import PIDController  # noqa: E402
from rocket_sim.scenarios import make_scenario  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
TUNING_SEEDS = range(30_000, 30_100)
GRID = dict(touchdown_speed=[0.4, 0.6, 0.8, 1.2, 1.5],
            descent_gain=[0.3, 0.45, 0.6],
            max_descent=[7.0, 10.0])


def main():
    vehicle = load_vehicle()
    rows = []
    for td, gain, max_d in itertools.product(*GRID.values()):
        controller = PIDController(vehicle, PHYSICS_DT * CONTROL_EVERY, td, gain, max_d)
        outcomes = [fly(controller, make_scenario(s, vehicle), vehicle, record=False)[0]
                    for s in TUNING_SEEDS]
        landed = [o for o in outcomes if o.success]
        rows.append(dict(touchdown_speed=td, descent_gain=gain, max_descent=max_d,
                         success_rate=100 * len(landed) / len(outcomes),
                         vertical_speed=float(np.mean([o.vertical_speed for o in landed])),
                         fuel_used=float(np.mean([o.fuel_used for o in landed]))))
        r = rows[-1]
        print(f"touchdown {td:.1f}  gain {gain:.2f}  max {max_d:4.1f}  ->  "
              f"{r['success_rate']:5.1f}% landed, {r['vertical_speed']:.2f} m/s, {r['fuel_used']:.3f} kg")

    perfect = [r for r in rows if r["success_rate"] == 100.0]
    settings = ("touchdown_speed", "descent_gain", "max_descent")
    chosen = {
        "soft": {k: min(perfect, key=lambda r: r["vertical_speed"])[k] for k in settings},
        "fuel": {k: min(perfect, key=lambda r: r["fuel_used"])[k] for k in settings},
    }
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "pid_tuning.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) for k, v in r.items()} for r in rows)
    (RESULTS / "pid_profiles.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print("\nChosen:", json.dumps(chosen))
    print("Saved results/pid_tuning.csv and results/pid_profiles.json")


if __name__ == "__main__":
    main()
