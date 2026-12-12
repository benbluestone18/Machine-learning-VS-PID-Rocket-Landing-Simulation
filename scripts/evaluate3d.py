"""
Test the 3D PID controller on seeded 3D landings, the same way evaluate.py
tests the 2D controllers.

Usage:
    python scripts/evaluate3d.py            # 200 landings per difficulty tier
    python scripts/evaluate3d.py --n 50     # quicker

Writes to results/:
    comparison3d.csv   one row per landing (tier, seed, outcome...)
    comparison3d.md    the summary table used in the README

The 3D machine-learning controller is added here once it is trained.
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
    return (f"| {tier} | {name} | {100 * len(landed) / len(rows):.1f}% ({len(landed)}/{len(rows)}) | "
            f"{np.mean(speeds):.2f} / {np.percentile(speeds, 95):.2f} | {miss:.2f} | "
            f"{fuel:.2f} | {main_failure} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200, help="landings per difficulty tier")
    args = parser.parse_args()

    vehicle = load_vehicle()
    controller = PIDController3D(vehicle, PHYSICS_DT * CONTROL_EVERY)
    RESULTS.mkdir(exist_ok=True)

    rows, skipped = [], {}
    for tier in DIFFICULTY:
        seeds, skipped[tier] = landable_seeds_3d(vehicle, tier, args.n, FIRST_SEED)
        for seed in seeds:
            outcome, _ = fly_3d(controller, make_scenario_3d(seed, vehicle, difficulty=tier), vehicle)
            rows.append({"controller": "PID 3D", "tier": tier, "seed": seed, **asdict(outcome)})
        print(f"{tier:9s} done")

    with open(RESULTS / "comparison3d.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    lines = [
        f"The 3D PID controller flew {args.n} seeded 3D landings per tier "
        f"(wind and gusts from any direction, sensor noise and engine thrust error included). "
        f"Scenarios that physics rules out were skipped before flying: "
        + ", ".join(f"{skipped[t]} in {t}" for t in DIFFICULTY) + ".",
        "",
        "| Tier | Controller | Success | Touchdown speed, mean / 95th pct (m/s) "
        "| Miss distance, mean (m) | Fuel per landing (kg) | Main failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for tier in DIFFICULTY:
        lines.append(summary_row(tier, "PID 3D", [r for r in rows if r["tier"] == tier]))
    lines += ["", f"Success limits (same as 2D): vertical < {LIMITS['max_vertical_speed']} m/s, "
              f"sideways < {LIMITS['max_horizontal_speed']} m/s in any direction, "
              f"tilt < {np.degrees(LIMITS['max_tilt']):.0f} deg, "
              f"within {LIMITS['max_miss_distance']} m of the pad."]
    table = "\n".join(lines)
    (RESULTS / "comparison3d.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
