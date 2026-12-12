"""
Export recorded 3D landings for the project website (docs/).

The website never simulates or grades anything itself. It replays flights
recorded here, by the same simulation and judge used for the published
results, so the page cannot disagree with results/comparison3d.md.

Which landings are shown is decided by a written rule, not by hand: for each
kind of outcome below, the lowest-numbered test landing of that kind in
results/comparison3d.csv whose re-flown outcome (landed or not, and why)
matches the published one for both pilots. One extra landing, the demo
scenario used by the GIFs (seed 7), drives the scroll descent at the top of
the page.

Why "re-flown ... matches": the PID controller gives identical results on
every computer, but the neural network's arithmetic differs very slightly
between processors, and over a whole flight that can change a close
landing's result. Those few landings are skipped, so every landing on the
page agrees with the published table.

Usage:
    python scripts/export_web_landings.py

Writes docs/data/landings.json (the menu), one docs/data/landing-<id>.json
per landing, and copies the rocket model and the two 3D landing GIFs (shown
when a browser can't run 3D) into docs/data/.
"""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rocket_sim.flight3d import CONTROL_EVERY, PHYSICS_DT, fly_3d  # noqa: E402
from rocket_sim.physics3d import FUEL, POS, QUAT, VEL  # noqa: E402
from rocket_sim.pid3d import PIDController3D  # noqa: E402
from rocket_sim.scenarios3d import make_scenario_3d  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data"
RESULTS_CSV = ROOT / "results" / "comparison3d.csv"
AI_MODEL = ROOT / "models" / "ppo_lander3d_mixed.zip"
PID_NAME, AI_NAME = "PID 3D", "ML 3D, 30% hard practice"
DEMO_SEED = 7
FRAME_EVERY = CONTROL_EVERY  # 100 Hz physics -> 20 frames per second

# (id, tier, does PID land?, does the AI land?)
KINDS = [
    ("standard-both-land", "standard", True, True),
    ("hard-both-land", "hard", True, True),
    ("hard-pid-only", "hard", True, False),
    ("hard-ai-only", "hard", False, True),
    ("hard-both-fail", "hard", False, False),
]


def load_results():
    results = {}
    with open(RESULTS_CSV) as f:
        for r in csv.DictReader(f):
            results[(r["controller"], r["tier"], int(r["seed"]))] = r
    return results


def matches(published, outcome):
    """Same result as the published table: landed or not, and the same reason."""
    return published["success"] == str(bool(outcome.success)) and published["reason"] == outcome.reason


def frames(log, vehicle):
    """Downsample a flight log to 20 Hz, always keeping the final moment."""
    a = log.arrays()
    idx = list(range(0, len(a["time"]), FRAME_EVERY))
    if idx[-1] != len(a["time"]) - 1:
        idx.append(len(a["time"]) - 1)
    s = a["state"][idx]
    # The position is the centre of mass, which moves up the rocket as fuel
    # burns; the page needs its height above the nozzle to place the model.
    com_y = [vehicle.mass_properties(fuel)[1] for fuel in s[:, FUEL]]

    def r(x, d=3):
        return np.round(x, d).tolist()

    return {
        "t": r(a["time"][idx], 2),
        "pos": r(s[:, POS]),        # metres; y is up, the pad centre is (0, 0, 0)
        "vel": r(s[:, VEL]),        # metres per second
        "quat": r(s[:, QUAT], 4),   # orientation as [w, x, y, z]
        "gimbal": r(np.degrees(a["gimbal"][idx]), 2),  # both hinge angles, degrees
        "throttle": r(a["throttle"][idx]),
        "fuel": r(s[:, FUEL]),      # kilograms left
        "com_y": r(com_y),          # centre of mass above the nozzle exit, metres
    }


def outcome_dict(o):
    return {
        "landed": bool(o.success),
        "reason": o.reason,
        "vertical_speed": round(o.vertical_speed, 2),
        "sideways_speed": round(o.horizontal_speed, 2),
        "tilt_deg": round(o.tilt_deg, 1),
        "miss_distance": round(o.miss_distance, 2),
        "fuel_used": round(o.fuel_used, 2),
        "flight_time": round(o.flight_time, 2),
    }


def describe(tier, pid, ai):
    def said(o):
        return "lands" if o.success else o.reason
    return f"{tier.capitalize()}: PID {said(pid)}, AI {said(ai)}"


def main():
    from stable_baselines3 import PPO

    from rocket_sim.env3d import RLController3D

    vehicle = load_vehicle()
    pilots = {
        "pid": PIDController3D(vehicle, PHYSICS_DT * CONTROL_EVERY),
        "ai": RLController3D(PPO.load(AI_MODEL, device="cpu"), vehicle),
    }
    OUT.mkdir(parents=True, exist_ok=True)

    # The scroll descent: the PID flying the GIF's demo landing.
    outcome, log = fly_3d(pilots["pid"], make_scenario_3d(DEMO_SEED, vehicle), vehicle, record=True)
    descent = {"id": "descent", "seed": DEMO_SEED, "tier": "standard",
               "pid": {"outcome": outcome_dict(outcome), **frames(log, vehicle)}}
    (OUT / "landing-descent.json").write_text(json.dumps(descent, separators=(",", ":")))
    print(f"descent            seed {DEMO_SEED:5d}  PID {outcome.reason}")

    results, menu = load_results(), []
    for kind, tier, pid_lands, ai_lands in KINDS:
        seeds = sorted(sd for (c, t, sd) in results if c == PID_NAME and t == tier)
        for seed in seeds:
            published = {"pid": results[(PID_NAME, tier, seed)], "ai": results[(AI_NAME, tier, seed)]}
            if ((published["pid"]["success"] == "True") != pid_lands
                    or (published["ai"]["success"] == "True") != ai_lands):
                continue
            flown = {key: fly_3d(pilots[key], make_scenario_3d(seed, vehicle, difficulty=tier),
                                 vehicle, record=True) for key in pilots}
            if all(matches(published[key], flown[key][0]) for key in pilots):
                break
            print(f"{kind:18s} seed {seed:5d}  skipped: re-flown result differs on this computer")
        else:
            print(f"{kind:18s} none found; leaving it out")
            continue
        label = describe(tier, flown["pid"][0], flown["ai"][0])
        entry = {"id": kind, "seed": seed, "tier": tier, "label": label}
        for key, (outcome, log) in flown.items():
            entry[key] = {"outcome": outcome_dict(outcome), **frames(log, vehicle)}
        (OUT / f"landing-{kind}.json").write_text(json.dumps(entry, separators=(",", ":")))
        menu.append({"id": kind, "seed": seed, "tier": tier, "label": label,
                     "file": f"landing-{kind}.json"})
        print(f"{kind:18s} seed {seed:5d}  {label}")

    (OUT / "landings.json").write_text(json.dumps(
        {"pilots": {"pid": "PID controller", "ai": "AI pilot (30% hard practice)"},
         "landings": menu, "descent": "landing-descent.json"}, indent=2) + "\n")
    shutil.copyfile(ROOT / "cad" / "exports" / "rocket.stl", OUT / "rocket.stl")
    for gif in ("pid3d_landing.gif", "ml_mixed3d_landing.gif"):
        shutil.copyfile(ROOT / "results" / gif, OUT / gif)
    print(f"Wrote {len(menu) + 1} landings, rocket.stl and the GIFs to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
