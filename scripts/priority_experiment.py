"""
Priority-change experiment: how do PID and ML adapt when the engineering
priority moves between saving fuel and landing softly?

Five controllers fly the same 200 *fresh* scenarios per tier (seeds from
20000 on, never used for tuning, training or the main comparison):

  PID (original)       the hand-designed controller from the main results
  PID tuned for fuel   descent profile retuned by scripts/tune_pid_profile.py
  PID tuned for soft   descent profile retuned by scripts/tune_pid_profile.py
  ML, fuel reward      models/ppo_lander.zip       (train_rl.py --priority fuel)
  ML, soft reward      models/ppo_lander_soft.zip  (train_rl.py --priority soft)

Usage:
    python scripts/priority_experiment.py
"""

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rocket_sim.env import RLController  # noqa: E402
from rocket_sim.flight import CONTROL_EVERY, PHYSICS_DT, fly  # noqa: E402
from rocket_sim.pid_controller import PIDController  # noqa: E402
from rocket_sim.scenarios import DIFFICULTY, landable_seeds, make_scenario  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402
from rocket_sim.visualize import COLORS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
FIRST_SEED = 20_000


def build_controllers(vehicle):
    dt = PHYSICS_DT * CONTROL_EVERY
    profiles = json.loads((RESULTS / "pid_profiles.json").read_text())
    return {
        "PID (original)": PIDController(vehicle, dt),
        "PID tuned for fuel": PIDController(vehicle, dt, **profiles["fuel"]),
        "PID tuned for soft": PIDController(vehicle, dt, **profiles["soft"]),
        "ML, fuel reward": RLController(PPO.load(MODELS / "ppo_lander.zip", device="cpu"), vehicle),
        "ML, soft reward": RLController(PPO.load(MODELS / "ppo_lander_soft.zip", device="cpu"), vehicle),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200, help="landings per tier")
    args = parser.parse_args()

    vehicle = load_vehicle()
    controllers = build_controllers(vehicle)
    rows = []
    for tier in DIFFICULTY:
        seeds, _ = landable_seeds(vehicle, tier, args.n, FIRST_SEED)
        for name, controller in controllers.items():
            for seed in seeds:
                outcome, _ = fly(controller, make_scenario(seed, vehicle, difficulty=tier),
                                 vehicle, record=False)
                rows.append({"controller": name, "tier": tier, "seed": seed, **asdict(outcome)})
            print(f"{tier:9s} {name:20s} done")

    with open(RESULTS / "priority_experiment.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    def pick(name, tier):
        return [r for r in rows if r["controller"] == name and r["tier"] == tier]

    summary = {}
    for name in controllers:
        std, hard = pick(name, "standard"), pick(name, "hard")
        landed = [r for r in std if r["success"]]
        summary[name] = dict(
            standard=100 * len(landed) / len(std),
            hard=100 * sum(r["success"] for r in hard) / len(hard),
            vspeed=np.mean([r["vertical_speed"] for r in landed]),
            vspeed_sd=np.std([r["vertical_speed"] for r in landed]),
            fuel=np.mean([r["fuel_used"] for r in landed]),
            fuel_sd=np.std([r["fuel_used"] for r in landed]),
        )

    lines = [
        f"Each controller flew the same {args.n} fresh scenarios per tier (seeds from {FIRST_SEED}). "
        "Touchdown speed and fuel are averages over the standard-tier landings that succeeded.",
        "",
        "| Controller | Standard success | Hard success | Touchdown speed (m/s) | Fuel per landing (kg) |",
        "|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['standard']:.1f}% | {s['hard']:.1f}% | "
                     f"{s['vspeed']:.2f} | {s['fuel']:.3f} |")
    table = "\n".join(lines)
    (RESULTS / "priority_experiment.md").write_text(table + "\n")
    print("\n" + table)

    # ---- trade-off figure: fuel vs touchdown speed
    style = {
        "PID (original)": (COLORS["pid"], "o"),
        "PID tuned for fuel": (COLORS["pid"], "s"),
        "PID tuned for soft": (COLORS["pid"], "^"),
        "ML, fuel reward": (COLORS["rl"], "s"),
        "ML, soft reward": (COLORS["rl"], "^"),
    }
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, s in summary.items():
        color, marker = style[name]
        ax.errorbar(s["fuel"], s["vspeed"], xerr=s["fuel_sd"], yerr=s["vspeed_sd"], fmt=marker,
                    color=color, ms=9, capsize=3, lw=1, label=f"{name} ({s['hard']:.0f}% on hard)")
    for a, b in [("PID tuned for fuel", "PID tuned for soft"), ("ML, fuel reward", "ML, soft reward")]:
        ax.annotate("", xy=(summary[b]["fuel"], summary[b]["vspeed"]),
                    xytext=(summary[a]["fuel"], summary[a]["vspeed"]),
                    arrowprops=dict(arrowstyle="->", color=style[a][0], lw=1.2, alpha=0.6))
    ax.set_xlabel("fuel used per landing (kg)  <- better")
    ax.set_ylabel("touchdown speed (m/s)  <- gentler")
    ax.set_title("Fuel vs. touchdown speed when the priority changes\n(standard tier, mean ± 1 std. dev.)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "priority_experiment.png", dpi=130)
    print("Saved results/priority_experiment.csv, .md, .png")


if __name__ == "__main__":
    main()
