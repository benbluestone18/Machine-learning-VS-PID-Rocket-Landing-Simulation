"""
Compare the PID and machine-learning controllers on the same seeded landings.

Usage:
    python scripts/evaluate.py              # 200 landings per difficulty tier
    python scripts/evaluate.py --n 50       # quicker

Writes to results/:
    comparison.csv   one row per landing (controller, tier, seed, outcome...)
    comparison.md    the summary table used in the README
    comparison.png   success rates and touchdown speeds
"""

import argparse
import csv
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rocket_sim.flight import CONTROL_EVERY, PHYSICS_DT, fly  # noqa: E402
from rocket_sim.landing import LIMITS  # noqa: E402
from rocket_sim.pid_controller import PIDController  # noqa: E402
from rocket_sim.scenarios import DIFFICULTY, landable_seeds, make_scenario  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402
from rocket_sim.visualize import COLORS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "models" / "ppo_lander.zip"
FIRST_SEED = 10_000  # evaluation seeds never overlap the ones used in training demos
NO_TOUCHDOWN = ("out of fuel", "lost control", "flew away", "timed out")


def load_controllers(vehicle):
    controllers = {"PID": PIDController(vehicle, PHYSICS_DT * CONTROL_EVERY)}
    if MODEL_PATH.exists():
        from stable_baselines3 import PPO

        from rocket_sim.env import RLController
        controllers["ML (PPO)"] = RLController(PPO.load(MODEL_PATH, device="cpu"), vehicle)
    else:
        print(f"No trained model at {MODEL_PATH}; evaluating PID only.")
    return controllers


def summarise(rows):
    landed = [r for r in rows if r["success"]]
    touchdowns = [r for r in rows if r["reason"] not in NO_TOUCHDOWN]
    v = np.array([r["vertical_speed"] for r in touchdowns]) if touchdowns else np.array([np.nan])
    return {
        "success_rate": 100.0 * len(landed) / len(rows),
        "vspeed_mean": float(np.mean(v)),
        "vspeed_p95": float(np.percentile(v, 95)),
        "miss_mean": float(np.mean([r["miss_distance"] for r in touchdowns])) if touchdowns else np.nan,
        "fuel_mean": float(np.mean([r["fuel_used"] for r in landed])) if landed else np.nan,
        "failures": Counter(r["reason"] for r in rows if not r["success"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200, help="landings per difficulty tier")
    args = parser.parse_args()

    vehicle = load_vehicle()
    controllers = load_controllers(vehicle)
    RESULTS.mkdir(exist_ok=True)

    seeds, skipped = {}, {}
    for tier in DIFFICULTY:
        seeds[tier], skipped[tier] = landable_seeds(vehicle, tier, args.n, FIRST_SEED)

    rows = []
    for tier in DIFFICULTY:
        for name, controller in controllers.items():
            for seed in seeds[tier]:
                scenario = make_scenario(seed, vehicle, difficulty=tier)
                outcome, _ = fly(controller, scenario, vehicle, record=False)
                rows.append({"controller": name, "tier": tier, "seed": seed, **asdict(outcome)})
            print(f"{tier:9s} {name:9s} done")

    with open(RESULTS / "comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- summary table
    lines = [
        f"Each controller flew the same {args.n} seeded landings per tier "
        f"(wind, sensor noise and engine thrust error included). "
        f"Scenarios that physics rules out were skipped before flying: "
        + ", ".join(f"{skipped[t]} in {t}" for t in DIFFICULTY) + ".",
        "",
        "| Tier | Controller | Success | Touchdown speed, mean / 95th pct (m/s) "
        "| Miss distance, mean (m) | Fuel per landing (kg) | Main failure |",
        "|---|---|---|---|---|---|---|",
    ]
    stats = {}
    for tier in DIFFICULTY:
        for name in controllers:
            sub = [r for r in rows if r["tier"] == tier and r["controller"] == name]
            s = summarise(sub)
            stats[(tier, name)] = s
            main_failure = (f"{s['failures'].most_common(1)[0][0]} ({s['failures'].most_common(1)[0][1]})"
                            if s["failures"] else "none")
            landed = sum(r["success"] for r in sub)
            lines.append(f"| {tier} | {name} | {s['success_rate']:.1f}% ({landed}/{len(sub)}) | "
                         f"{s['vspeed_mean']:.2f} / {s['vspeed_p95']:.2f} | {s['miss_mean']:.2f} | "
                         f"{s['fuel_mean']:.2f} | {main_failure} |")
    lines += ["", f"Success limits: vertical < {LIMITS['max_vertical_speed']} m/s, "
              f"sideways < {LIMITS['max_horizontal_speed']} m/s, "
              f"tilt < {np.degrees(LIMITS['max_tilt']):.0f} deg, "
              f"within {LIMITS['max_miss_distance']} m of the pad."]
    table = "\n".join(lines)
    (RESULTS / "comparison.md").write_text(table + "\n")
    print("\n" + table)

    # ---- figure
    tiers = list(DIFFICULTY)
    names = list(controllers)
    color_of = {"PID": COLORS["pid"], "ML (PPO)": COLORS["rl"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        x = np.arange(len(tiers)) + (i - (len(names) - 1) / 2) * width
        rates = [stats[(t, name)]["success_rate"] for t in tiers]
        bars = ax1.bar(x, rates, width, color=color_of[name], label=name)
        counts = [f"{r:.1f}%\n({round(r * len(seeds[t]) / 100)}/{len(seeds[t])})"
                  for r, t in zip(rates, tiers)]
        ax1.bar_label(bars, labels=counts, fontsize=8)
    ax1.set_xticks(range(len(tiers)), [t.capitalize() for t in tiers])
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("landings that succeeded (%)")
    ax1.set_title("Success rate")
    ax1.legend()

    data, labels, colors = [], [], []
    for t in tiers:
        for name in names:
            v = [r["vertical_speed"] for r in rows if r["tier"] == t and r["controller"] == name
                 and r["reason"] not in NO_TOUCHDOWN]
            data.append(v or [np.nan])
            labels.append(f"{t}\n{name}")
            colors.append(color_of[name])
    box = ax2.boxplot(data, patch_artist=True, showfliers=True)
    ax2.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    for patch, c in zip(box["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax2.axhline(LIMITS["max_vertical_speed"], color=COLORS["fail"], ls="--", lw=1,
                label="limit (2 m/s)")
    ax2.set_ylabel("vertical speed at touchdown (m/s)")
    ax2.set_title("How hard it touched down")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=130)
    print("Saved results/comparison.csv, comparison.md, comparison.png")


if __name__ == "__main__":
    main()
