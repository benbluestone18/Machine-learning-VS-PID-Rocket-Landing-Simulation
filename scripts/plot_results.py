"""
Draw the results charts from the saved per-landing CSV files (no flying needed).

Usage:
    python scripts/plot_results.py

Reads results/comparison.csv (2D) and results/comparison3d.csv plus, if it
exists, results/comparison3d_seed1.csv (3D, second training run).
Writes results/comparison.png and results/comparison3d.png.
evaluate.py calls plot_2d() itself after it writes comparison.csv.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rocket_sim.landing import LIMITS  # noqa: E402
from rocket_sim.visualize import COLORS  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
TIERS = ("standard", "hard")
NO_TOUCHDOWN = ("out of fuel", "lost control", "flew away", "timed out")


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["success"] = r["success"] == "True"
        r["vertical_speed"] = float(r["vertical_speed"])
    return rows


def success_rate(rows, tier, name):
    flown = [r for r in rows if r["tier"] == tier and r["controller"] == name]
    return 100 * sum(r["success"] for r in flown) / len(flown), sum(r["success"] for r in flown), len(flown)


def touchdown_speeds(rows, tier, name):
    v = [r["vertical_speed"] for r in rows
         if r["tier"] == tier and r["controller"] == name and r["reason"] not in NO_TOUCHDOWN]
    return v or [np.nan]


def draw(rows, names, colors, short, title, out, second_run=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        x = np.arange(len(TIERS)) + (i - (len(names) - 1) / 2) * width
        stats = [success_rate(rows, t, name) for t in TIERS]
        bars = ax1.bar(x, [s[0] for s in stats], width, color=colors[i], label=name)
        ax1.bar_label(bars, labels=[f"{s[0]:.1f}%\n({s[1]}/{s[2]})" for s in stats], fontsize=8,
                      padding=12 if second_run is not None else 3)
        if second_run is not None and name.startswith("ML"):
            again = [success_rate(second_run, t, name)[0] for t in TIERS]
            ax1.scatter(x, again, marker="D", s=28, color=COLORS["dark"], zorder=3,
                        label="training run 2" if i == len(names) - 1 else None)
    ax1.set_xticks(range(len(TIERS)), [t.capitalize() for t in TIERS])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("landings that succeeded (%)")
    ax1.set_title("Success rate")
    ax1.legend(fontsize=8, loc="lower left")

    data, labels, box_colors = [], [], []
    for t in TIERS:
        for i, name in enumerate(names):
            data.append(touchdown_speeds(rows, t, name))
            labels.append(f"{t}\n{short[i]}")
            box_colors.append(colors[i])
    box = ax2.boxplot(data, patch_artist=True, showfliers=True)
    ax2.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    for patch, c in zip(box["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.axhline(LIMITS["max_vertical_speed"], color=COLORS["fail"], ls="--", lw=1,
                label=f"limit ({LIMITS['max_vertical_speed']:g} m/s)")
    ax2.set_ylabel("vertical speed at touchdown (m/s)")
    ax2.set_title("How hard it touched down (lower is gentler)")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_2d():
    rows = load(RESULTS / "comparison.csv")
    draw(rows, ["PID", "ML (PPO)"], [COLORS["pid"], COLORS["rl"]], ["PID", "ML"],
         "PID vs machine learning in the 2D simulation, 200 landings per difficulty",
         RESULTS / "comparison.png")


def plot_3d():
    rows = load(RESULTS / "comparison3d.csv")
    seed1 = RESULTS / "comparison3d_seed1.csv"
    names = ["PID 3D", "ML 3D, standard practice", "ML 3D, 30% hard practice"]
    draw(rows, names, [COLORS["pid"], "#F3CF7F", COLORS["rl"]],
         ["PID", "ML std.\npractice", "ML 30%\nhard"],
         "PID vs machine learning in the 3D simulation, 200 landings per difficulty"
         + ("\n(bars are training run 1, diamonds are training run 2)" if seed1.exists() else ""),
         RESULTS / "comparison3d.png", second_run=load(seed1) if seed1.exists() else None)


if __name__ == "__main__":
    plot_2d()
    plot_3d()
    print("Saved results/comparison.png and results/comparison3d.png")
