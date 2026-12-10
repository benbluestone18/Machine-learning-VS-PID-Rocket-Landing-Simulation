"""
Plots and animations of a landing.

The rocket in the animation is drawn to scale from the CAD dimensions:
body tube, nose cone, engine bell, landing legs and a flame whose length
shows the throttle and whose angle shows the gimbal.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from .landing import LIMITS
from .physics import FUEL, OMEGA, THETA, VX, VY, X, Y

# One consistent, colour-blind-safe palette across every figure.
COLORS = {
    "pid": "#0072B2",      # blue
    "rl": "#E69F00",       # orange
    "pad": "#009E73",      # green
    "fail": "#D55E00",     # red
    "body": "#B8BEC6",
    "dark": "#3A3F47",
    "flame": "#F5A623",
    "sky": "#F4F7FB",
    "ground": "#8C7B6B",
}


# --------------------------------------------------------------- geometry
def rocket_outline(vehicle):
    """Rocket parts in body coordinates (x sideways, y up, nozzle exit at 0)."""
    r = vehicle.body_radius
    tube_bottom, tube_top = 0.18, 1.38   # from the CAD parameters
    body = [(-r, tube_bottom), (r, tube_bottom), (r, tube_top), (-r, tube_top)]
    nose = [(-r, tube_top), (r, tube_top), (0.0, vehicle.length)]
    bell = [(-0.025, vehicle.gimbal_pivot_y), (0.025, vehicle.gimbal_pivot_y),
            (0.045, 0.0), (-0.045, 0.0)]
    legs = [((-r, 0.42), (-vehicle.leg_foot_x, vehicle.leg_foot_y)),
            ((r, 0.42), (vehicle.leg_foot_x, vehicle.leg_foot_y))]
    return body, nose, bell, legs


def _rotate(points, angle, origin=(0.0, 0.0)):
    c, s = math.cos(angle), math.sin(angle)
    ox, oy = origin
    return [(ox + c * (x - ox) - s * (y - oy), oy + s * (x - ox) + c * (y - oy))
            for x, y in points]


def _to_world(points, theta, origin_world):
    """Rotate body points by the tilt and move them to the rocket's position."""
    return [(px + origin_world[0], py + origin_world[1]) for px, py in _rotate(points, theta)]


def draw_rocket(ax, vehicle, state, gimbal, throttle):
    """Draw the rocket at its current state; returns the artists drawn."""
    _, com_y, _ = vehicle.mass_properties(state[FUEL])
    theta = state[THETA]
    # World position of the body origin (nozzle exit) from the centre of mass.
    up = np.array([-math.sin(theta), math.cos(theta)])
    origin = np.array([state[X], state[Y]]) - com_y * up

    body, nose, bell, legs = rocket_outline(vehicle)
    pivot = (0.0, vehicle.gimbal_pivot_y)
    # The engine (bell + flame) swings about the gimbal pivot.
    bell = _rotate(bell, gimbal, pivot)
    flame_len = 0.35 + 0.9 * throttle
    flame = _rotate([(-0.04, 0.0), (0.04, 0.0), (0.0, -flame_len)], gimbal, pivot)

    artists = [
        ax.add_patch(Polygon(_to_world(flame, theta, origin), color=COLORS["flame"], alpha=0.9, zorder=2)),
        ax.add_patch(Polygon(_to_world(bell, theta, origin), color=COLORS["dark"], zorder=3)),
        ax.add_patch(Polygon(_to_world(body, theta, origin), facecolor=COLORS["body"],
                             edgecolor=COLORS["dark"], lw=0.8, zorder=4)),
        ax.add_patch(Polygon(_to_world(nose, theta, origin), facecolor=COLORS["body"],
                             edgecolor=COLORS["dark"], lw=0.8, zorder=4)),
    ]
    for leg in legs:
        (x0, y0), (x1, y1) = _to_world(list(leg), theta, origin)
        artists += ax.plot([x0, x1], [y0, y1], color=COLORS["dark"], lw=2, zorder=3)
    return artists


# --------------------------------------------------------------- plots
def plot_flight(log, outcome, path, title, color=COLORS["pid"]):
    """Four panels: height, sideways position, tilt + gimbal, throttle + fuel."""
    a = log.arrays()
    t, s = a["time"], a["state"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    fig.suptitle(f"{title} — {'landed' if outcome.success else outcome.reason}", fontsize=13)

    ax = axes[0, 0]
    ax.plot(t, s[:, Y], color=color, label="height of CoM (m)")
    ax.plot(t, s[:, VY], color=color, ls="--", label="vertical speed (m/s)")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("Vertical")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(t, s[:, X], color=color, label="distance from pad (m)")
    ax.plot(t, s[:, VX], color=color, ls="--", label="sideways speed (m/s)")
    ax.plot(t, a["wind"], color="grey", lw=0.8, alpha=0.7, label="wind (m/s)")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("Sideways")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(t, np.degrees(s[:, THETA]), color=color, label="tilt (deg)")
    ax.plot(t, np.degrees(a["gimbal"]), color=COLORS["dark"], lw=0.8, label="gimbal (deg)")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("Attitude")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(t, 100 * a["throttle"], color=color, label="throttle (%)")
    ax.plot(t, 100 * s[:, FUEL] / s[0, FUEL], color=COLORS["pad"], label="fuel left (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Engine")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summary_text(outcome):
    return (f"touchdown: {outcome.vertical_speed:.2f} m/s down, "
            f"{outcome.horizontal_speed:.2f} m/s sideways, "
            f"tilt {outcome.tilt_deg:.1f} deg, "
            f"{outcome.miss_distance:.2f} m from pad, "
            f"fuel used {outcome.fuel_used:.2f} kg")


# --------------------------------------------------------------- animation
class FlightScene:
    """
    One recorded flight drawn on a pair of axes: an optional overview of the
    whole trajectory and a to-scale follow camera. `update(i)` draws sample i.

    Used by the saved GIFs, the progress GIF and the live training viewer, so
    they all look the same.
    """

    HALF_W, HALF_H = 2.6, 2.0   # follow-camera half width / height (m)

    def __init__(self, vehicle, log, outcome, ax_cam, ax_all=None,
                 color=COLORS["pid"], label=None, show_readout=True):
        self.vehicle, self.outcome, self.color = vehicle, outcome, color
        a = log.arrays()
        self.t, self.s = a["time"], a["state"]
        self.gimbal, self.throttle = a["gimbal"], a["throttle"]
        self.ax_cam, self.ax_all = ax_cam, ax_all
        self.pad_half = LIMITS["max_miss_distance"]
        self.drawn = []

        ax_cam.set_aspect("equal", adjustable="box")
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])
        if label:
            ax_cam.set_title(label, fontsize=10)
        self.readout = None
        if show_readout:
            self.readout = ax_cam.text(0.03, 0.97, "", transform=ax_cam.transAxes, va="top",
                                       family="monospace", fontsize=8, zorder=10,
                                       bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        self.banner = ax_cam.text(0.5, 0.08, "", transform=ax_cam.transAxes, ha="center",
                                  fontsize=10, fontweight="bold", zorder=10,
                                  bbox=dict(facecolor="white", alpha=0.9, edgecolor="none",
                                            boxstyle="round,pad=0.3"))
        self.banner.set_visible(False)

        if ax_all is not None:
            s = self.s
            span = max(abs(s[:, X]).max(), 8.0) + 3
            ax_all.set_xlim(-span, span)
            ax_all.set_ylim(-1, s[:, Y].max() + 4)
            ax_all.set_aspect("equal", adjustable="box")
            ax_all.set_facecolor(COLORS["sky"])
            ax_all.axhspan(-1, 0, color=COLORS["ground"], alpha=0.5)
            ax_all.plot([-self.pad_half, self.pad_half], [0, 0], color=COLORS["pad"], lw=4,
                        solid_capstyle="butt")
            ax_all.plot(s[:, X], s[:, Y], color=color, lw=0.8, alpha=0.35)
            (self.trail,) = ax_all.plot([], [], color=color, lw=1.6)
            (self.dot,) = ax_all.plot([], [], "o", color=color, ms=5)
            ax_all.set_title("Whole flight", fontsize=10)
            ax_all.set_xlabel("x (m)")
            ax_all.set_ylabel("height (m)")

    @property
    def last(self):
        return len(self.t) - 1

    def update(self, i):
        i = min(i, self.last)          # a flight that already ended holds its last frame
        for artist in self.drawn:
            artist.remove()
        self.drawn.clear()
        st, ax = self.s[i], self.ax_cam

        if self.ax_all is not None:
            self.trail.set_data(self.s[: i + 1, X], self.s[: i + 1, Y])
            self.dot.set_data([st[X]], [st[Y]])

        cx = st[X]
        cy = max(st[Y], self.HALF_H - 0.6)  # keep the ground in view near the end
        ax.set_xlim(cx - self.HALF_W, cx + self.HALF_W)
        ax.set_ylim(cy - self.HALF_H, cy + self.HALF_H)
        self.drawn.append(ax.add_patch(plt.Rectangle((cx - 10, cy - 10), 20, 20,
                                                     color=COLORS["sky"], zorder=0)))
        # Ground and pad sit in front of the flame, so it never shows below ground.
        self.drawn.append(ax.add_patch(plt.Rectangle((cx - 10, -10), 20, 10,
                                                     color="#C9BFB5", zorder=5)))
        self.drawn.extend(ax.plot([-self.pad_half, self.pad_half], [0, 0], color=COLORS["pad"],
                                  lw=5, solid_capstyle="butt", zorder=6))
        self.drawn.extend(draw_rocket(ax, self.vehicle, st, self.gimbal[i], self.throttle[i]))

        if self.readout is not None:
            self.readout.set_text(
                f"t      {self.t[i]:5.1f} s\n"
                f"height {st[Y]:5.1f} m\n"
                f"v down {-st[VY]:5.1f} m/s\n"
                f"v side {st[VX]:5.1f} m/s\n"
                f"tilt   {math.degrees(st[THETA]):5.1f} deg\n"
                f"gimbal {math.degrees(self.gimbal[i]):5.1f} deg\n"
                f"thrott {100 * self.throttle[i]:5.0f} %")
        if i == self.last:
            ok = self.outcome.success
            self.banner.set_text("LANDED" if ok else self.outcome.reason.upper())
            self.banner.set_color(COLORS["pad"] if ok else COLORS["fail"])
            self.banner.set_visible(True)
        else:
            self.banner.set_visible(False)
        return self.drawn


def frame_indices(t, fps, hold_s=1.0):
    """Sample indices that play a flight back in real time at `fps`."""
    stride = max(1, int(round(1.0 / (fps * (t[1] - t[0])))))
    frames = list(range(0, len(t), stride))
    if frames[-1] != len(t) - 1:
        frames.append(len(t) - 1)
    return frames + [len(t) - 1] * int(fps * hold_s)


def animate_flight(log, outcome, vehicle, path, title, fps=20, color=COLORS["pid"]):
    """
    Side-by-side GIF: the whole trajectory on the left, a to-scale
    follow camera on the right.
    """
    fig, (ax_all, ax_cam) = plt.subplots(1, 2, figsize=(8, 4.6),
                                         gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.1, wspace=0.18)
    fig.suptitle(title, fontsize=12)
    scene = FlightScene(vehicle, log, outcome, ax_cam, ax_all, color=color,
                        label="Close-up (to scale)")
    anim = FuncAnimation(fig, scene.update, frames=frame_indices(scene.t, fps), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)


def animate_progress(flights, vehicle, path, title, fps=20):
    """
    GIF of the same scenario flown by the agent at several stages of
    training, side by side and in sync: `flights` is a list of
    (label, log, outcome).
    """
    n = len(flights)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.6))
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.03, wspace=0.06)
    fig.suptitle(title, fontsize=12)
    scenes = [FlightScene(vehicle, log, outcome, ax, color=COLORS["rl"], label=label,
                          show_readout=False)
              for ax, (label, log, outcome) in zip(axes, flights)]
    longest = max(scenes, key=lambda sc: len(sc.t))

    def update(i):
        return [a for sc in scenes for a in sc.update(i)]

    anim = FuncAnimation(fig, update, frames=frame_indices(longest.t, fps, hold_s=2.0), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
