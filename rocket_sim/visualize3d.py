"""
Animation of a 3D landing.

Two views side by side:
    left   the whole flight: trajectory, landing pad and the rocket's position
    right  a close-up that follows the rocket, drawn to scale from the CAD
           dimensions: body tube, nose cone, four legs, engine bell and a
           flame whose length shows the throttle and whose direction shows
           both gimbal angles

The simulation uses Y as "up"; matplotlib's 3D axes use Z as up, so every
point is drawn as (x, z, y).
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from . import rotation3d as rot
from .landing import LIMITS
from .physics3d import FUEL, POS, QUAT, VX, VY, VZ, Y, Simulation3D, thrust_direction_body
from .visualize import COLORS, frame_indices

TUBE_BOTTOM, TUBE_TOP, LEG_TOP = 0.18, 1.38, 0.42   # body heights from the CAD (m)
SIDES = 16                                          # facets on the body tube


def _plot(points):
    """World (x, y-up, z) points -> matplotlib (x, z, y-up) columns."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return p[:, 0], p[:, 2], p[:, 1]


class Rocket3D:
    """The rocket's shape in body coordinates (nozzle exit at the origin, +Y up)."""

    def __init__(self, vehicle):
        self.v = vehicle
        r = vehicle.body_radius
        a = np.linspace(0, 2 * np.pi, SIDES + 1)
        ring = np.stack([r * np.cos(a), np.zeros_like(a), r * np.sin(a)], axis=1)
        self.tube = np.stack([ring + [0, TUBE_BOTTOM, 0], ring + [0, TUBE_TOP, 0]])
        self.nose = np.stack([ring + [0, TUBE_TOP, 0],
                              np.tile([0.0, vehicle.length, 0.0], (SIDES + 1, 1))])
        self.legs = [(np.array([r * math.cos(t), LEG_TOP, r * math.sin(t)]),
                      np.array([vehicle.leg_foot_x * math.cos(t), vehicle.leg_foot_y,
                                vehicle.leg_foot_x * math.sin(t)]))
                     for t in Simulation3D.LEG_ANGLES]

    def to_world(self, points, state):
        """Rotate body points by the attitude and place them at the rocket."""
        _, com_y, _ = self.v.mass_properties(state[FUEL])
        q, com = state[QUAT], state[POS]
        p = np.asarray(points, dtype=float)
        flat = p.reshape(-1, 3) - [0.0, com_y, 0.0]
        world = np.array([rot.rotate(q, b) for b in flat]) + com
        return world.reshape(p.shape)

    def draw(self, ax, state, gimbal, throttle):
        """Draw the rocket; returns the artists so they can be removed next frame."""
        out = []
        for shell in (self.tube, self.nose):
            w = self.to_world(shell, state)
            out.append(ax.plot_surface(w[..., 0], w[..., 2], w[..., 1], color=COLORS["body"],
                                       edgecolor=COLORS["dark"], linewidth=0.2, shade=True))
        for top, foot in self.legs:
            out.extend(ax.plot(*_plot(self.to_world([top, foot], state)),
                               color=COLORS["dark"], lw=2))
        # Engine: the thrust pushes along `d`, so the bell and flame point along -d.
        d = thrust_direction_body(gimbal[0], gimbal[1])
        pivot = np.array([0.0, self.v.gimbal_pivot_y, 0.0])
        nozzle = pivot - d * self.v.gimbal_pivot_y
        flame_tip = nozzle - d * (0.35 + 0.9 * throttle)
        out.extend(ax.plot(*_plot(self.to_world([pivot, nozzle], state)),
                           color=COLORS["dark"], lw=4, solid_capstyle="butt"))
        start, tip = self.to_world([nozzle, flame_tip], state)
        if tip[1] < 0.0 < start[1]:            # stop the flame at the ground
            tip = start + (tip - start) * start[1] / (start[1] - tip[1])
        if start[1] > 0.0:
            out.extend(ax.plot(*_plot([start, tip]), color=COLORS["flame"], lw=5, alpha=0.9,
                               solid_capstyle="butt"))
        return out


def _pad(ax, radius):
    a = np.linspace(0, 2 * np.pi, 60)
    ax.plot(radius * np.cos(a), radius * np.sin(a), 0 * a, color=COLORS["pad"], lw=2.5)


def _style(ax):
    ax.set_xlabel("x (m)", labelpad=-8)
    ax.set_ylabel("z (m)", labelpad=-8)
    ax.set_zlabel("height (m)", labelpad=-8)
    ax.tick_params(labelsize=7, pad=-3)
    ax.xaxis.pane.set_facecolor(COLORS["sky"])
    ax.yaxis.pane.set_facecolor(COLORS["sky"])
    ax.zaxis.pane.set_facecolor("#E9E3DC")


def summary_text_3d(outcome):
    if outcome.reason in ("out of fuel", "lost control", "flew away", "timed out"):
        return f"Failed: {outcome.reason}"
    return (f"touchdown {outcome.vertical_speed:.2f} m/s down, "
            f"{outcome.horizontal_speed:.2f} m/s sideways, "
            f"tilt {outcome.tilt_deg:.1f} deg, "
            f"{outcome.miss_distance:.2f} m from centre")


class FlightScene3D:
    """One recorded 3D flight drawn on two 3D axes; `update(i)` draws sample i."""

    HALF = 1.5   # close-up half width (m)

    def __init__(self, vehicle, log, outcome, ax_all, ax_cam, color=COLORS["pid"]):
        a = log.arrays()
        self.t, self.s = a["time"], a["state"]
        self.gimbal, self.throttle = a["gimbal"], a["throttle"]
        self.outcome, self.color = outcome, color
        self.rocket = Rocket3D(vehicle)
        self.ax_all, self.ax_cam = ax_all, ax_cam
        self.pad_r = LIMITS["max_miss_distance"]
        self.drawn = []

        p = self.s[:, POS]
        span = max(np.abs(p[:, 0]).max(), np.abs(p[:, 2]).max(), 8.0) + 2
        ax_all.set_xlim(-span, span)
        ax_all.set_ylim(-span, span)
        ax_all.set_zlim(0, p[:, 1].max() + 3)
        ax_all.set_box_aspect((1, 1, 1.2))
        _style(ax_all)
        _pad(ax_all, self.pad_r)
        ax_all.plot(*_plot(p), color=color, lw=0.8, alpha=0.35)
        (self.trail,) = ax_all.plot([], [], [], color=color, lw=1.8)
        (self.dot,) = ax_all.plot([], [], [], "o", color=color, ms=5)
        # Shadow on the ground shows the sideways position clearly.
        (self.shadow,) = ax_all.plot([], [], [], color=COLORS["dark"], lw=0.8, alpha=0.4)
        ax_all.set_title("Whole flight", fontsize=10)

        ax_cam.set_box_aspect((1, 1, 1))
        for axis in (ax_all, ax_cam):
            axis.view_init(elev=18, azim=-55)
        _style(ax_cam)
        ax_cam.set_title("Close-up (to scale)", fontsize=10)
        self.readout = ax_cam.text2D(0.0, 1.0, "", transform=ax_cam.transAxes, va="top",
                                     family="monospace", fontsize=7.5,
                                     bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        self.banner = ax_cam.text2D(0.5, 0.02, "", transform=ax_cam.transAxes, ha="center",
                                    fontsize=10, fontweight="bold",
                                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="none",
                                              boxstyle="round,pad=0.3"))
        self.banner.set_visible(False)

    @property
    def last(self):
        return len(self.t) - 1

    def update(self, i):
        i = min(i, self.last)
        for artist in self.drawn:
            artist.remove()
        self.drawn.clear()
        st = self.s[i]
        p = self.s[: i + 1, POS]

        self.trail.set_data_3d(p[:, 0], p[:, 2], p[:, 1])
        self.dot.set_data_3d([st[0]], [st[2]], [st[Y]])
        self.shadow.set_data_3d(p[:, 0], p[:, 2], 0 * p[:, 0])

        ax = self.ax_cam
        cx, cz = st[0], st[2]
        cy = max(st[Y], self.HALF - 0.4)       # keep the ground in view near the end
        ax.set_xlim(cx - self.HALF, cx + self.HALF)
        ax.set_ylim(cz - self.HALF, cz + self.HALF)
        ax.set_zlim(cy - self.HALF, cy + self.HALF)
        if cy - self.HALF <= 0.0:
            # Cross marking the pad centre. The 2 m pad edge is in the left view;
            # here it would mostly fall outside the box (3D axes don't clip).
            arm = 0.6
            for dx, dz in ((arm, 0.0), (0.0, arm)):
                xs, zs = np.array([-dx, dx]), np.array([-dz, dz])
                if (abs(xs - cx) <= self.HALF).all() and (abs(zs - cz) <= self.HALF).all():
                    self.drawn.extend(ax.plot(xs, zs, [0, 0], color=COLORS["pad"], lw=2.5))
        self.drawn.extend(self.rocket.draw(ax, st, self.gimbal[i], self.throttle[i]))

        tilt = math.degrees(rot.tilt(st[QUAT]))
        side = math.hypot(st[VX], st[VZ])
        self.readout.set_text(
            f"t       {self.t[i]:5.1f} s\n"
            f"height  {st[Y]:5.1f} m\n"
            f"v down  {-st[VY]:5.1f} m/s\n"
            f"v side  {side:5.1f} m/s\n"
            f"tilt    {tilt:5.1f} deg\n"
            f"gimbals {math.degrees(self.gimbal[i][0]):4.1f}, "
            f"{math.degrees(self.gimbal[i][1]):4.1f} deg\n"
            f"thrott  {100 * self.throttle[i]:5.0f} %")
        if i == self.last:
            ok = self.outcome.success
            self.banner.set_text("LANDED" if ok else self.outcome.reason.upper())
            self.banner.set_color(COLORS["pad"] if ok else COLORS["fail"])
            self.banner.set_visible(True)
        else:
            self.banner.set_visible(False)
        return self.drawn


def animate_flight_3d(log, outcome, vehicle, path, title, fps=12, color=COLORS["pid"]):
    """Save a GIF of one 3D flight: whole flight on the left, close-up on the right."""
    fig = plt.figure(figsize=(8.4, 4.6))
    ax_all = fig.add_subplot(1, 2, 1, projection="3d")
    ax_cam = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=0.0, right=0.97, top=0.86, bottom=0.04, wspace=0.05)
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.005, summary_text_3d(outcome), ha="center", fontsize=8.5,
             color=COLORS["dark"])
    scene = FlightScene3D(vehicle, log, outcome, ax_all, ax_cam, color=color)
    anim = FuncAnimation(fig, scene.update, frames=frame_indices(scene.t, fps), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)
