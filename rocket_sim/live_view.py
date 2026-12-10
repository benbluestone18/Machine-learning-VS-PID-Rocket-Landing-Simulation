"""
Live training viewer: watch the agent learn while it trains.

Every so often during training, the current network flies one landing
(always the same scenario, so the improvement is easy to see). The
window plays that landing back on the left and draws the learning curve
(landing success rate and average score) on the right.

Training pauses while a landing is being played back, then carries on.
Needs a screen, so run it on your own computer, not on a server.
"""

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .env import RLController
from .flight import fly
from .scenarios import make_scenario
from .visualize import COLORS, FlightScene, frame_indices

WATCH_SEED = 7   # same demo scenario as the PID animation


class LiveViewCallback(BaseCallback):
    def __init__(self, vehicle, every_steps=50_000, playback_speed=2.0, fps=20):
        super().__init__()
        self.vehicle = vehicle
        self.every_steps = every_steps
        self.speed = playback_speed
        self.fps = fps
        self.next_show = every_steps
        self.history = []   # (steps, success rate, mean score)

        plt.ion()
        self.fig = plt.figure(figsize=(12, 5.2))
        grid = self.fig.add_gridspec(2, 3, width_ratios=[0.8, 1.1, 1.3])
        self.ax_all = self.fig.add_subplot(grid[:, 0])
        self.ax_cam = self.fig.add_subplot(grid[:, 1])
        self.ax_success = self.fig.add_subplot(grid[0, 2])
        self.ax_score = self.fig.add_subplot(grid[1, 2], sharex=self.ax_success)
        self.fig.subplots_adjust(left=0.05, right=0.97, top=0.88, bottom=0.1, wspace=0.3, hspace=0.35)
        self.fig.suptitle("Training the landing controller (live)")
        plt.show(block=False)
        plt.pause(0.1)

    def _on_step(self):
        if self.num_timesteps >= self.next_show:
            self.next_show += self.every_steps
            self._record_progress()
            self._fly_and_show()
        # Closing the window stops training cleanly (the model is still saved).
        return plt.fignum_exists(self.fig.number)

    # ------------------------------------------------------------------
    def _record_progress(self):
        successes = list(self.model.ep_success_buffer)
        scores = [ep["r"] for ep in self.model.ep_info_buffer]
        if successes and scores:
            self.history.append((self.num_timesteps, 100 * np.mean(successes), np.mean(scores)))

        if not self.history:
            return
        steps, success, score = np.array(self.history).T
        for ax in (self.ax_success, self.ax_score):
            ax.clear()
            ax.grid(alpha=0.3)
        self.ax_success.plot(steps, success, color=COLORS["pad"], marker="o", ms=3)
        self.ax_success.set_ylim(-2, 102)
        self.ax_success.set_ylabel("landings that\nsucceed (%)")
        self.ax_success.set_title("Recent training landings", fontsize=10)
        self.ax_score.plot(steps, score, color=COLORS["rl"], marker="o", ms=3)
        self.ax_score.set_ylabel("average score")
        self.ax_score.set_xlabel("training steps")

    def _fly_and_show(self):
        controller = RLController(self.model, self.vehicle)
        scenario = make_scenario(WATCH_SEED, self.vehicle)
        outcome, log = fly(controller, scenario, self.vehicle)

        self.ax_all.clear()
        self.ax_cam.clear()
        scene = FlightScene(self.vehicle, log, outcome, self.ax_cam, self.ax_all,
                            color=COLORS["rl"],
                            label=f"After {self.num_timesteps:,} training steps")
        for i in frame_indices(scene.t, self.fps / self.speed, hold_s=0.5):
            if not plt.fignum_exists(self.fig.number):
                return
            scene.update(i)
            plt.pause(1.0 / self.fps)
