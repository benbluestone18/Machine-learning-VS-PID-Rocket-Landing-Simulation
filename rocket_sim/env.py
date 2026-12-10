"""
Gymnasium environment: the landing problem in the standard form that
reinforcement-learning libraries understand.

Each step the agent (the neural network) sees 8 numbers about the rocket
and answers with 2 numbers (throttle and gimbal). It sees the same noisy
sensors, the same engine limits and the same random scenarios as the PID
controller, so the comparison is fair.

Reward, i.e. how the agent is told whether it did well:
  * every step: a "shaping" reward for progress toward the pad along the
    same descent profile the PID controller flies (fast high up, slow near
    the ground), upright and not drifting,
  * a small cost for fuel burned and for every step spent in the air,
  * at the end: +100 for a successful landing; a touchdown that broke a
    limit loses points in proportion to how far over the limit it was;
    never touching down (hovering until the clock or fuel runs out, or
    tumbling) is the worst result of all.

The ordering matters: an agent that is not sure how to land must still
prefer trying (a hard landing) over hovering, otherwise it learns to hover.
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .flight import CONTROL_EVERY, PHYSICS_DT
from .landing import (LIMITS, MAX_FLIGHT_TIME, failed_outcome, in_flight_failure,
                      judge_touchdown)
from .physics import FUEL, OMEGA, THETA, VX, VY, X, Y, Simulation
from .scenarios import is_landable, make_scenario
from .vehicle import load_vehicle

# Typical sizes of each observed value; dividing by them keeps all inputs near +-1,
# which neural networks learn from much more easily.
OBS_SCALE = np.array([15.0, 50.0, 5.0, 10.0, 0.3, 0.5, 1.0, 1.0], dtype=np.float32)

# Descent profile used by the reward: the same idea as the PID controller's
# (descend fast high up, slow down to a gentle touchdown speed near the ground).
TOUCHDOWN_SPEED = 0.8   # m/s
DESCENT_GAIN = 0.3      # 1/s
MAX_DESCENT = 7.0       # m/s

TIME_COST = 0.05         # reward lost per control step spent in the air
LANDED_REWARD = 100.0
NEVER_LANDED_PENALTY = -150.0   # hovered until timeout / ran out of fuel / tumbled

# Engineering priorities, written as reward weights. "fuel" is the main
# model; "soft" is the priority-change experiment (see docs/report.md).
#   fuel_cost:  reward lost per kg of propellant burned
#   soft_bonus: extra reward on a successful landing, scaled from 0 at the
#               2 m/s limit up to the full value for a 0 m/s touchdown
PRIORITIES = {
    "fuel": dict(fuel_cost=3.0, soft_bonus=0.0),
    "soft": dict(fuel_cost=1.0, soft_bonus=60.0),
}
FUEL_COST = PRIORITIES["fuel"]["fuel_cost"]


class LanderEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, disturbances=True, priority="fuel"):
        super().__init__()
        self.vehicle = load_vehicle()
        self.disturbances = disturbances
        self.priority = priority
        self.fuel_cost = PRIORITIES[priority]["fuel_cost"]
        self.soft_bonus = PRIORITIES[priority]["soft_bonus"]
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(8,), dtype=np.float32)
        # Both actions in [-1, 1]: throttle (mapped onto the engine's 40-100%)
        # and gimbal (mapped onto +-8 degrees).
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.sim = None
        self.scenario = None

    # ------------------------------------------------------------ helpers
    def height_above_ground(self, state):
        _, com_y, _ = self.vehicle.mass_properties(state[FUEL])
        return state[Y] - (com_y - self.vehicle.leg_foot_y)

    def observe(self):
        """The agent's view: noisy sensor readings, scaled to about +-1."""
        s = self.scenario.measure(self.sim.state)
        obs = np.array([
            s[X],
            self.height_above_ground(s),
            s[VX],
            s[VY],
            s[THETA],
            s[OMEGA],
            s[FUEL] / self.vehicle.propellant_capacity,
            self.sim.gimbal / self.vehicle.gimbal_max,
        ], dtype=np.float32)
        return np.clip(obs / OBS_SCALE, -10.0, 10.0)

    def action_to_commands(self, action):
        """Map the agent's two numbers in [-1, 1] onto engine commands."""
        a = np.clip(action, -1.0, 1.0)
        v = self.vehicle
        throttle = v.min_throttle + (a[0] + 1.0) / 2.0 * (1.0 - v.min_throttle)
        gimbal = a[1] * v.gimbal_max
        return float(throttle), float(gimbal)

    def potential(self, state):
        """
        How 'good' the current situation is (higher is better). The reward
        each step is the change in this, so the agent is paid for progress
        and loses the same amount for moving backwards.
        """
        h = max(self.height_above_ground(state), 0.0)
        target_vy = -min(TOUCHDOWN_SPEED + DESCENT_GAIN * h, MAX_DESCENT)
        return -(1.0 * abs(state[X])
                 + 1.0 * h                                # getting lower is progress
                 + 2.0 * abs(state[VX])
                 + 3.0 * abs(state[VY] - target_vy)      # follow the descent profile
                 + 20.0 * abs(state[THETA])
                 + 4.0 * abs(state[OMEGA]))

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.scenario = make_scenario(seed, self.vehicle, self.disturbances)
        else:
            # Train only on scenarios that physics says can be landed.
            while True:
                scenario_seed = int(self.np_random.integers(1_000_000, 2**31 - 1))
                self.scenario = make_scenario(scenario_seed, self.vehicle, self.disturbances)
                if is_landable(self.scenario, self.vehicle):
                    break
        self.sim = Simulation(self.vehicle, self.scenario.start_state.copy(), dt=PHYSICS_DT,
                              thrust_scale=self.scenario.thrust_scale)
        self.fuel_start = self.sim.state[FUEL]
        self.last_potential = self.potential(self.sim.state)
        return self.observe(), {}

    def step(self, action):
        throttle, gimbal = self.action_to_commands(action)
        fuel_before = self.sim.state[FUEL]
        outcome = None
        for _ in range(CONTROL_EVERY):
            wind_x = self.scenario.wind.step(PHYSICS_DT)
            self.sim.step(throttle, gimbal, wind_x)
            if self.sim.touched_down():
                outcome = judge_touchdown(self.sim.state, self.fuel_start, self.sim.time)
                break
            reason = in_flight_failure(self.sim.state, self.scenario.start_state[Y])
            if reason is None and self.sim.time > MAX_FLIGHT_TIME:
                reason = "timed out"
            if reason:
                outcome = failed_outcome(self.sim.state, self.fuel_start, self.sim.time, reason)
                break

        state = self.sim.state
        new_potential = self.potential(state)
        reward = new_potential - self.last_potential
        self.last_potential = new_potential
        reward -= self.fuel_cost * (fuel_before - state[FUEL])
        reward -= TIME_COST

        terminated = outcome is not None
        info = {}
        if terminated:
            reward += self.terminal_reward(outcome)
            info["outcome"] = outcome
            info["is_success"] = outcome.success  # lets training log a success rate
        return self.observe(), float(reward), terminated, False, info

    def terminal_reward(self, outcome):
        if outcome.success:
            limit = LIMITS["max_vertical_speed"]
            softness = max(limit - outcome.vertical_speed, 0.0) / limit
            return LANDED_REWARD + self.soft_bonus * softness
        if outcome.reason in ("out of fuel", "lost control", "flew away", "timed out"):
            return NEVER_LANDED_PENALTY
        # A touchdown that broke a limit: penalty grows with how far over it was,
        # but is capped so that any touchdown still beats never landing.
        excess = (max(outcome.vertical_speed - LIMITS["max_vertical_speed"], 0.0)
                  + max(outcome.horizontal_speed - LIMITS["max_horizontal_speed"], 0.0)
                  + max(outcome.tilt_deg - math.degrees(LIMITS["max_tilt"]), 0.0) / 5.0
                  + max(outcome.miss_distance - LIMITS["max_miss_distance"], 0.0) / 2.0)
        return max(-10.0 - 10.0 * excess, -100.0)


class RLController:
    """Wraps a trained model so it can fly through the same `fly()` runner as PID."""

    def __init__(self, model, vehicle):
        self.model = model
        self.env = LanderEnv()  # only used for its observation / action helpers
        self.env.vehicle = vehicle

    def act(self, measured_state, gimbal_now):
        env = self.env
        obs = np.array([
            measured_state[X],
            env.height_above_ground(measured_state),
            measured_state[VX],
            measured_state[VY],
            measured_state[THETA],
            measured_state[OMEGA],
            measured_state[FUEL] / env.vehicle.propellant_capacity,
            gimbal_now / env.vehicle.gimbal_max,
        ], dtype=np.float32)
        obs = np.clip(obs / OBS_SCALE, -10.0, 10.0)
        action, _ = self.model.predict(obs, deterministic=True)
        return env.action_to_commands(action)
