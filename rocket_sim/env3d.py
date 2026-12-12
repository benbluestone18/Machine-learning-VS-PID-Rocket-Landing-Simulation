"""
The 3D landing problem as a Gymnasium environment, for training the
machine-learning controller in 3D. It follows env.py (the 2D version)
step for step; only the parts that need a third dimension change.

What the agent sees each step (18 numbers, scaled to about +-1):
  position x, height, position z        where it is
  velocity x, y, z                      how it is moving
  up direction (3)                      which way its long axis points
  side direction (3)                    which way its body X axis points;
                                        with "up" this pins down the full
                                        orientation, so the agent knows
                                        which way each gimbal hinge pushes
  rotation rates (3)                    how fast it is turning
  fuel left, ring hinge, engine hinge   its own engine state

What it answers (3 numbers in [-1, 1]): throttle, ring hinge, engine hinge.

The reward is the same as in 2D (see env.py), with sideways distance,
sideways speed, tilt and tilt rate measured in any horizontal direction.

`hard_fraction` sets how often a practice landing is drawn from the hard
tier instead of the standard one. The 2D model practised on standard
landings only (hard_fraction = 0).
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import rotation3d as rot
from .env import LANDED_REWARD, NEVER_LANDED_PENALTY, PRIORITIES, TIME_COST
from .env import DESCENT_GAIN, MAX_DESCENT, TOUCHDOWN_SPEED
from .flight3d import (CONTROL_EVERY, PHYSICS_DT, failed_outcome_3d, in_flight_failure_3d,
                       judge_touchdown_3d)
from .landing import LIMITS
from .physics3d import FUEL, OMEGA, QUAT, VX, VY, VZ, WX, WZ, X, Y, Z, Simulation3D
from .scenarios3d import is_landable_3d, make_scenario_3d
from .vehicle import load_vehicle

SIDE = np.array([1.0, 0.0, 0.0])   # the body X axis (the ring hinge's axis)

OBS_SCALE = np.array([15.0, 50.0, 15.0,      # position x, height, position z (m)
                      5.0, 10.0, 5.0,        # velocity (m/s)
                      0.3, 1.0, 0.3,         # up direction
                      1.0, 0.3, 1.0,         # side direction
                      0.5, 0.5, 0.5,         # rotation rates (rad/s)
                      1.0, 1.0, 1.0],        # fuel fraction, hinges (fraction of max)
                     dtype=np.float32)


def observation_3d(vehicle, measured_state, gimbal):
    """The agent's 18 inputs, built from (noisy) sensor readings."""
    s = measured_state
    _, com_y, _ = vehicle.mass_properties(s[FUEL])
    height = s[Y] - (com_y - vehicle.leg_foot_y)
    q = s[QUAT]
    obs = np.concatenate([
        [s[X], height, s[Z], s[VX], s[VY], s[VZ]],
        rot.rotate(q, rot.UP),
        rot.rotate(q, SIDE),
        s[OMEGA],
        [s[FUEL] / vehicle.propellant_capacity],
        np.asarray(gimbal) / vehicle.gimbal_max,
    ]).astype(np.float32)
    return np.clip(obs / OBS_SCALE, -10.0, 10.0)


def action_to_commands_3d(vehicle, action):
    """Map the agent's three numbers in [-1, 1] onto (throttle, [ring, engine])."""
    a = np.clip(action, -1.0, 1.0)
    throttle = vehicle.min_throttle + (a[0] + 1.0) / 2.0 * (1.0 - vehicle.min_throttle)
    return float(throttle), np.array([a[1], a[2]]) * vehicle.gimbal_max


class LanderEnv3D(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, disturbances=True, priority="fuel", hard_fraction=0.0):
        super().__init__()
        self.vehicle = load_vehicle()
        self.disturbances = disturbances
        self.hard_fraction = hard_fraction
        self.fuel_cost = PRIORITIES[priority]["fuel_cost"]
        self.soft_bonus = PRIORITIES[priority]["soft_bonus"]
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(18,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.sim = None
        self.scenario = None

    def height_above_ground(self, state):
        _, com_y, _ = self.vehicle.mass_properties(state[FUEL])
        return state[Y] - (com_y - self.vehicle.leg_foot_y)

    def potential(self, state):
        """Same as 2D: higher is better; the reward is the change in this each step."""
        h = max(self.height_above_ground(state), 0.0)
        target_vy = -min(TOUCHDOWN_SPEED + DESCENT_GAIN * h, MAX_DESCENT)
        return -(1.0 * math.hypot(state[X], state[Z])
                 + 1.0 * h
                 + 2.0 * math.hypot(state[VX], state[VZ])
                 + 3.0 * abs(state[VY] - target_vy)
                 + 20.0 * rot.tilt(state[QUAT])
                 + 4.0 * math.hypot(state[WX], state[WZ]))   # roll can't tip it over

    def observe(self):
        return observation_3d(self.vehicle, self.scenario.measure(self.sim.state), self.sim.gimbal)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.scenario = make_scenario_3d(seed, self.vehicle, self.disturbances)
        else:
            # Practise only on landings that physics says can be done.
            while True:
                tier = "hard" if self.np_random.random() < self.hard_fraction else "standard"
                scenario_seed = int(self.np_random.integers(1_000_000, 2**31 - 1))
                self.scenario = make_scenario_3d(scenario_seed, self.vehicle,
                                                 self.disturbances, difficulty=tier)
                if is_landable_3d(self.scenario, self.vehicle):
                    break
        self.sim = Simulation3D(self.vehicle, self.scenario.start_state.copy(), dt=PHYSICS_DT,
                                thrust_scale=self.scenario.thrust_scale)
        self.fuel_start = self.sim.state[FUEL]
        self.last_potential = self.potential(self.sim.state)
        return self.observe(), {}

    def step(self, action):
        throttle, gimbal = action_to_commands_3d(self.vehicle, action)
        fuel_before = self.sim.state[FUEL]
        outcome = None
        for _ in range(CONTROL_EVERY):
            self.sim.step(throttle, gimbal, wind=self.scenario.wind.step(PHYSICS_DT))
            if self.sim.touched_down():
                outcome = judge_touchdown_3d(self.sim, self.fuel_start)
                break
            reason = in_flight_failure_3d(self.sim, self.scenario.start_state[Y])
            if reason:
                outcome = failed_outcome_3d(self.sim, self.fuel_start, reason)
                break

        state = self.sim.state
        new_potential = self.potential(state)
        reward = new_potential - self.last_potential - TIME_COST
        reward -= self.fuel_cost * (fuel_before - state[FUEL])
        self.last_potential = new_potential

        info = {}
        if outcome is not None:
            reward += self.terminal_reward(outcome)
            info["outcome"] = outcome
            info["is_success"] = outcome.success
        return self.observe(), float(reward), outcome is not None, False, info

    def terminal_reward(self, outcome):
        """Same ordering as 2D: landing > a rough touchdown > never touching down."""
        if outcome.success:
            limit = LIMITS["max_vertical_speed"]
            softness = max(limit - outcome.vertical_speed, 0.0) / limit
            return LANDED_REWARD + self.soft_bonus * softness
        if outcome.reason in ("out of fuel", "lost control", "flew away", "timed out"):
            return NEVER_LANDED_PENALTY
        excess = (max(outcome.vertical_speed - LIMITS["max_vertical_speed"], 0.0)
                  + max(outcome.horizontal_speed - LIMITS["max_horizontal_speed"], 0.0)
                  + max(outcome.tilt_deg - math.degrees(LIMITS["max_tilt"]), 0.0) / 5.0
                  + max(outcome.miss_distance - LIMITS["max_miss_distance"], 0.0) / 2.0)
        return max(-10.0 - 10.0 * excess, -100.0)


class RLController3D:
    """Wraps a trained 3D model so it flies through the same fly_3d() runner as the PID."""

    def __init__(self, model, vehicle):
        self.model = model
        self.vehicle = vehicle

    def reset(self):
        pass

    def act(self, measured_state, gimbal_now):
        obs = observation_3d(self.vehicle, measured_state, gimbal_now)
        action, _ = self.model.predict(obs, deterministic=True)
        return action_to_commands_3d(self.vehicle, action)
