"""
Random starting conditions and wind for 3D landing attempts.

Uses the same difficulty ranges as the 2D scenarios (scenarios.py). Each
sideways quantity (offset, drift, tilt, tilt rate, wind) gets a random
DIRECTION and a random SIZE up to the 2D limit, so the farthest a 3D
start can be from the pad is the same as in 2D.
"""

import math
from dataclasses import dataclass

import numpy as np

from rocket_sim import rotation3d as rot
from rocket_sim.physics import GRAVITY
from rocket_sim.physics3d import FUEL, OMEGA, POS, QUAT, VEL, VY, Y, initial_state
from rocket_sim.scenarios import DIFFICULTY, SENSOR_NOISE, Wind

# Sensor noise, one standard deviation, matching the 2D values.
POS_NOISE = SENSOR_NOISE[0]                 # m
VEL_NOISE = SENSOR_NOISE[2]                 # m/s
TILT_NOISE = SENSOR_NOISE[4]                # rad
RATE_NOISE = SENSOR_NOISE[5]                # rad/s


def random_horizontal(rng, max_size):
    """A vector [x, z] pointing in a random direction, with size up to max_size."""
    angle = rng.uniform(0, 2 * math.pi)
    size = rng.uniform(0, max_size)
    return size * np.array([math.cos(angle), math.sin(angle)])


class Wind3D:
    """Horizontal wind in X and Z: a steady part plus independent gusts in each direction."""

    def __init__(self, steady_xz, gust_strength, rng):
        self.steady = np.asarray(steady_xz, dtype=float)
        self.gust_x = Wind(0.0, gust_strength, rng)
        self.gust_z = Wind(0.0, gust_strength, rng)

    def step(self, dt):
        """Advance the gusts by dt and return the wind vector [x, y, z] (m/s)."""
        return np.array([self.steady[0] + self.gust_x.step(dt), 0.0,
                         self.steady[1] + self.gust_z.step(dt)])


@dataclass
class Scenario3D:
    seed: int
    start_state: np.ndarray
    wind: Wind3D
    thrust_scale: float
    rng: np.random.Generator
    noisy: bool

    def measure(self, true_state):
        """What the sensors report: the truth plus noise. Orientation noise
        is a small random rotation, which keeps the quaternion valid."""
        if not self.noisy:
            return true_state.copy()
        s = true_state.copy()
        s[POS] += POS_NOISE * self.rng.standard_normal(3)
        s[VEL] += VEL_NOISE * self.rng.standard_normal(3)
        wobble = TILT_NOISE * self.rng.standard_normal(3)
        angle = np.linalg.norm(wobble)
        if angle > 0:
            s[QUAT] = rot.multiply(rot.from_axis_angle(wobble, angle), s[QUAT])
        s[OMEGA] += RATE_NOISE * self.rng.standard_normal(3)
        return s


def make_scenario_3d(seed, vehicle, disturbances=True, difficulty="standard"):
    """Draw one random 3D landing attempt (same seed -> same attempt)."""
    d = DIFFICULTY[difficulty]
    rng = np.random.default_rng(seed)
    offset = random_horizontal(rng, d["offset"])
    drift = random_horizontal(rng, d["drift"])
    height = rng.uniform(*d["height"])
    fall = rng.uniform(*d["fall"])
    # Tilt about a random horizontal axis, so the rocket leans in a random direction.
    lean_axis = random_horizontal(rng, 1.0)
    tilt = math.radians(rng.uniform(0, d["tilt"]))
    q = rot.from_axis_angle([lean_axis[0], 0.0, lean_axis[1]], tilt) if tilt > 0 else rot.identity()
    rate = np.radians(random_horizontal(rng, d["tilt_rate"]))
    state = initial_state([offset[0], height, offset[1]], [drift[0], -fall, drift[1]],
                          q, [rate[0], 0.0, rate[1]], fuel=vehicle.propellant_capacity)
    if disturbances:
        wind = Wind3D(random_horizontal(rng, d["wind"]), d["gust"], rng)
        thrust_scale = 1.0 + rng.uniform(-d["thrust_error"], d["thrust_error"])
    else:
        wind = Wind3D([0.0, 0.0], 0.0, rng)
        thrust_scale = 1.0
    return Scenario3D(seed, state, wind, thrust_scale, rng, noisy=disturbances)


def is_landable_3d(scenario, vehicle):
    """Same generous physics check as 2D: can full thrust stop the fall in time?"""
    s = scenario.start_state
    mass, com_y, _ = vehicle.mass_properties(s[FUEL])
    height = s[Y] - (com_y - vehicle.leg_foot_y)
    braking = vehicle.max_thrust * scenario.thrust_scale / mass - GRAVITY
    return braking > 0 and height - s[VY] ** 2 / (2 * braking) > 0


def landable_seeds_3d(vehicle, difficulty, n, first_seed):
    """The first n landable seeds from first_seed, and how many were skipped."""
    seeds, skipped, seed = [], 0, first_seed
    while len(seeds) < n:
        if is_landable_3d(make_scenario_3d(seed, vehicle, difficulty=difficulty), vehicle):
            seeds.append(seed)
        else:
            skipped += 1
        seed += 1
    return seeds, skipped
