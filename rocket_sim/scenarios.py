"""
Random starting conditions and wind for landing attempts.

Every scenario comes from a seed, so the same seed always gives the same
start and the same wind. That is what makes the PID-vs-ML comparison fair:
both controllers fly exactly the same 200 landings.
"""

import math
from dataclasses import dataclass

import numpy as np


# How wrong the sensors can be (one standard deviation of random noise).
# Order matches the state: x, y, vx, vy, theta, omega, fuel.
SENSOR_NOISE = np.array([0.10, 0.10, 0.05, 0.05,
                         math.radians(0.3), math.radians(0.5), 0.0])


@dataclass
class Scenario:
    seed: int
    start_state: np.ndarray   # [x, y, vx, vy, theta, omega, fuel]
    wind: "Wind"
    thrust_scale: float       # true thrust / rated thrust (unknown to controllers)
    rng: np.random.Generator  # drives the sensor noise
    sensor_noise: np.ndarray  # standard deviation per state value

    def measure(self, true_state):
        """What the flight computer's sensors report: the truth plus noise."""
        return true_state + self.sensor_noise * self.rng.standard_normal(len(true_state))


class Wind:
    """
    Horizontal wind = a steady part + gusts.

    The gusts are a "random walk that is pulled back toward zero"
    (an Ornstein-Uhlenbeck process): they wander smoothly instead of
    jumping around, which is roughly how real gusts behave.
    """

    def __init__(self, steady, gust_strength, rng, gust_time=2.0):
        self.steady = steady
        self.gust_strength = gust_strength  # typical gust size (m/s)
        self.gust_time = gust_time          # how long a gust lasts (s)
        self.gust = 0.0
        self.rng = rng

    def step(self, dt):
        """Advance the gusts by dt and return the current wind speed (m/s, +x)."""
        pull_back = -self.gust / self.gust_time * dt
        kick = self.gust_strength * math.sqrt(2 * dt / self.gust_time) * self.rng.standard_normal()
        self.gust += pull_back + kick
        return self.steady + self.gust


# Ranges each random value is drawn from. "standard" is the envelope the
# controllers are designed for; "hard" pushes well past it to find where
# each controller breaks.
DIFFICULTY = {
    "standard": dict(height=(30, 60), fall=(5, 15), offset=15, drift=3, tilt=10,
                     tilt_rate=5, wind=4, gust=1.5, thrust_error=0.05),
    "hard": dict(height=(40, 80), fall=(12, 22), offset=30, drift=6, tilt=20,
                 tilt_rate=10, wind=8, gust=3.0, thrust_error=0.10),
}


def make_scenario(seed, vehicle, disturbances=True, difficulty="standard"):
    """
    Draw one random landing attempt. With disturbances on, it also has
    wind, sensor noise and an engine that is a few percent off its rating.
    """
    d = DIFFICULTY[difficulty]
    rng = np.random.default_rng(seed)
    state = np.array([
        rng.uniform(-d["offset"], d["offset"]),            # x: sideways offset from the pad
        rng.uniform(*d["height"]),                         # y: height of the centre of mass
        rng.uniform(-d["drift"], d["drift"]),              # vx: sideways drift
        -rng.uniform(*d["fall"]),                          # vy: falling speed
        math.radians(rng.uniform(-d["tilt"], d["tilt"])),  # theta: tilt
        math.radians(rng.uniform(-d["tilt_rate"], d["tilt_rate"])),  # omega: tilt rate
        vehicle.propellant_capacity,                       # fuel: full tank
    ])
    if disturbances:
        wind = Wind(steady=rng.uniform(-d["wind"], d["wind"]), gust_strength=d["gust"], rng=rng)
        thrust_scale = 1.0 + rng.uniform(-d["thrust_error"], d["thrust_error"])
        noise = SENSOR_NOISE
    else:
        wind = Wind(steady=0.0, gust_strength=0.0, rng=rng)
        thrust_scale = 1.0
        noise = np.zeros(7)
    return Scenario(seed=seed, start_state=state, wind=wind,
                    thrust_scale=thrust_scale, rng=rng, sensor_noise=noise)


def stopping_margin(scenario, vehicle):
    """
    Height to spare (m) if the engine went straight to full thrust at the
    start: positive means the fall can be stopped before the legs touch.

    This is deliberately generous to the rocket (no throttle lag, no tilt,
    perfect timing), so a negative margin means *no* controller could land
    it, not just that one controller is not good enough.
    """
    from .physics import GRAVITY

    state = scenario.start_state
    mass, com_y, _ = vehicle.mass_properties(state[6])
    height = state[1] - (com_y - vehicle.leg_foot_y)   # legs above the ground
    braking = vehicle.max_thrust * scenario.thrust_scale / mass - GRAVITY
    if braking <= 0:
        return -math.inf
    return height - state[3] ** 2 / (2 * braking)


def is_landable(scenario, vehicle):
    """True unless physics rules out a soft landing (see `stopping_margin`)."""
    return stopping_margin(scenario, vehicle) > 0


def landable_seeds(vehicle, difficulty, n, first_seed):
    """
    The first `n` seeds from `first_seed` on whose scenarios can be landed,
    and how many were skipped. Seeds are only ever skipped for being
    physically impossible, never because some controller failed them.
    """
    seeds, skipped, seed = [], 0, first_seed
    while len(seeds) < n:
        if is_landable(make_scenario(seed, vehicle, difficulty=difficulty), vehicle):
            seeds.append(seed)
        else:
            skipped += 1
        seed += 1
    return seeds, skipped


def nominal_scenario(vehicle):
    """A calm, centred, upright start for demos and debugging."""
    state = np.array([0.0, 40.0, 0.0, -10.0, 0.0, 0.0, vehicle.propellant_capacity])
    rng = np.random.default_rng(0)
    return Scenario(seed=-1, start_state=state, wind=Wind(0.0, 0.0, rng),
                    thrust_scale=1.0, rng=rng, sensor_noise=np.zeros(7))
