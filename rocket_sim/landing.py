"""
The rules that decide whether a landing counts as a success.

All limits live here, in one place, so the README and the code
can never disagree.
"""

import math
from dataclasses import dataclass

from .physics import FUEL, OMEGA, THETA, VX, VY, X, Y

LIMITS = {
    "max_vertical_speed": 2.0,              # m/s at touchdown
    "max_horizontal_speed": 1.0,            # m/s at touchdown
    "max_tilt": math.radians(5.0),          # rad from vertical
    "max_tilt_rate": math.radians(10.0),    # rad/s
    "max_miss_distance": 2.0,               # m from pad centre
}

MAX_FLIGHT_TIME = 60.0                       # s before we call it a failure
MAX_TILT_IN_FLIGHT = math.radians(60.0)      # past this the rocket is lost
MAX_CLIMB = 20.0                             # m above the starting height: a landing never climbs this much
MAX_SIDEWAYS = 100.0                         # m from the pad


@dataclass
class Outcome:
    success: bool
    reason: str               # "landed" or what went wrong
    vertical_speed: float     # m/s (positive = downward)
    horizontal_speed: float   # m/s
    tilt_deg: float
    tilt_rate_deg: float
    miss_distance: float      # m
    fuel_used: float          # kg
    flight_time: float        # s


def judge_touchdown(state, fuel_start, time):
    """Grade a touchdown against every limit; report the first failure found."""
    checks = [
        ("too fast vertically", -state[VY] > LIMITS["max_vertical_speed"]),
        ("too fast sideways", abs(state[VX]) > LIMITS["max_horizontal_speed"]),
        ("tipped over", abs(state[THETA]) > LIMITS["max_tilt"]),
        ("rotating too fast", abs(state[OMEGA]) > LIMITS["max_tilt_rate"]),
        ("missed the pad", abs(state[X]) > LIMITS["max_miss_distance"]),
    ]
    failures = [name for name, failed in checks if failed]
    return _outcome(state, fuel_start, time,
                    success=not failures,
                    reason=failures[0] if failures else "landed")


def in_flight_failure(state, start_height):
    """Return a failure reason if the flight is already lost, else None."""
    if state[FUEL] <= 0.0:
        return "out of fuel"
    if abs(state[THETA]) > MAX_TILT_IN_FLIGHT:
        return "lost control"
    if state[Y] > start_height + MAX_CLIMB or abs(state[X]) > MAX_SIDEWAYS:
        return "flew away"
    return None


def failed_outcome(state, fuel_start, time, reason):
    return _outcome(state, fuel_start, time, success=False, reason=reason)


def _outcome(state, fuel_start, time, success, reason):
    return Outcome(
        success=success,
        reason=reason,
        vertical_speed=-state[VY],
        horizontal_speed=abs(state[VX]),
        tilt_deg=math.degrees(abs(state[THETA])),
        tilt_rate_deg=math.degrees(abs(state[OMEGA])),
        miss_distance=abs(state[X]),
        fuel_used=fuel_start - state[FUEL],
        flight_time=time,
    )
