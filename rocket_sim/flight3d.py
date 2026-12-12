"""
Fly one 3D landing attempt, and the rules that grade it.

Same structure and the same limits as 2D (flight.py and landing.py):
physics at 100 Hz, controller at 20 Hz, and a landing only counts if every
limit in landing.LIMITS is met. In 3D, "sideways speed" and "miss
distance" are measured in any horizontal direction, and "tilt rate"
ignores roll (spin about the long axis), which doesn't tip the rocket.
"""

import math

import numpy as np

from rocket_sim.flight import FlightLog
from rocket_sim.landing import (LIMITS, MAX_CLIMB, MAX_FLIGHT_TIME, MAX_SIDEWAYS,
                                MAX_TILT_IN_FLIGHT, Outcome)
from rocket_sim.physics3d import FUEL, VX, VY, VZ, WX, WZ, X, Y, Z, Simulation3D

PHYSICS_DT = 0.01
CONTROL_EVERY = 5


def _outcome(sim, fuel_start, success, reason):
    s = sim.state
    return Outcome(
        success=success,
        reason=reason,
        vertical_speed=-s[VY],
        horizontal_speed=math.hypot(s[VX], s[VZ]),
        tilt_deg=math.degrees(sim.tilt()),
        tilt_rate_deg=math.degrees(math.hypot(s[WX], s[WZ])),
        miss_distance=math.hypot(s[X], s[Z]),
        fuel_used=fuel_start - s[FUEL],
        flight_time=sim.time,
    )


def failed_outcome_3d(sim, fuel_start, reason):
    """The outcome of a flight that ended without a successful touchdown."""
    return _outcome(sim, fuel_start, False, reason)


def judge_touchdown_3d(sim, fuel_start):
    """Grade a touchdown against every limit; report the first failure found."""
    o = _outcome(sim, fuel_start, True, "landed")
    checks = [
        ("too fast vertically", o.vertical_speed > LIMITS["max_vertical_speed"]),
        ("too fast sideways", o.horizontal_speed > LIMITS["max_horizontal_speed"]),
        ("tipped over", math.radians(o.tilt_deg) > LIMITS["max_tilt"]),
        ("rotating too fast", math.radians(o.tilt_rate_deg) > LIMITS["max_tilt_rate"]),
        ("missed the pad", o.miss_distance > LIMITS["max_miss_distance"]),
    ]
    failures = [name for name, failed in checks if failed]
    if failures:
        o.success, o.reason = False, failures[0]
    return o


def in_flight_failure_3d(sim, start_height):
    """Return a failure reason if the flight is already lost, else None."""
    s = sim.state
    if s[FUEL] <= 0.0:
        return "out of fuel"
    if sim.tilt() > MAX_TILT_IN_FLIGHT:
        return "lost control"
    if s[Y] > start_height + MAX_CLIMB or math.hypot(s[X], s[Z]) > MAX_SIDEWAYS:
        return "flew away"
    if sim.time > MAX_FLIGHT_TIME:
        return "timed out"
    return None


def fly_3d(controller, scenario, vehicle, record=False):
    """Run one 3D landing. Returns (Outcome, FlightLog or None).

    The log has the same fields as the 2D one; gimbal holds both hinge
    angles and wind is the (x, y, z) wind, at every physics step."""
    sim = Simulation3D(vehicle, scenario.start_state.copy(), dt=PHYSICS_DT,
                       thrust_scale=scenario.thrust_scale)
    controller.reset()
    log = FlightLog() if record else None
    fuel_start = sim.state[FUEL]
    command, step = (vehicle.min_throttle, np.zeros(2)), 0
    while True:
        wind = scenario.wind.step(PHYSICS_DT)
        if step % CONTROL_EVERY == 0:
            command = controller.act(scenario.measure(sim.state), sim.gimbal)
        sim.step(*command, wind=wind)
        step += 1
        if record:
            log.time.append(sim.time)
            log.state.append(sim.state.copy())
            log.throttle.append(sim.throttle)
            log.gimbal.append(sim.gimbal.copy())
            log.wind.append(np.array(wind, dtype=float))
        if sim.touched_down():
            return judge_touchdown_3d(sim, fuel_start), log
        reason = in_flight_failure_3d(sim, scenario.start_state[Y])
        if reason:
            return failed_outcome_3d(sim, fuel_start, reason), log
