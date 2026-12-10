"""
Fly one landing attempt from start to touchdown (or failure).

Any controller with an `act(state, gimbal_now) -> (throttle, gimbal)`
method can fly. The physics runs at 100 Hz; the controller is asked for
new commands at 20 Hz and they are held in between, like a real flight
computer.
"""

from dataclasses import dataclass, field

import numpy as np

from .landing import MAX_FLIGHT_TIME, failed_outcome, in_flight_failure, judge_touchdown
from .physics import FUEL, Y, Simulation

PHYSICS_DT = 0.01     # s (100 Hz)
CONTROL_EVERY = 5     # physics steps per controller update (20 Hz)


@dataclass
class FlightLog:
    """Everything recorded during a flight, for plots and animations."""
    time: list = field(default_factory=list)
    state: list = field(default_factory=list)
    throttle: list = field(default_factory=list)
    gimbal: list = field(default_factory=list)
    wind: list = field(default_factory=list)

    def arrays(self):
        return {k: np.array(v) for k, v in self.__dict__.items()}


def fly(controller, scenario, vehicle, record=True):
    """Run one landing. Returns (Outcome, FlightLog or None)."""
    sim = Simulation(vehicle, scenario.start_state.copy(), dt=PHYSICS_DT,
                     thrust_scale=scenario.thrust_scale)
    if hasattr(controller, "reset"):
        controller.reset()
    log = FlightLog() if record else None
    fuel_start = sim.state[FUEL]
    throttle_cmd, gimbal_cmd = vehicle.min_throttle, 0.0
    step = 0

    while True:
        wind_x = scenario.wind.step(PHYSICS_DT)
        if step % CONTROL_EVERY == 0:
            # The controller only sees the sensors' (noisy) view of the rocket.
            throttle_cmd, gimbal_cmd = controller.act(scenario.measure(sim.state), sim.gimbal)
        sim.step(throttle_cmd, gimbal_cmd, wind_x)
        step += 1

        if record:
            log.time.append(sim.time)
            log.state.append(sim.state.copy())
            log.throttle.append(sim.throttle)
            log.gimbal.append(sim.gimbal)
            log.wind.append(wind_x)

        if sim.touched_down():
            return judge_touchdown(sim.state, fuel_start, sim.time), log
        reason = in_flight_failure(sim.state, scenario.start_state[Y])
        if reason is None and sim.time > MAX_FLIGHT_TIME:
            reason = "timed out"
        if reason:
            return failed_outcome(sim.state, fuel_start, sim.time, reason), log
