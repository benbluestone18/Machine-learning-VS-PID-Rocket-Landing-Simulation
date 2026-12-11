"""Checks the 3D PID controller against the 2D one, then flies it in 3D."""

import math

import numpy as np
import pytest

from rocket_sim import physics3d as p3, rotation3d as rot
from rocket_sim.pid3d import PIDController3D
from rocket_sim.pid_controller import PIDController
from rocket_sim.vehicle import load_vehicle


@pytest.fixture(scope="module")
def vehicle():
    return load_vehicle()


def test_same_commands_as_2d_in_the_plane(vehicle):
    # In the X-Y plane the 3D controller should ask for (almost) exactly
    # what the tested 2D controller asks for. The only difference is that
    # 3D measures tilt error as sin(error) instead of error, which is the
    # same thing for small angles.
    theta = math.radians(3)
    s2 = np.array([4.0, 30.0, 1.0, -6.0, theta, 0.02, 2.5])
    s3 = p3.initial_state([4.0, 30.0, 0.0], [1.0, -6.0, 0.0],
                          rot.from_axis_angle([0, 0, 1], theta), [0, 0, 0.02], fuel=2.5)
    throttle2, gimbal2 = PIDController(vehicle, 0.05).act(s2, 0.0)
    throttle3, (ring, engine) = PIDController3D(vehicle, 0.05).act(s3, [0.0, 0.0])
    assert throttle3 == pytest.approx(throttle2, rel=1e-9)
    assert engine == pytest.approx(gimbal2, abs=1e-3)
    assert ring == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("start", [[10, 40, -8], [0, 45, 12], [-12, 50, -12]])
def test_lands_from_diagonal_offsets(vehicle, start):
    # No wind or noise here: this checks the controller can steer in both
    # directions at once. Disturbed, randomised tests come with the 3D
    # scenarios.
    sim = p3.Simulation3D(vehicle, p3.initial_state(
        start, [2, -10, -1], rot.from_axis_angle([1, 0, 1], math.radians(6))))
    controller = PIDController3D(vehicle, dt=0.05)
    command, step = (vehicle.min_throttle, [0.0, 0.0]), 0
    while not sim.touched_down() and sim.time < 60:
        if step % 5 == 0:
            command = controller.act(sim.state, sim.gimbal)
        sim.step(*command)
        step += 1
    s = sim.state
    assert sim.touched_down()
    assert -s[p3.VY] < 2.0                                 # gentle touchdown
    assert math.hypot(s[p3.VX], s[p3.VZ]) < 1.0            # not sliding
    assert sim.tilt() < math.radians(5)                    # upright
    assert math.hypot(s[p3.X], s[p3.Z]) < 2.0              # on the pad
