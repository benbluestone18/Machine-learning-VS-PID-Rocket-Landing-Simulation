"""Checks the 3D physics, mainly by comparing it with the tested 2D model."""

import math

import numpy as np
import pytest

from rocket_sim import physics, physics3d as p3, rotation3d as rot
from rocket_sim.vehicle import load_vehicle

NO_WIND = np.zeros(3)


@pytest.fixture(scope="module")
def vehicle():
    return load_vehicle()


def test_free_fall_without_thrust(vehicle):
    s = p3.initial_state([0, 100, 0], fuel=0.0)
    d = p3.derivatives(s, vehicle, 0.0, 0.0, 0.0, NO_WIND)
    assert np.allclose(d[p3.VEL], [0, -physics.GRAVITY, 0])


def test_matches_2d_model_in_the_plane(vehicle):
    # With the ring hinge at zero, a rocket moving in the X-Y plane must
    # behave exactly like the 2D model, which is already tested.
    theta, omega, delta, thrust = 0.2, 0.3, 0.05, 180.0
    s2 = np.array([1.0, 40.0, 2.0, -5.0, theta, omega, 2.0])
    s3 = p3.initial_state([1.0, 40.0, 0.0], [2.0, -5.0, 0.0],
                          rot.from_axis_angle([0, 0, 1], theta),
                          [0.0, 0.0, omega], fuel=2.0)
    d2 = physics.derivatives(s2, vehicle, thrust, delta, wind_x=3.0)
    d3 = p3.derivatives(s3, vehicle, thrust, 0.0, delta, np.array([3.0, 0, 0]))
    assert d3[p3.VX] == pytest.approx(d2[physics.VX])
    assert d3[p3.VY] == pytest.approx(d2[physics.VY])
    assert d3[p3.WZ] == pytest.approx(d2[physics.OMEGA])
    assert d3[p3.FUEL] == pytest.approx(d2[physics.FUEL])
    assert d3[p3.VZ] == pytest.approx(0.0)


def test_ring_hinge_turns_rocket_about_x_only(vehicle):
    s = p3.initial_state([0, 50, 0])
    d = p3.derivatives(s, vehicle, 200.0, math.radians(5), 0.0, NO_WIND)
    assert d[p3.WX] != 0.0
    assert d[p3.WY] == pytest.approx(0.0)   # the engine can't cause roll
    assert d[p3.WZ] == pytest.approx(0.0)
    # The rocket is round, so either hinge gives the same turning strength.
    d_z = p3.derivatives(s, vehicle, 200.0, 0.0, math.radians(5), NO_WIND)
    assert abs(d[p3.WX]) == pytest.approx(abs(d_z[p3.WZ]))


def test_quaternion_stays_unit_length(vehicle):
    s = p3.initial_state([0, 50, 0], omega=[0.4, 0.1, -0.3])
    for _ in range(500):
        s = p3.rk4_step(s, 0.01, vehicle, 200.0, 0.05, -0.04, NO_WIND)
    assert np.linalg.norm(s[p3.QUAT]) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------- Simulation3D
def test_simulation_matches_2d_simulation_in_the_plane(vehicle):
    # Same commands, hardware limits and lag: a whole flight segment in
    # the X-Y plane must track the tested 2D simulation step for step.
    # (Tiny rounding differences build up over 300 steps, hence 1e-6 m.)
    sim2 = physics.Simulation(vehicle, [0.0, 30.0, 1.0, -4.0, 0.05, 0.0, 3.0])
    sim3 = p3.Simulation3D(vehicle, p3.initial_state(
        [0.0, 30.0, 0.0], [1.0, -4.0, 0.0],
        rot.from_axis_angle([0, 0, 1], 0.05)))
    for i in range(300):
        throttle, gimbal = 0.8, 0.1 * math.sin(i / 20)
        sim2.step(throttle, gimbal, wind_x=2.0)
        sim3.step(throttle, [0.0, gimbal], wind=[2.0, 0.0, 0.0])
    assert sim3.state[p3.X] == pytest.approx(sim2.state[physics.X], abs=1e-6)
    assert sim3.state[p3.Y] == pytest.approx(sim2.state[physics.Y], abs=1e-6)
    assert sim3.tilt() == pytest.approx(abs(sim2.state[physics.THETA]), abs=1e-6)
    assert sim3.state[p3.Z] == pytest.approx(0.0, abs=1e-12)


def test_each_hinge_obeys_its_speed_limit(vehicle):
    sim = p3.Simulation3D(vehicle, p3.initial_state([0, 50, 0]))
    sim.step(0.5, [1.0, -1.0])   # ask for far more than the hardware can do
    max_move = vehicle.gimbal_rate * sim.dt
    assert np.allclose(sim.gimbal, [max_move, -max_move])
    for _ in range(200):
        sim.step(0.5, [1.0, -1.0])
    assert np.allclose(sim.gimbal, [vehicle.gimbal_max, -vehicle.gimbal_max])


def test_four_feet_around_the_rocket(vehicle):
    sim = p3.Simulation3D(vehicle, p3.initial_state([0, 5, 0]))
    feet = np.array(sim.foot_positions())
    assert np.allclose(feet[:, 1], feet[0, 1])  # upright: all at one height
    assert np.allclose(np.hypot(feet[:, 0], feet[:, 2]), vehicle.leg_foot_x)
    assert not sim.touched_down()
    sim.state[p3.Y] = 0.0          # lower the rocket into the ground
    assert sim.touched_down()
