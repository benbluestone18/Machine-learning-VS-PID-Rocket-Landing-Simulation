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
