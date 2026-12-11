"""Checks the quaternion maths against cases we can work out by hand."""

import math

import numpy as np
import pytest

from rocket_sim import rotation3d as rot


def test_identity_is_upright():
    q = rot.identity()
    assert np.allclose(rot.rotate(q, rot.UP), rot.UP)
    assert rot.tilt(q) == pytest.approx(0.0)


def test_quarter_turn_about_z_tips_rocket_onto_its_side():
    # Rotating +Y by 90 degrees about +Z points it along -X.
    q = rot.from_axis_angle([0, 0, 1], math.pi / 2)
    assert np.allclose(rot.rotate(q, rot.UP), [-1, 0, 0], atol=1e-12)
    assert rot.tilt(q) == pytest.approx(math.pi / 2)


def test_tilt_matches_angle_in_any_horizontal_direction():
    for axis in ([1, 0, 0], [0, 0, 1], [1, 0, 1]):
        q = rot.from_axis_angle(axis, math.radians(10))
        assert rot.tilt(q) == pytest.approx(math.radians(10))


def test_spinning_about_long_axis_does_not_tilt():
    q = rot.from_axis_angle(rot.UP, 1.0)
    assert rot.tilt(q) == pytest.approx(0.0, abs=1e-12)


def test_two_rotations_combine():
    a = rot.from_axis_angle([0, 0, 1], 0.3)
    b = rot.from_axis_angle([0, 0, 1], 0.5)
    assert np.allclose(rot.multiply(a, b), rot.from_axis_angle([0, 0, 1], 0.8))


def test_derivative_reproduces_steady_spin():
    # Integrate a steady 1 rad/s spin about Z for 1 s; it should end up
    # rotated by 1 rad. Uses small Euler steps plus normalising.
    q = rot.identity()
    dt = 1e-4
    for _ in range(10000):
        q = rot.normalize(q + dt * rot.derivative(q, np.array([0, 0, 1.0])))
    assert np.allclose(q, rot.from_axis_angle([0, 0, 1], 1.0), atol=1e-4)
