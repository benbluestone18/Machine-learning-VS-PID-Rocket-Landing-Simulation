"""Checks that the vehicle and 2D physics behave the way the equations say."""

import math

import numpy as np
import pytest

from rocket_sim.physics import (FUEL, GRAVITY, OMEGA, THETA, VX, VY, Y,
                                Simulation, derivatives, rk4_step)
from rocket_sim.vehicle import load_vehicle


@pytest.fixture(scope="module")
def vehicle():
    return load_vehicle()


def upright_state(height=50.0, fuel=3.0):
    return np.array([0.0, height, 0.0, 0.0, 0.0, 0.0, fuel])


# ---------------------------------------------------------------- vehicle
def test_vehicle_matches_cad(vehicle):
    assert vehicle.dry_mass == pytest.approx(9.0965, abs=1e-3)
    assert vehicle.gimbal_max == pytest.approx(math.radians(8.0))


def test_empty_tank_gives_dry_properties(vehicle):
    m, y, i = vehicle.mass_properties(0.0)
    assert (m, y, i) == (vehicle.dry_mass, vehicle.dry_com_y, vehicle.dry_pitch_inertia)


def test_fuel_adds_mass_and_moves_com_toward_tank(vehicle):
    m, y, _ = vehicle.mass_properties(3.0)
    assert m == pytest.approx(vehicle.dry_mass + 3.0)
    fuel_height = 3.0 / (vehicle.propellant_density * math.pi * vehicle.tank_inner_radius ** 2)
    fuel_com = vehicle.tank_bottom_y + fuel_height / 2
    # Combined CoM lies between the dry CoM and the fuel's CoM.
    assert min(vehicle.dry_com_y, fuel_com) < y < max(vehicle.dry_com_y, fuel_com)


def test_roll_inertia_from_cad(vehicle):
    # A tall, thin rocket is far easier to spin about its long axis than
    # to tip over, so roll inertia must be much smaller than pitch inertia.
    assert vehicle.roll_inertia(0.0) == pytest.approx(0.16178, abs=1e-4)
    assert vehicle.roll_inertia(0.0) < vehicle.mass_properties(0.0)[2] / 5
    # Fuel adds a little roll inertia.
    assert vehicle.roll_inertia(3.0) > vehicle.roll_inertia(0.0)


def test_fuel_fits_in_tank(vehicle):
    fuel_height = vehicle.propellant_capacity / (
        vehicle.propellant_density * math.pi * vehicle.tank_inner_radius ** 2)
    assert fuel_height < 0.796  # inner tank height from the CAD


# ---------------------------------------------------------------- physics
def test_free_fall_matches_textbook(vehicle):
    """With no thrust, the drop after 1 s should be g*t^2/2 (drag is tiny at these speeds)."""
    state = upright_state()
    for _ in range(100):
        state = rk4_step(state, 0.01, vehicle, thrust=0.0, delta=0.0, wind_x=0.0)
    expected_drop = 0.5 * GRAVITY * 1.0 ** 2
    assert 50.0 - state[Y] == pytest.approx(expected_drop, rel=0.01)
    assert state[VY] == pytest.approx(-GRAVITY * 1.0, rel=0.01)


def test_hover_thrust_balances_weight(vehicle):
    mass, _, _ = vehicle.mass_properties(3.0)
    d = derivatives(upright_state(), vehicle, thrust=mass * GRAVITY, delta=0.0, wind_x=0.0)
    assert d[VY] == pytest.approx(0.0, abs=1e-9)
    assert d[VX] == pytest.approx(0.0, abs=1e-9)


def test_zero_gimbal_gives_no_rotation(vehicle):
    d = derivatives(upright_state(), vehicle, thrust=200.0, delta=0.0, wind_x=0.0)
    assert d[OMEGA] == 0.0


def test_positive_gimbal_turns_rocket_clockwise(vehicle):
    d = derivatives(upright_state(), vehicle, thrust=200.0, delta=math.radians(5), wind_x=0.0)
    assert d[OMEGA] < 0.0
    d = derivatives(upright_state(), vehicle, thrust=200.0, delta=math.radians(-5), wind_x=0.0)
    assert d[OMEGA] > 0.0


def test_tilted_thrust_pushes_sideways(vehicle):
    # Nose leaning toward -x (positive theta) should push the rocket toward -x.
    state = upright_state()
    state[THETA] = math.radians(10)
    d = derivatives(state, vehicle, thrust=200.0, delta=0.0, wind_x=0.0)
    assert d[VX] < 0.0


def test_fuel_burns_and_never_goes_negative(vehicle):
    state = upright_state(fuel=0.01)
    for _ in range(500):
        state = rk4_step(state, 0.01, vehicle, thrust=240.0, delta=0.0, wind_x=0.0)
        assert state[FUEL] >= 0.0
    assert state[FUEL] == 0.0


# ---------------------------------------------------------------- limits
def test_throttle_is_clipped_to_engine_range(vehicle):
    sim = Simulation(vehicle, upright_state())
    sim.step(throttle_cmd=0.0, gimbal_cmd=0.0)
    assert sim.throttle_cmd == vehicle.min_throttle
    sim.step(throttle_cmd=5.0, gimbal_cmd=0.0)
    assert sim.throttle_cmd == 1.0


def test_throttle_lags_behind_command(vehicle):
    sim = Simulation(vehicle, upright_state())
    sim.step(throttle_cmd=1.0, gimbal_cmd=0.0)
    assert vehicle.min_throttle < sim.throttle < 1.0   # moving, not there yet
    for _ in range(200):                                # 2 s >> 0.15 s lag
        sim.step(throttle_cmd=1.0, gimbal_cmd=0.0)
    assert sim.throttle == pytest.approx(1.0, abs=1e-3)


def test_gimbal_is_rate_limited_and_clipped(vehicle):
    sim = Simulation(vehicle, upright_state())
    sim.step(throttle_cmd=0.5, gimbal_cmd=math.radians(45))
    # One 0.01 s step at 60 deg/s moves at most 0.6 deg.
    assert sim.gimbal == pytest.approx(math.radians(0.6))
    for _ in range(200):
        sim.step(throttle_cmd=0.5, gimbal_cmd=math.radians(45))
    assert sim.gimbal == pytest.approx(vehicle.gimbal_max)


# ---------------------------------------------------------------- touchdown
def test_touchdown_detection(vehicle):
    _, com_y, _ = vehicle.mass_properties(3.0)
    feet_below_com = com_y - vehicle.leg_foot_y
    assert not Simulation(vehicle, upright_state(height=feet_below_com + 0.01)).touched_down()
    assert Simulation(vehicle, upright_state(height=feet_below_com - 0.01)).touched_down()
