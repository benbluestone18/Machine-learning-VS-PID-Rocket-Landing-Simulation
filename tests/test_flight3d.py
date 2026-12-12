import math

import numpy as np
import pytest

from rocket_sim import physics3d as p3
from rocket_sim import rotation3d as rot
from rocket_sim.flight3d import fly_3d, judge_touchdown_3d
from rocket_sim.pid3d import PIDController3D
from rocket_sim.scenarios import DIFFICULTY
from rocket_sim.scenarios3d import is_landable_3d, make_scenario_3d
from rocket_sim.vehicle import load_vehicle


@pytest.fixture(scope="module")
def vehicle():
    return load_vehicle()


def test_same_seed_gives_same_scenario(vehicle):
    a = make_scenario_3d(7, vehicle)
    b = make_scenario_3d(7, vehicle)
    assert np.array_equal(a.start_state, b.start_state)
    assert a.thrust_scale == b.thrust_scale


def test_starts_stay_inside_the_2d_limits(vehicle):
    d = DIFFICULTY["standard"]
    for seed in range(200):
        s = make_scenario_3d(seed, vehicle).start_state
        assert math.hypot(s[p3.X], s[p3.Z]) <= d["offset"] + 1e-9
        assert math.hypot(s[p3.VX], s[p3.VZ]) <= d["drift"] + 1e-9
        assert math.degrees(rot.tilt(s[p3.QUAT])) <= d["tilt"] + 1e-9


def test_calm_scenario_has_no_wind_or_noise(vehicle):
    sc = make_scenario_3d(3, vehicle, disturbances=False)
    assert np.allclose(sc.wind.step(0.01), 0.0)
    assert np.array_equal(sc.measure(sc.start_state), sc.start_state)
    assert sc.thrust_scale == 1.0


def test_impossible_fall_is_not_landable(vehicle):
    sc = make_scenario_3d(0, vehicle, disturbances=False)
    sc.start_state[p3.Y] = 5.0          # only 5 m up...
    sc.start_state[p3.VY] = -40.0       # ...falling at 40 m/s: no engine can stop that
    assert not is_landable_3d(sc, vehicle)


def test_roll_does_not_count_as_tipping(vehicle):
    sim = p3.Simulation3D(vehicle, p3.initial_state([0, 0, 0], omega=[0, 3.0, 0]))
    assert judge_touchdown_3d(sim, sim.state[p3.FUEL]).success
    sim.state[p3.WX] = 1.0              # tipping, not rolling
    assert judge_touchdown_3d(sim, sim.state[p3.FUEL]).reason == "rotating too fast"


def test_pid_lands_a_calm_standard_scenario(vehicle):
    sc = make_scenario_3d(1, vehicle, disturbances=False)
    outcome, log = fly_3d(PIDController3D(vehicle, dt=0.05), sc, vehicle, record=True)
    assert outcome.success, outcome.reason
    a = log.arrays()
    n = len(a["time"])
    assert n > 0
    assert a["state"].shape == (n, 14)
    assert a["gimbal"].shape == (n, 2)
    assert a["wind"].shape == (n, 3)
    assert np.all(np.diff(a["time"]) > 0)
