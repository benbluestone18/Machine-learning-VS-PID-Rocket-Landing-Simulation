import importlib.util
from pathlib import Path

import pytest

from rocket_sim.flight3d import fly_3d
from rocket_sim.pid3d import PIDController3D
from rocket_sim.scenarios3d import make_scenario_3d
from rocket_sim.vehicle import load_vehicle

_spec = importlib.util.spec_from_file_location(
    "export_web_landings", Path(__file__).resolve().parent.parent / "scripts" / "export_web_landings.py")
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)


@pytest.fixture(scope="module")
def flight():
    vehicle = load_vehicle()
    return fly_3d(PIDController3D(vehicle, dt=0.05), make_scenario_3d(7, vehicle), vehicle, record=True)


def test_frames_are_20_per_second_and_keep_touchdown(flight):
    outcome, log = flight
    vehicle = load_vehicle()
    f = export.frames(log, vehicle)
    assert f["t"][1] - f["t"][0] == pytest.approx(0.05)
    assert f["t"][-1] == pytest.approx(round(outcome.flight_time, 2))  # the final moment is kept
    n = len(f["t"])
    assert all(len(f[k]) == n for k in ("pos", "vel", "quat", "gimbal", "throttle", "fuel", "com_y"))
    assert len(f["quat"][0]) == 4 and len(f["gimbal"][0]) == 2
    # The centre-of-mass height follows the fuel left, as the vehicle model says.
    assert f["com_y"][-1] == pytest.approx(vehicle.mass_properties(f["fuel"][-1])[1], abs=2e-3)


def test_matches_compares_result_and_reason(flight):
    outcome, _ = flight
    assert export.matches({"success": "True", "reason": "landed"}, outcome)
    assert not export.matches({"success": "False", "reason": "tipped over"}, outcome)
