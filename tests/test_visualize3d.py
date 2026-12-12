import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from rocket_sim.flight3d import fly_3d  # noqa: E402
from rocket_sim.pid3d import PIDController3D  # noqa: E402
from rocket_sim.scenarios3d import make_scenario_3d  # noqa: E402
from rocket_sim.vehicle import load_vehicle  # noqa: E402
from rocket_sim.visualize3d import FlightScene3D, Rocket3D  # noqa: E402


@pytest.fixture(scope="module")
def flight():
    vehicle = load_vehicle()
    sc = make_scenario_3d(1, vehicle, disturbances=False)
    outcome, log = fly_3d(PIDController3D(vehicle, dt=0.05), sc, vehicle, record=True)
    return vehicle, outcome, log


def test_rocket_drawn_at_its_position(flight):
    vehicle, _, log = flight
    state = log.arrays()["state"][0]
    nose = Rocket3D(vehicle).to_world([[0.0, vehicle.length, 0.0]], state)[0]
    # Nearly upright at the start, so the nose is about a body length above the feet.
    assert abs(nose[0] - state[0]) < 0.5 and abs(nose[2] - state[2]) < 0.5
    assert nose[1] > state[1]


def test_scene_draws_first_and_last_frame(flight):
    vehicle, outcome, log = flight
    fig = plt.figure()
    scene = FlightScene3D(vehicle, log, outcome, fig.add_subplot(1, 2, 1, projection="3d"),
                          fig.add_subplot(1, 2, 2, projection="3d"))
    assert scene.update(0)
    assert not scene.banner.get_visible()
    scene.update(scene.last)
    assert scene.banner.get_visible() and scene.banner.get_text() == "LANDED"
    plt.close(fig)
