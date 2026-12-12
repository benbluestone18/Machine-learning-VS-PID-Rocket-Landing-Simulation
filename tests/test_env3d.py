import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rocket_sim.env3d import LanderEnv3D, RLController3D, action_to_commands_3d
from rocket_sim.flight3d import fly_3d
from rocket_sim.scenarios3d import make_scenario_3d


@pytest.fixture(scope="module")
def env():
    return LanderEnv3D()


def test_follows_the_gymnasium_rules():
    check_env(LanderEnv3D(), skip_render_check=True)


def test_actions_map_onto_engine_limits(env):
    v = env.vehicle
    throttle, gimbal = action_to_commands_3d(v, [-1.0, 1.0, -1.0])
    assert throttle == pytest.approx(v.min_throttle)
    assert np.allclose(gimbal, [v.gimbal_max, -v.gimbal_max])
    throttle, _ = action_to_commands_3d(v, [5.0, 0.0, 0.0])    # out of range is clipped
    assert throttle == pytest.approx(1.0)


def test_same_seed_gives_same_start(env):
    a, _ = env.reset(seed=11)
    b, _ = env.reset(seed=11)
    assert a.shape == (18,)
    assert np.array_equal(a, b)


def test_every_episode_ends(env):
    env.reset(seed=3)
    for _ in range(2000):                       # 2000 steps = 100 s, past the time limit
        _, _, terminated, _, info = env.step(np.zeros(3, dtype=np.float32))
        if terminated:
            assert "outcome" in info
            return
    pytest.fail("episode never ended")


def test_hard_fraction_sets_the_practice_mix():
    from rocket_sim.physics3d import VY

    def fastest_fall(hard_fraction):
        env = LanderEnv3D(hard_fraction=hard_fraction)
        env.reset(seed=0)                        # seeds the practice-landing draws
        falls = []
        for _ in range(40):
            env.reset()
            falls.append(-env.scenario.start_state[VY])
        return max(falls)

    assert fastest_fall(0.0) <= 15.0             # standard tier falls at 5-15 m/s
    assert fastest_fall(1.0) > 15.0              # hard tier falls at 12-22 m/s


class Hover:
    """A stand-in for a trained model: always full throttle, engine straight."""
    def predict(self, obs, deterministic=True):
        assert obs.shape == (18,)
        return np.array([1.0, 0.0, 0.0]), None


def test_controller_flies_through_the_3d_runner(env):
    outcome, _ = fly_3d(RLController3D(Hover(), env.vehicle),
                        make_scenario_3d(1, env.vehicle, disturbances=False), env.vehicle)
    assert outcome.reason == "flew away"        # full throttle climbs, as it should
