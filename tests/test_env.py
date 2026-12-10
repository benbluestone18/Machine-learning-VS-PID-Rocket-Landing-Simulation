"""Checks for the machine-learning environment and the scenario generator."""

import math

import numpy as np
from gymnasium.utils.env_checker import check_env

from rocket_sim.env import LanderEnv
from rocket_sim.scenarios import make_scenario
from rocket_sim.vehicle import load_vehicle


def test_env_passes_gymnasium_checker():
    check_env(LanderEnv(), skip_render_check=True)


def test_actions_map_onto_engine_limits():
    env = LanderEnv()
    v = env.vehicle
    assert env.action_to_commands(np.array([-1.0, -1.0])) == (v.min_throttle, -v.gimbal_max)
    assert env.action_to_commands(np.array([1.0, 1.0])) == (1.0, v.gimbal_max)
    throttle, gimbal = env.action_to_commands(np.array([0.0, 0.0]))
    assert math.isclose(throttle, (v.min_throttle + 1.0) / 2)
    assert gimbal == 0.0


def test_same_seed_gives_same_scenario():
    v = load_vehicle()
    a, b = make_scenario(5, v), make_scenario(5, v)
    assert np.array_equal(a.start_state, b.start_state)
    assert a.thrust_scale == b.thrust_scale
    assert [a.wind.step(0.01) for _ in range(10)] == [b.wind.step(0.01) for _ in range(10)]


def test_episode_ends_with_an_outcome():
    env = LanderEnv()
    env.reset(seed=1)
    for _ in range(2000):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated:
            assert "outcome" in info
            return
    raise AssertionError("episode never ended")


def test_full_throttle_flight_ends_as_flew_away():
    env = LanderEnv(disturbances=False)
    env.reset(seed=1)
    for _ in range(2000):
        _, _, terminated, _, info = env.step(np.array([1.0, 0.0]))
        if terminated:
            assert info["outcome"].reason == "flew away"
            return
    raise AssertionError("episode never ended")


def test_reward_ordering_any_touchdown_beats_never_landing():
    """Otherwise the agent learns that hovering is safer than trying to land."""
    from rocket_sim.env import LANDED_REWARD, NEVER_LANDED_PENALTY
    from rocket_sim.landing import Outcome

    env = LanderEnv()
    awful_crash = Outcome(False, "too fast vertically", 30.0, 10.0, 45.0, 90.0, 20.0, 1.0, 5.0)
    hover = Outcome(False, "timed out", 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 60.0)
    assert env.terminal_reward(awful_crash) > env.terminal_reward(hover) == NEVER_LANDED_PENALTY
    assert LANDED_REWARD > env.terminal_reward(awful_crash)


def test_climbing_far_above_the_start_counts_as_flying_away():
    from rocket_sim.landing import MAX_CLIMB, in_flight_failure

    state = np.array([0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 2.0])
    assert in_flight_failure(state, start_height=50.0) is None
    state[1] = 50.0 + MAX_CLIMB + 0.1
    assert in_flight_failure(state, start_height=50.0) == "flew away"


def test_landability_check():
    from rocket_sim.scenarios import is_landable, stopping_margin

    v = load_vehicle()
    scenario = make_scenario(3, v)
    assert is_landable(scenario, v)
    # Same start, but falling far too fast to stop before the ground.
    scenario.start_state[3] = -60.0
    assert stopping_margin(scenario, v) < 0
    assert not is_landable(scenario, v)
