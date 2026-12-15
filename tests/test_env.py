"""The training environment."""

import numpy as np
import pytest

from panda_rl import robot, walk
from panda_rl.env import PandaWalkEnv
from panda_rl.randomization import RandomizationSettings


def test_model_has_twenty_motors_and_about_eleven_and_a_half_kilograms():
    model = robot.load_model()
    assert model.nu == 20 and model.nq == 27
    assert [model.joint(i).name for i in range(1, model.njnt)] == list(robot.JOINT_NAMES)
    assert model.body_mass.sum() == pytest.approx(11.5, abs=0.2)
    np.testing.assert_allclose(model.actuator_ctrlrange[:, 1], robot.peak_torques())


def test_spaces_and_observation_layout():
    env = PandaWalkEnv()
    obs, _ = env.reset(seed=1)
    assert env.action_space.shape == (20,)
    assert obs.shape == env.observation_space.shape == (walk.observation_size(20),)
    # Reference joints now and 0.2 s ahead sit after q, qdot, gyro, gravity
    # and the previous action.
    n = robot.NU
    np.testing.assert_allclose(obs[3*n + 6:4*n + 6], env.reference_now().q[7:], atol=1e-6)
    np.testing.assert_allclose(obs[4*n + 6:5*n + 6], env.reference_ahead().q[7:], atol=1e-6)


def test_zero_action_follows_the_reference_targets():
    env = PandaWalkEnv(random_start=False)
    env.reset(seed=0)
    reference = env.reference_now().q[7:]
    env.step(np.zeros(20))
    np.testing.assert_allclose(env.last_targets, reference)


def test_action_moves_targets_by_at_most_the_action_scale():
    env = PandaWalkEnv(mode="stand")
    env.reset(seed=0)
    env.step(np.full(20, 5.0))      # clipped to 1
    low, high = robot.joint_limits()
    expected = np.clip(env.stand.q[7:] + 0.3, low, high)
    np.testing.assert_allclose(env.last_targets, expected)


def test_standing_still_holds_the_pose():
    env = PandaWalkEnv(mode="stand", episode_seconds=2.0)
    env.reset(seed=0)
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(np.zeros(20))
        assert not terminated
    assert truncated
    assert info["tilt_deg"] < 3.0
    assert info["metrics"].height_error_m < 0.02


def test_speed_command_slews_to_its_target():
    env = PandaWalkEnv(rate_range=(0.25, 1.1), random_start=False)
    env.reset(seed=0, options={"rate": 0.25})
    env.set_speed(1.1)
    rates = []
    for _ in range(150):
        _, _, terminated, _, info = env.step(np.zeros(20))
        rates.append(info["rate"])
        if terminated:
            break
    assert np.max(np.diff(rates)) <= 0.5 * walk.CONTROL_DT + 1e-12
    if len(rates) == 150:
        assert rates[-1] == pytest.approx(1.1)


def test_randomization_stays_inside_its_bounds():
    settings = RandomizationSettings()
    env = PandaWalkEnv(randomization=settings)
    nominal = env.randomizer.mass.sum()
    covers = []
    for seed in range(20):
        _, info = env.reset(seed=seed)
        covers.append(info["cover_mass_kg"])
        assert 0.0 <= info["cover_mass_kg"] <= 0.15 * nominal + 1e-9
        scale = (env.model.body_mass[1:] - env.randomizer.mass[1:]) / env.randomizer.mass[1:]
        assert np.all(scale > -0.1 - 1e-9)        # no link loses more than 10%
        shift = env.model.body_ipos[env.root] - env.randomizer.ipos[env.root]
        assert np.all(np.abs(shift) <= 0.02 + 1e-12)
    assert max(covers) > 1.0          # the cover reaches past a kilogram
    assert np.std(covers) > 0.1       # and changes every episode


def test_cover_is_spread_by_surface_area():
    env = PandaWalkEnv()
    weights = env.randomizer.cover_weights
    assert weights[0] == 0.0 and weights.sum() == pytest.approx(1.0)
    assert weights[env.root] == weights.max()      # the body has the most surface


def test_falling_ends_the_episode():
    env = PandaWalkEnv(mode="stand")
    env.reset(seed=0)
    env.data.qpos[2] = 0.05                           # body on the floor
    env.data.qpos[3:7] = [np.cos(0.6), np.sin(0.6), 0, 0]  # rolled 69 degrees
    _, r, terminated, _, info = env.step(np.zeros(20))
    assert terminated and info["metrics"].fell
    assert r < 0
