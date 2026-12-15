"""The reward: why training from scratch needs a survival reward and capped
tracking penalties."""

import numpy as np
import pytest

from panda_rl.rewards import Metrics, RewardWeights, over_rated, reward

TICKS_PER_10_S = 500


def bad_walk() -> Metrics:
    """An untrained robot that stays up but wanders far off the path."""
    return Metrics(orientation_error_rad=0.5, height_error_m=0.1, paw_error_m=0.1,
                   joint_error_rad=0.4, velocity_error_m_s=0.3, path_error_m=3.0,
                   forward_speed_error_m_s=0.3, heading_error_rad=1.5, over_rated=0.0,
                   torque_fraction=0.3, action_change=0.1, fell=False)


def falling(m: Metrics) -> Metrics:
    return Metrics(**{**m.__dict__, "fell": True})


def episode_scores(weights: RewardWeights) -> tuple[float, float]:
    walk_on = TICKS_PER_10_S * reward(bad_walk(), weights)
    fall_at_once = reward(falling(bad_walk()), weights)
    return walk_on, fall_at_once


def test_without_survival_reward_falling_pays():
    weights = RewardWeights(alive=0.0, clip_tracking=False)
    walk_on, fall_at_once = episode_scores(weights)
    assert fall_at_once > walk_on


def test_with_survival_reward_and_caps_staying_up_pays():
    walk_on, fall_at_once = episode_scores(RewardWeights())
    assert walk_on > fall_at_once


def test_perfect_tracking_earns_every_imitation_term():
    perfect = Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False)
    w = RewardWeights()
    expected = w.balance * 1.8 + w.paw + w.joint + w.velocity + w.alive
    assert reward(perfect, w) == pytest.approx(expected)


def test_over_rated_counts_only_motors_above_rating():
    rated = np.array([6.0, 1.6])
    assert over_rated(np.array([3.0, 1.6]), np.zeros(2), rated, squared=False) == 0.0
    # 2.0 N·m on a 1.6 N·m motor is 25% over; averaged over two motors.
    assert over_rated(np.array([3.0, 2.0]), np.zeros(2), rated, squared=False) == pytest.approx(0.125)


def test_squared_measure_punishes_bursts():
    """Same mean torque, but bursts heat the motor more."""
    rated = np.array([1.6])
    steady = over_rated(np.array([1.6]), np.array([1.6**2]), rated, squared=True)
    bursty = over_rated(np.array([1.6]), np.array([0.5 * 3.2**2]), rated, squared=True)
    assert steady == 0.0 and bursty > 0.0
