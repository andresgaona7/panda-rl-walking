"""The reward for one 20 ms tick.

Three groups of terms:

- Imitation: stay close to the reference body orientation and height, foot
  positions, joint angles and body velocity. Each is a bell curve of the
  error, between 0 and its weight.
- Path: penalties for drifting from the reference path, for speed error and
  for heading error. Each error is capped (`clip_tracking`).
- Survival and effort: a reward for every tick the robot is still up, a
  penalty for motor torque above the motor's rated (continuous) torque, small
  penalties for total torque and for jerky actions, and a penalty for falling.

Why the cap and the survival reward: with uncapped tracking penalties and no
reward for staying up, an untrained robot that walks badly collects a large
negative score, and one that falls at once only pays the fall penalty. On the
real robot's model, the first policy trained that way learned to fall: its
episodes shrank from 10 s to 1.3 s. `tests/test_rewards.py` reproduces the arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Metrics:
    """Errors and loads measured after one tick."""
    orientation_error_rad: float
    height_error_m: float
    paw_error_m: float              # mean foot-position error, body frame
    joint_error_rad: float          # mean absolute joint error
    velocity_error_m_s: float       # body velocity against the reference
    path_error_m: float             # distance from the reference path
    forward_speed_error_m_s: float
    heading_error_rad: float
    over_rated: float               # mean excess of torque over rated, per motor
    torque_fraction: float          # mean |torque| / peak torque
    action_change: float            # mean squared change of the action
    fell: bool


@dataclass
class RewardWeights:
    balance: float = 0.5
    paw: float = 0.5
    joint: float = 0.5
    velocity: float = 0.5
    alive: float = 1.0
    path: float = 0.4
    forward_speed: float = 0.9
    heading: float = 0.6
    rated_torque: float = 2.0
    torque: float = 0.05
    action_change: float = 0.02
    fall: float = 10.0
    clip_tracking: bool = True


# Caps on the tracking errors when clip_tracking is on: m, m/s, rad.
CLIP = {"path": 1.0, "forward_speed": 1.0, "heading": 1.0}


def reward(m: Metrics, w: RewardWeights) -> float:
    cap = (lambda name, value: min(value, CLIP[name])) if w.clip_tracking else (lambda _, v: v)
    imitation = (w.balance * (np.exp(-2.0 * m.orientation_error_rad**2)
                              + 0.8 * np.exp(-30.0 * m.height_error_m**2))
                 + w.paw * np.exp(-40.0 * m.paw_error_m**2)
                 + w.joint * np.exp(-3.0 * m.joint_error_rad**2)
                 + w.velocity * np.exp(-15.0 * m.velocity_error_m_s**2))
    path = (w.path * cap("path", m.path_error_m)
            + w.forward_speed * cap("forward_speed", m.forward_speed_error_m_s)
            + w.heading * cap("heading", abs(m.heading_error_rad)))
    effort = (w.rated_torque * m.over_rated + w.torque * m.torque_fraction
              + w.action_change * m.action_change)
    total = imitation - path - effort + w.alive
    if m.fell:
        total -= w.fall
    return float(total)


def over_rated(mean_abs_torque: np.ndarray, mean_squared_torque: np.ndarray,
               rated: np.ndarray, squared: bool) -> float:
    """How far motors run above their rated torque, averaged over motors.

    With `squared`, the measure is torque squared against rated squared,
    which follows motor heating, so short bursts count for more than their
    average. Motors within rating add nothing.
    """
    if squared:
        excess = mean_squared_torque / rated**2 - 1.0
    else:
        excess = mean_abs_torque / rated - 1.0
    return float(np.mean(np.maximum(excess, 0.0)))
