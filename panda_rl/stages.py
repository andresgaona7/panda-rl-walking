"""The staged training recipe.

Each stage starts from the policy of the one before it:

  1  stand   hold the square standing pose
  2  walk    the three-feet-down walk at its own speed (rate 1.0, 0.20 m/s)
  3  speed   the same walk with a speed command from 0.05 to 0.22 m/s that
             changes every 4 to 8 s; the step length stays the same and the
             step rhythm changes

Teaching one skill at a time is easier to learn and to debug than teaching
everything at once. On the real robot the recipe went on to turning and to
stopping and starting, which need fitted turning and stopping clips that are
not part of this repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .randomization import RandomizationSettings

TOP_RATE = 0.22 / 0.20          # 0.22 m/s
SLOWEST_RATE = 0.05 / 0.20      # 0.05 m/s


@dataclass
class Stage:
    name: str
    mode: str
    steps: int
    episode_seconds: float
    rate_range: tuple[float, float] = (1.0, 1.0)
    rate_change_seconds: tuple[float, float] | None = None
    learning_rate: float = 3e-4
    exploration_std: float = 0.3
    rated_torque_squared: bool = False
    randomization: RandomizationSettings = field(default_factory=RandomizationSettings)


STAGES = {
    1: Stage("stand", "stand", 300_000, 10.0),
    2: Stage("walk", "walk", 3_000_000, 20.0, learning_rate=1e-4, exploration_std=0.15),
    3: Stage("speed", "walk", 4_000_000, 20.0, (SLOWEST_RATE, TOP_RATE), (4.0, 8.0),
             learning_rate=5e-5, exploration_std=0.1, rated_torque_squared=True),
}
