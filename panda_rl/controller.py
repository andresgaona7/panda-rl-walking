"""Run an exported walking policy outside the training environment.

This is the part of the loop the robot's walking node runs: it is given the
robot's state every 20 ms and returns joint position targets. It needs only
NumPy and the exported folder (see scripts/export_policy.py):

  bundle.json     settings the loop needs, joint names, file hashes
  policy.npz      the actor network: two tanh layers of 128 and a linear output
  reference.npz   the reference walk the policy follows

On the real robot this runs inside a ROS 2 node, with the state coming from
the motor drivers, the IMU and a state estimator. Here it is plain Python,
and scripts/check_export.py checks that it does exactly what the training
environment did.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import walk
from .reference import Reference, SpeedCommand

BUNDLE_FORMAT = 1


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NumpyPolicy:
    """The actor network's mean action, without PyTorch."""

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]):
        self.layers = layers

    @classmethod
    def load(cls, path: str | Path) -> "NumpyPolicy":
        with np.load(path) as saved:
            count = len([k for k in saved.files if k.startswith("w")])
            return cls([(saved[f"w{i}"], saved[f"b{i}"]) for i in range(count)])

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        h = np.asarray(observation, dtype=np.float64)
        for w, b in self.layers[:-1]:
            h = np.tanh(w @ h + b)
        w, b = self.layers[-1]
        return np.clip(w @ h + b, -1.0, 1.0)


@dataclass
class Command:
    """Targets for the next 20 ms. Each motor applies
    kp*(position - q) - kd*qdot, capped at torque_limit."""
    position: np.ndarray
    kp: float
    kd: float
    torque_limit: np.ndarray


class WalkController:
    def __init__(self, bundle_dir: str | Path):
        bundle_dir = Path(bundle_dir)
        bundle = json.loads((bundle_dir / "bundle.json").read_text())
        if bundle["format"] != BUNDLE_FORMAT:
            raise ValueError(f"bundle format {bundle['format']} is not {BUNDLE_FORMAT}")
        for name in ("policy.npz", "reference.npz"):
            if sha256(bundle_dir / name) != bundle["sha256"][name]:
                raise ValueError(f"{name} is not the file this bundle was exported with")
        self.bundle = bundle
        self.joint_names = bundle["joint_names"]
        self.policy = NumpyPolicy.load(bundle_dir / "policy.npz")
        self.reference = Reference.load(bundle_dir / "reference.npz")
        self.action_scale = float(bundle["action_scale"])
        self.kp, self.kd = float(bundle["kp"]), float(bundle["kd"])
        self.low = np.array(bundle["joint_low"])
        self.high = np.array(bundle["joint_high"])
        self.torque_limit = np.array(bundle["peak_torque"])
        self.rate_range = tuple(bundle["rate_range"])
        self.clock = SpeedCommand(slew_per_s=float(bundle["rate_slew_per_s"]))
        self.origins = walk.Origins(np.zeros(2), np.zeros(2))
        self.previous_action = np.zeros(len(self.joint_names))
        self.last_observation = None
        self.last_action = None

    @property
    def speed_at_rate_1(self) -> float:
        return self.reference.speed_m_s

    def set_rate(self, rate: float) -> float:
        """Playback rate, limited to the range the policy was trained on."""
        self.clock.target = float(np.clip(rate, *self.rate_range))
        return self.clock.target

    def set_speed(self, speed_m_s: float) -> float:
        """Forward speed command. Returns the speed that will be walked."""
        return self.set_rate(speed_m_s / self.speed_at_rate_1) * self.speed_at_rate_1

    def start(self, state: walk.State, clip_time: float = 0.0, rate: float = 1.0) -> None:
        """Begin the walk at `clip_time` along the reference, from `state`."""
        rate = float(np.clip(rate, *self.rate_range))
        self.clock.reset(clip_time, rate)
        now = self.reference.sample(clip_time)
        self.origins = walk.Origins(state.base_position[:2].copy(), now.q[:2].copy())
        self.previous_action = np.zeros(len(self.joint_names))

    def tick(self, state: walk.State) -> Command:
        now = self.reference.sample(self.clock.clip_time)
        ahead = self.reference.sample(self.clock.clip_time + walk.LOOKAHEAD_S * self.clock.rate)
        velocity = self.reference.world_velocity(self.clock.clip_time, self.clock.rate)
        observation = walk.observation(state, now, ahead, velocity, self.previous_action,
                                       self.origins)
        action = self.policy(observation)
        target = walk.joint_targets(action, now.q[7:], self.action_scale, self.low, self.high)
        self.previous_action = action
        self.last_observation, self.last_action = observation, action
        self.clock.advance(walk.CONTROL_DT)
        return Command(target, self.kp, self.kd, self.torque_limit)
