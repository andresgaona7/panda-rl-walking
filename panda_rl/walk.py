"""One 20 ms tick of the walking loop, shared by training and deployment.

Each tick: read the robot's state, build the observation (robot state plus
the reference now and 0.2 s ahead), run the policy, add its output to the
reference joint angles, and hand the targets to a position controller that
runs at 500 Hz.

Only NumPy is used here, so the exported controller can run without MuJoCo,
PyTorch or the training code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reference import Sample

CONTROL_DT = 0.02             # policy rate: 50 Hz
PHYSICS_DT = 0.002            # joint controller rate: 500 Hz
LOOKAHEAD_S = 0.20            # how far ahead the policy sees the reference
DOWN = np.array([0.0, 0.0, -1.0])


@dataclass
class State:
    """The robot's state at one instant.

    Position and quaternion (w, x, y, z) are in a fixed world frame with z up
    and the floor at z = 0; linear velocity is in that frame. Angular velocity
    is in the body frame, as a gyroscope gives it.
    """
    base_position: np.ndarray
    base_quaternion: np.ndarray
    base_linear_velocity: np.ndarray
    base_angular_velocity: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray

    @classmethod
    def from_qpos_qvel(cls, qpos: np.ndarray, qvel: np.ndarray) -> "State":
        """From MuJoCo's free-joint layout."""
        return cls(qpos[:3].copy(), qpos[3:7].copy(), qvel[:3].copy(),
                   qvel[3:6].copy(), qpos[7:].copy(), qvel[6:].copy())


def quat_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])


def yaw(rotation: np.ndarray) -> float:
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def heading_error(rotation: np.ndarray, reference_rotation: np.ndarray) -> float:
    """Robot yaw minus reference yaw, wrapped to (-pi, pi]."""
    difference = yaw(rotation) - yaw(reference_rotation)
    return float(np.arctan2(np.sin(difference), np.cos(difference)))


@dataclass
class Origins:
    """Where the robot and the reference were when the walk started.

    The path error compares the distance each has moved since then, so the
    robot does not need to know where in the world the reference began.
    """
    base_xy: np.ndarray
    reference_xy: np.ndarray

    def path_error(self, base_position: np.ndarray, reference_q: np.ndarray) -> np.ndarray:
        return (base_position[:2] - self.base_xy) - (reference_q[:2] - self.reference_xy)


def observation(state: State, now: Sample, ahead: Sample, reference_velocity_world: np.ndarray,
                previous_action: np.ndarray, origins: Origins) -> np.ndarray:
    """The policy's input. See README.md, "Observation", for the layout."""
    r = quat_matrix(state.base_quaternion)
    ref_r = quat_matrix(now.q[3:7])
    error = heading_error(r, ref_r)
    values = np.concatenate((
        state.joint_position, state.joint_velocity, state.base_angular_velocity,
        r.T @ DOWN,                                  # gravity seen by the IMU
        previous_action,
        now.q[7:], ahead.q[7:],                      # reference joints, now and 0.2 s ahead
        ref_r.T @ reference_velocity_world,          # reference body velocity
        [now.q[2]],                                  # reference body height
        ref_r.T @ DOWN,                              # reference tilt
        r.T @ state.base_linear_velocity,            # estimated body velocity
        origins.path_error(state.base_position, now.q),
        [np.sin(error), np.cos(error)],
    ))
    return values.astype(np.float32)


def observation_size(nu: int) -> int:
    return 5 * nu + 3 + 3 + 3 + 1 + 3 + 3 + 2 + 2


def joint_targets(action: np.ndarray, reference_joints: np.ndarray, action_scale: float,
                  low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Reference joint angles plus the policy's offset, inside the joint limits."""
    action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    return np.clip(reference_joints + action_scale * action, low, high)


def pd_torque(target: np.ndarray, q: np.ndarray, qd: np.ndarray, kp: float, kd: float,
              limit: np.ndarray) -> np.ndarray:
    """Joint position control, capped at each motor's peak torque."""
    return np.clip(kp * (target - q) - kd * qd, -limit, limit)
