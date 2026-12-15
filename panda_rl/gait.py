"""A procedural reference walk with three feet on the ground at all times.

On the real robot the reference came from generated dog motion fitted to the
robot's model. That pipeline and its clips are not part of this repository.
This module makes a stand-in with the same character, so training can start
without it: a slow walk in which one foot swings at a time, in the order
rear left, front left, rear right, front right, while the body sways away
from the swinging side.

Planted feet never slide on the floor (on the real robot, sliding planted
feet in the reference pushed the feet against each other through the floor
and overloaded the wrist and hock motors). The last link of each leg stays
upright.

The walk is stored as one step cycle; `reference.Reference` loops it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import robot

# Swing order and the phase at which each limb starts its swing.
SWING_PHASE = {"rear_left": 0.0, "front_left": 0.25, "rear_right": 0.5, "front_right": 0.75}


@dataclass(frozen=True)
class GaitSettings:
    cycle_s: float = 1.0           # one step of every foot, at playback rate 1
    speed_m_s: float = 0.20        # body speed at playback rate 1
    swing_height_m: float = 0.04
    sway_m: float = 0.02           # side-to-side body sway
    body_height_m: float = robot.STAND_HEIGHT_M
    rate_hz: float = 100.0         # stored frames per second of clip time

    @property
    def swing_fraction(self) -> float:
        return 0.25                # one foot of four at a time

    @property
    def stride_m(self) -> float:
        return self.speed_m_s * self.cycle_s


def leg_ik(limb: robot.Limb, foot_body: np.ndarray) -> np.ndarray:
    """Joint angles that put the limb's foot centre at `foot_body`.

    `foot_body` is in the body frame. The hip roll tilts the leg's plane
    toward the foot; in that plane the upper and lower links form a two-link
    chain to the wrist (or hock), and the last joint cancels the pitch of the
    other two so the paw link stays upright. A front leg's wrist roll is 0.
    """
    p = np.asarray(foot_body, dtype=float) - limb.hip
    roll = np.arctan2(p[1], -p[2])
    # In the rolled plane the foot is straight below or ahead/behind the hip.
    x, z = p[0], -np.hypot(p[1], p[2]) + robot.PAW_M
    a, b = robot.UPPER_M, robot.LOWER_M
    d2 = x * x + z * z
    cos_knee = (d2 - a * a - b * b) / (2 * a * b)
    if not -1.0 <= cos_knee <= 1.0:
        raise ValueError(f"{limb.name}: foot {foot_body} is out of reach")
    knee = np.arccos(cos_knee) * (-1.0 if limb.front else 1.0)
    phi = np.arctan2(-x, -z)
    pitch = phi - np.arctan2(b * np.sin(knee), a + b * np.cos(knee))
    paw = -(pitch + knee)
    angles = [roll, pitch, knee, paw]
    if limb.front:
        angles.append(0.0)
    return np.array(angles)


def stand_feet() -> np.ndarray:
    """Foot centres in the body frame for the square stand, limb order."""
    z = robot.FOOT_RADIUS_M - robot.STAND_HEIGHT_M
    return np.array([[limb.hip[0], robot.STANCE_Y_M if limb.left else -robot.STANCE_Y_M, z]
                     for limb in robot.LIMBS])


def pose_from_feet(feet_body: np.ndarray) -> np.ndarray:
    """The 20 joint angles for four foot positions; the head looks ahead."""
    q = np.zeros(robot.NU)
    index = {name: i for i, name in enumerate(robot.JOINT_NAMES)}
    for limb, foot in zip(robot.LIMBS, feet_body):
        q[[index[n] for n in limb.joints]] = leg_ik(limb, foot)
    return q


def stand_pose() -> np.ndarray:
    """Full qpos (base position, quaternion, joints) for the square stand."""
    return np.concatenate(([0.0, 0.0, robot.STAND_HEIGHT_M, 1.0, 0.0, 0.0, 0.0],
                           pose_from_feet(stand_feet())))


def _smooth(s: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 - np.cos(np.pi * s))


def make_walk(settings: GaitSettings = GaitSettings()) -> dict[str, np.ndarray]:
    """One step cycle of the walk.

    Returns arrays over the cycle's frames: `t` (s), `q` (base and joints),
    `paws` (foot centres in the body frame), `contacts` (1 for a planted
    foot), and `loop_displacement`, how far the body moves in one cycle.
    """
    s = settings
    frames = int(round(s.cycle_s * s.rate_hz))
    t = np.arange(frames) / s.rate_hz
    cycle = t / s.cycle_s
    stride = s.stride_m
    duty = 1.0 - s.swing_fraction
    stand = stand_feet()

    body = np.zeros((frames, 3))
    body[:, 0] = s.speed_m_s * t
    # Shift right while the left feet swing (first half), left after.
    body[:, 1] = -s.sway_m * np.sin(2 * np.pi * cycle)
    body[:, 2] = s.body_height_m

    paws = np.zeros((frames, 4, 3))
    contacts = np.ones((frames, 4), dtype=np.uint8)
    for k, limb in enumerate(robot.LIMBS):
        offset = SWING_PHASE[limb.name]
        phase = (cycle - offset) % 1.0
        laps = np.floor(cycle - offset)          # swings finished before this one
        # Body-frame x at touchdown is the stand position plus half the
        # body-frame excursion, so each foot works evenly ahead of and behind
        # its hip.
        start = stand[k, 0] + stride * (offset - duty / 2)
        swinging = phase < s.swing_fraction
        progress = np.where(swinging, _smooth(phase / s.swing_fraction), 1.0)
        world_x = start + stride * (laps + progress)
        world_z = robot.FOOT_RADIUS_M + np.where(
            swinging, s.swing_height_m * np.sin(np.pi * phase / s.swing_fraction), 0.0)
        paws[:, k, 0] = world_x - body[:, 0]
        paws[:, k, 1] = stand[k, 1] - body[:, 1]
        paws[:, k, 2] = world_z - body[:, 2]
        contacts[:, k] = ~swinging

    q = np.zeros((frames, robot.NQ))
    q[:, :3] = body
    q[:, 3] = 1.0
    for i in range(frames):
        q[i, 7:] = pose_from_feet(paws[i])
    return {"t": t, "q": q, "paws": paws, "contacts": contacts,
            "loop_displacement": np.array([stride, 0.0, 0.0]),
            "cycle_s": np.array(s.cycle_s), "speed_m_s": np.array(s.speed_m_s)}
