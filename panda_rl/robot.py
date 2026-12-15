"""A simplified Panda robot for MuJoCo, built from boxes, capsules and spheres.

The real robot's model comes from its CAD and is not part of this repository.
This one keeps what the walking policy depends on: the same 20 joints in the
same limb layout (five in each front leg, four in each rear leg, two in the
head), motors of the same three classes with their peak and rated torque, a
mass of about 11.5 kg, and sphere feet at the tip of each leg. Link lengths,
masses and joint axes are simple round numbers, not the real robot's.

Every leg hangs straight down at zero joint angles. Pitch joints turn about
the body's y axis, so a positive angle swings the foot backward; roll joints
turn about x, so a positive angle moves the foot to the left.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Motor classes: (peak torque, rated continuous torque), N·m, from the public
# datasheets of the motors the robot uses.
MOTORS = {
    "RS02": (17.0, 6.0),
    "RS05": (5.5, 1.6),
    "AK45-36": (24.0, 8.0),
}
ARMATURE = {"RS02": 0.005, "RS05": 0.005, "AK45-36": 0.0236}

STAND_HEIGHT_M = 0.28        # body centre above the floor when standing
FOOT_RADIUS_M = 0.016
UPPER_M = 0.12               # hip (or shoulder) to knee (or elbow)
LOWER_M = 0.11               # knee to hock (or wrist)
PAW_M = 0.05                 # hock (or wrist) to foot centre, kept upright
HIP_X_M = 0.155              # hips and shoulders, ahead of / behind the centre
HIP_Y_M = 0.08               # and to each side
HIP_Z_M = -0.03              # below the body centre
STANCE_Y_M = 0.12            # feet stand this far from the midline


@dataclass(frozen=True)
class Joint:
    name: str
    axis: str                # "x" (roll), "y" (pitch) or "z" (yaw)
    lower: float
    upper: float
    motor: str

    @property
    def peak_torque(self) -> float:
        return MOTORS[self.motor][0]

    @property
    def rated_torque(self) -> float:
        return MOTORS[self.motor][1]


@dataclass(frozen=True)
class Limb:
    name: str
    front: bool
    left: bool
    joints: tuple[str, ...]

    @property
    def hip(self) -> np.ndarray:
        """Where the limb's first joint sits, in the body frame."""
        return np.array([HIP_X_M if self.front else -HIP_X_M,
                         HIP_Y_M if self.left else -HIP_Y_M, HIP_Z_M])

    @property
    def foot_geom(self) -> str:
        return f"{self.name}_foot"

    @property
    def foot_site(self) -> str:
        return f"{self.name}_foot_site"


def _front_leg(side: str) -> list[Joint]:
    # Elbow bends backward: its angle is negative.
    return [Joint(f"front_{side}_hip_roll", "x", -0.6, 0.6, "RS02"),
            Joint(f"front_{side}_hip_pitch", "y", -1.6, 1.6, "RS02"),
            Joint(f"front_{side}_elbow", "y", -2.6, 0.0, "RS02"),
            Joint(f"front_{side}_wrist_pitch", "y", -1.6, 1.6, "RS05"),
            Joint(f"front_{side}_wrist_roll", "x", -0.5, 0.5, "RS05")]


def _rear_leg(side: str) -> list[Joint]:
    # Knee bends forward: its angle is positive.
    return [Joint(f"rear_{side}_hip_roll", "x", -0.6, 0.6, "AK45-36"),
            Joint(f"rear_{side}_hip_pitch", "y", -1.6, 1.6, "RS02"),
            Joint(f"rear_{side}_knee", "y", 0.0, 2.6, "RS02"),
            Joint(f"rear_{side}_hock", "y", -1.6, 1.6, "RS05")]


JOINTS: tuple[Joint, ...] = tuple(
    _front_leg("left") + _front_leg("right") + _rear_leg("left") + _rear_leg("right")
    + [Joint("head_yaw", "z", -1.0, 1.0, "RS05"),
       Joint("head_pitch", "y", -0.8, 0.8, "RS05")])
JOINT_NAMES = tuple(joint.name for joint in JOINTS)

LIMBS: tuple[Limb, ...] = tuple(
    Limb(f"{end}_{side}", end == "front", side == "left",
         tuple(j.name for j in JOINTS if j.name.startswith(f"{end}_{side}_")))
    for end in ("front", "rear") for side in ("left", "right"))
HEAD_JOINTS = ("head_yaw", "head_pitch")

NU = len(JOINTS)             # 20 motors
NQ = 7 + NU                  # free base (position, quaternion) + joints

AXES = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}


def _joint(j: Joint) -> str:
    return (f'<joint name="{j.name}" axis="{AXES[j.axis]}" range="{j.lower} {j.upper}" '
            f'armature="{ARMATURE[j.motor]}"/>')


def _capsule(name: str, length: float, radius: float, mass: float) -> str:
    return (f'<geom name="{name}" type="capsule" fromto="0 0 0 0 0 {-length}" '
            f'size="{radius}" mass="{mass}"/>')


def _leg(limb: Limb) -> str:
    j = {name.split("_", 2)[2]: next(x for x in JOINTS if x.name == name)
         for name in limb.joints}
    x, y, z = limb.hip
    first, mid, last = (("hip_roll", "hip_pitch", "elbow") if limb.front
                        else ("hip_roll", "hip_pitch", "knee"))
    paw_joint = "wrist_pitch" if limb.front else "hock"
    paw = [_joint(j[paw_joint])]
    if limb.front:
        paw.append(_joint(j["wrist_roll"]))
    p = limb.name
    return f"""
      <body name="{p}_hip" pos="{x} {y} {z}">
        {_joint(j[first])}
        <geom name="{p}_hip_motor" type="cylinder" size="0.035 0.025" quat="0.7071 0.7071 0 0" mass="0.45"/>
        <body name="{p}_upper">
          {_joint(j[mid])}
          {_capsule(f"{p}_upper_geom", UPPER_M, 0.02, 0.40)}
          <body name="{p}_lower" pos="0 0 {-UPPER_M}">
            {_joint(j[last])}
            {_capsule(f"{p}_lower_geom", LOWER_M, 0.015, 0.18)}
            <body name="{p}_paw" pos="0 0 {-LOWER_M}">
              {" ".join(paw)}
              {_capsule(f"{p}_paw_geom", PAW_M - FOOT_RADIUS_M, 0.014, 0.06)}
              <geom name="{limb.foot_geom}" type="sphere" pos="0 0 {-PAW_M}" size="{FOOT_RADIUS_M}" mass="0.02" friction="1.2 0.005 0.0001"/>
              <site name="{limb.foot_site}" pos="0 0 {-PAW_M}" size="0.005"/>
            </body>
          </body>
        </body>
      </body>"""


def mjcf() -> str:
    """The robot and a floor as an MJCF document."""
    legs = "".join(_leg(limb) for limb in LIMBS)
    head = {j.name: j for j in JOINTS if j.name in HEAD_JOINTS}
    motors = "\n    ".join(
        f'<motor name="{j.name}_motor" joint="{j.name}" ctrlrange="{-j.peak_torque} {j.peak_torque}"/>'
        for j in JOINTS)
    return f"""<mujoco model="panda_simplified">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint damping="0.05" frictionloss="0.01"/>
    <!-- Robot parts touch the floor, never each other. -->
    <geom contype="1" conaffinity="0" friction="0.8 0.005 0.0001" rgba="0.85 0.85 0.85 1"/>
  </default>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1" friction="1.2 0.005 0.0001" rgba="0.4 0.5 0.4 1"/>
    <body name="body" pos="0 0 {STAND_HEIGHT_M}">
      <freejoint name="root"/>
      <geom name="torso" type="box" size="0.19 0.09 0.06" mass="6.5" rgba="0.1 0.1 0.1 1"/>
      <site name="imu" pos="0 0 0" size="0.01"/>{legs}
      <body name="head_neck" pos="0.21 0 0.05">
        {_joint(head["head_yaw"])}
        <geom name="neck" type="cylinder" size="0.03 0.02" mass="0.25"/>
        <body name="head" pos="0.02 0 0.02">
          {_joint(head["head_pitch"])}
          <geom name="head_geom" type="sphere" pos="0.05 0 0.02" size="0.07" mass="0.30" rgba="0.95 0.95 0.95 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    {motors}
  </actuator>
</mujoco>
"""


def write_mjcf(path: str | Path) -> Path:
    path = Path(path)
    path.write_text(mjcf())
    return path


def load_model():
    """The MuJoCo model, built in memory."""
    import mujoco
    return mujoco.MjModel.from_xml_string(mjcf())


def joint_limits() -> tuple[np.ndarray, np.ndarray]:
    return (np.array([j.lower for j in JOINTS]), np.array([j.upper for j in JOINTS]))


def peak_torques() -> np.ndarray:
    return np.array([j.peak_torque for j in JOINTS])


def rated_torques() -> np.ndarray:
    return np.array([j.rated_torque for j in JOINTS])
