"""Gymnasium environment: the simplified Panda follows a reference walk in MuJoCo.

Every 20 ms the policy sees the robot's state and the reference now and
0.2 s ahead, and returns one number per joint in [-1, 1]. That number, times
`action_scale` (0.3 rad), is added to the reference joint angle, and a
position controller turns the targets into motor torque at 500 Hz, capped at
each motor's peak torque.

Modes:
  stand   hold the square standing pose
  walk    follow the reference walk; with `rate_range` wider than a single
          value, the walking speed changes during the episode
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import gait, robot, walk
from .randomization import BodyRandomizer, RandomizationSettings
from .reference import Reference, Sample, SpeedCommand
from .rewards import Metrics, RewardWeights, over_rated, reward

DEFAULT_REFERENCE = Path(__file__).resolve().parent / "data" / "three_paw_walk.npz"


class PandaWalkEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, mode: str = "walk", reference_path: str | Path = DEFAULT_REFERENCE,
                 episode_seconds: float = 20.0,
                 rate_range: tuple[float, float] = (1.0, 1.0),
                 rate_change_seconds: tuple[float, float] | None = None,
                 rate_slew_per_s: float = 0.5,
                 kp: float = 120.0, kd: float = 4.0, action_scale: float = 0.3,
                 weights: RewardWeights | None = None,
                 rated_torque_squared: bool = False,
                 randomization: RandomizationSettings | None = None,
                 random_start: bool = True):
        super().__init__()
        if mode not in ("stand", "walk"):
            raise ValueError("mode must be stand or walk")
        low, high = (float(v) for v in rate_range)
        if not 0 < low <= high:
            raise ValueError("rate_range must be positive and ordered")
        if kp <= 0 or kd < 0 or action_scale <= 0:
            raise ValueError("kp and action_scale must be positive, kd nonnegative")
        self.mode = mode
        self.reference = Reference.load(reference_path)
        self.episode_seconds = float(episode_seconds)
        self.rate_range = (low, high)
        self.rate_change_seconds = rate_change_seconds
        self.kp, self.kd, self.action_scale = float(kp), float(kd), float(action_scale)
        self.weights = weights or RewardWeights()
        self.rated_torque_squared = bool(rated_torque_squared)
        self.random_start = bool(random_start)

        self.model = robot.load_model()
        self.data = mujoco.MjData(self.model)
        self.substeps = int(round(walk.CONTROL_DT / self.model.opt.timestep))
        self.joint_low, self.joint_high = robot.joint_limits()
        self.peak = robot.peak_torques()
        self.rated = robot.rated_torques()
        name = lambda kind, n: mujoco.mj_name2id(self.model, kind, n)
        self.root = name(mujoco.mjtObj.mjOBJ_BODY, "body")
        self.floor = name(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_geoms = [name(mujoco.mjtObj.mjOBJ_GEOM, l.foot_geom) for l in robot.LIMBS]
        self.foot_sites = [name(mujoco.mjtObj.mjOBJ_SITE, l.foot_site) for l in robot.LIMBS]
        # Feet and the short paw links may touch the floor; anything else is a fall.
        self.allowed_contact = set(self.foot_geoms) | {
            name(mujoco.mjtObj.mjOBJ_GEOM, f"{l.name}_paw_geom") for l in robot.LIMBS}
        self.randomizer = BodyRandomizer(self.model, self.root,
                                         randomization or RandomizationSettings.none())

        stand_q = gait.stand_pose()
        self.stand = Sample(stand_q, gait.stand_feet(), np.ones(4, dtype=np.uint8), 0)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(robot.NU,), dtype=np.float32)
        size = walk.observation_size(robot.NU)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)

        self.clock = SpeedCommand(slew_per_s=rate_slew_per_s)
        self.elapsed = 0.0
        self.next_rate_change = np.inf
        self.previous_action = np.zeros(robot.NU)
        self.origins = walk.Origins(np.zeros(2), np.zeros(2))
        self.cover_mass_kg = 0.0
        self.last_targets = np.zeros(robot.NU)

    # Reference -------------------------------------------------------------

    def reference_now(self) -> Sample:
        return self.stand if self.mode == "stand" else self.reference.sample(self.clock.clip_time)

    def reference_ahead(self) -> Sample:
        if self.mode == "stand":
            return self.stand
        return self.reference.sample(self.clock.clip_time + walk.LOOKAHEAD_S * self.clock.rate)

    def reference_velocity(self) -> np.ndarray:
        if self.mode == "stand":
            return np.zeros(3)
        return self.reference.world_velocity(self.clock.clip_time, self.clock.rate)

    def set_speed(self, rate: float) -> None:
        """Command a new playback rate (speed / speed at rate 1)."""
        self.clock.target = float(rate)

    # Gym API -------------------------------------------------------------

    def state(self) -> walk.State:
        return walk.State.from_qpos_qvel(self.data.qpos, self.data.qvel)

    def _observation(self) -> np.ndarray:
        return walk.observation(self.state(), self.reference_now(), self.reference_ahead(),
                                self.reference_velocity(), self.previous_action, self.origins)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        self.cover_mass_kg = (self.randomizer.apply(self.data, rng)
                              if self.randomizer.settings.active else 0.0)
        mujoco.mj_resetData(self.model, self.data)
        rate = options.get("rate", float(rng.uniform(*self.rate_range)))
        if "clip_time" in options:
            clip_time = float(options["clip_time"])
        elif self.random_start:
            clip_time = float(rng.uniform(0.0, self.reference.cycle_s))
        else:
            clip_time = 0.0
        self.clock.reset(clip_time, rate)
        self.elapsed = 0.0
        self.next_rate_change = (np.inf if self.rate_change_seconds is None
                                 else float(rng.uniform(*self.rate_change_seconds)))
        now = self.reference_now()
        self.data.qpos[:] = now.q
        self.data.qpos[:2] = 0.0
        if self.mode == "walk":
            # Start moving with the reference, so the first step is not a jolt.
            following = self.reference.sample(clip_time + self.reference.dt)
            mujoco.mj_differentiatePos(self.model, self.data.qvel, self.reference.dt,
                                       now.q, following.q)
            self.data.qvel[:] *= rate
        mujoco.mj_forward(self.model, self.data)
        self.origins = walk.Origins(self.data.qpos[:2].copy(), now.q[:2].copy())
        self.previous_action = np.zeros(robot.NU)
        info = {"cover_mass_kg": self.cover_mass_kg,
                "total_mass_kg": float(self.model.body_mass.sum()),
                "clip_time": clip_time, "rate": rate}
        return self._observation(), info

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (robot.NU,) or not np.all(np.isfinite(action)):
            raise ValueError("action must be a finite vector with one value per motor")
        action = np.clip(action, -1.0, 1.0)
        now = self.reference_now()
        target = walk.joint_targets(action, now.q[7:], self.action_scale,
                                    self.joint_low, self.joint_high)
        self.last_targets = target
        torque_abs = np.zeros(robot.NU)
        torque_sq = np.zeros(robot.NU)
        for _ in range(self.substeps):
            self.data.ctrl[:] = walk.pd_torque(target, self.data.qpos[7:], self.data.qvel[6:],
                                               self.kp, self.kd, self.peak)
            mujoco.mj_step(self.model, self.data)
            torque_abs += np.abs(self.data.actuator_force)
            torque_sq += self.data.actuator_force ** 2
        torque_abs /= self.substeps
        torque_sq /= self.substeps

        self.elapsed += walk.CONTROL_DT
        if self.elapsed >= self.next_rate_change:
            self.clock.target = float(self.np_random.uniform(*self.rate_range))
            self.next_rate_change = self.elapsed + float(
                self.np_random.uniform(*self.rate_change_seconds))
        if self.mode == "walk":
            self.clock.advance(walk.CONTROL_DT)

        metrics, info = self._measure(action, torque_abs, torque_sq)
        r = reward(metrics, self.weights)
        self.previous_action = action
        terminated = metrics.fell
        truncated = self.elapsed >= self.episode_seconds - 1e-9
        return self._observation(), r, terminated, truncated, info

    # Measurement -------------------------------------------------------------

    def _floor_contacts(self) -> tuple[list[bool], bool]:
        feet, forbidden = set(), False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if self.floor not in (c.geom1, c.geom2):
                continue
            other = int(c.geom2 if c.geom1 == self.floor else c.geom1)
            if other in self.foot_geoms:
                feet.add(other)
            elif other not in self.allowed_contact:
                forbidden = True
        return [g in feet for g in self.foot_geoms], forbidden

    def _measure(self, action, torque_abs, torque_sq) -> tuple[Metrics, dict]:
        now = self.reference_now()
        qpos, qvel = self.data.qpos, self.data.qvel
        r = walk.quat_matrix(qpos[3:7])
        ref_r = walk.quat_matrix(now.q[3:7])
        paws = (self.data.site_xpos[self.foot_sites] - qpos[:3]) @ r
        body_velocity = r.T @ qvel[:3]
        ref_velocity = ref_r.T @ self.reference_velocity()
        path_error = self.origins.path_error(qpos[:3], now.q)
        contacts, forbidden = self._floor_contacts()
        tilt = float(np.degrees(np.arccos(np.clip(r[2, 2], -1.0, 1.0))))
        fell = bool(forbidden or tilt > 60.0 or qpos[2] < 0.5 * robot.STAND_HEIGHT_M
                    or not np.all(np.isfinite(qpos)))
        metrics = Metrics(
            orientation_error_rad=float(2 * np.arccos(np.clip(abs(np.dot(now.q[3:7], qpos[3:7])), 0, 1))),
            height_error_m=float(abs(qpos[2] - now.q[2])),
            paw_error_m=float(np.mean(np.linalg.norm(paws - now.paws, axis=1))),
            joint_error_rad=float(np.mean(np.abs(qpos[7:] - now.q[7:]))),
            velocity_error_m_s=float(np.linalg.norm(body_velocity - ref_velocity)),
            path_error_m=float(np.linalg.norm(path_error)),
            forward_speed_error_m_s=float(abs(body_velocity[0] - ref_velocity[0])),
            heading_error_rad=walk.heading_error(r, ref_r),
            over_rated=over_rated(torque_abs, torque_sq, self.rated, self.rated_torque_squared),
            torque_fraction=float(np.mean(torque_abs / self.peak)),
            action_change=float(np.mean((action - self.previous_action) ** 2)),
            fell=fell)
        info = {
            "metrics": metrics,
            "rate": self.clock.rate,
            "forward_speed_m_s": float(body_velocity[0]),
            "reference_speed_m_s": float(ref_velocity[0]),
            "tilt_deg": tilt,
            "feet_down": int(sum(contacts)),
            "reference_feet_down": int(now.contacts.sum()),
            "mean_squared_torque_nm2": torque_sq,
            "base_position": qpos[:3].copy(),
        }
        return metrics, info
