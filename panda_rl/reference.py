"""The reference walk the policy follows, played at a commanded rate.

A reference is one step cycle stored at a fixed frame rate, looped forever:
each loop moves the body on by `loop_displacement`. Speed is set by how fast
the cycle is played (the playback rate), not by the step length: rate 1.0 is
the stored walk, rate 0.5 the same steps at half the rhythm and half the
speed.

The training environment and the exported controller both use this class,
so the policy sees the same reference in both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sample:
    q: np.ndarray            # base position, quaternion (w, x, y, z), joints
    paws: np.ndarray         # foot centres in the body frame, (4, 3)
    contacts: np.ndarray     # 1 for a planted foot, (4,)
    frame: int               # index of the stored frame at or before this time


class Reference:
    def __init__(self, t, q, paws, contacts, loop_displacement, speed_m_s):
        self.t = np.asarray(t, dtype=float)
        self.q = np.asarray(q, dtype=float)
        self.paws = np.asarray(paws, dtype=float)
        self.contacts = np.asarray(contacts, dtype=np.uint8)
        self.loop_displacement = np.asarray(loop_displacement, dtype=float)
        self.speed_m_s = float(speed_m_s)
        self.dt = float(self.t[1] - self.t[0])
        self.cycle_s = self.dt * len(self.t)
        if not np.allclose(np.diff(self.t), self.dt):
            raise ValueError("reference frames must be evenly spaced")
        if self.q.shape != (len(self.t), self.q.shape[1]) or self.paws.shape != (len(self.t), 4, 3):
            raise ValueError("reference arrays do not match its frame count")

    @classmethod
    def load(cls, path: str | Path) -> "Reference":
        with np.load(path) as saved:
            return cls(saved["t"], saved["q"], saved["paws"], saved["contacts"],
                       saved["loop_displacement"], saved["speed_m_s"])

    @classmethod
    def from_arrays(cls, arrays: dict) -> "Reference":
        return cls(arrays["t"], arrays["q"], arrays["paws"], arrays["contacts"],
                   arrays["loop_displacement"], arrays["speed_m_s"])

    def _frame(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Frame k of the endless walk (k may pass the end of the cycle)."""
        laps, i = divmod(int(k), len(self.t))
        q = self.q[i].copy()
        q[:3] += laps * self.loop_displacement
        return q, self.paws[i]

    def sample(self, clip_time: float) -> Sample:
        """The reference at `clip_time` seconds along the walk, interpolated."""
        position = clip_time / self.dt
        k = int(np.floor(position))
        alpha = position - k
        q0, p0 = self._frame(k)
        q1, p1 = self._frame(k + 1)
        q = (1 - alpha) * q0 + alpha * q1
        q[3:7] /= np.linalg.norm(q[3:7])
        paws = (1 - alpha) * p0 + alpha * p1
        return Sample(q, paws, self.contacts[k % len(self.t)].copy(), k)

    def world_velocity(self, clip_time: float, rate: float) -> np.ndarray:
        """Body velocity at playback `rate`, world frame, from the frame step."""
        k = int(np.floor(clip_time / self.dt))
        q0, _ = self._frame(k)
        q1, _ = self._frame(k + 1)
        return rate * (q1[:3] - q0[:3]) / self.dt

    def to_arrays(self) -> dict:
        return {"t": self.t, "q": self.q, "paws": self.paws, "contacts": self.contacts,
                "loop_displacement": self.loop_displacement,
                "speed_m_s": np.array(self.speed_m_s)}

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, **self.to_arrays())


class SpeedCommand:
    """Playback rate that follows a target at a limited rate of change.

    The policy is never given the speed as a number: it sees the command
    through the reference's body speed and the joint targets it observes
    ahead.
    """

    def __init__(self, rate: float = 1.0, slew_per_s: float = 0.5):
        self.rate = self.target = float(rate)
        self.slew_per_s = float(slew_per_s)
        self.clip_time = 0.0

    def reset(self, clip_time: float, rate: float) -> None:
        self.clip_time = float(clip_time)
        self.rate = self.target = float(rate)

    def advance(self, dt: float) -> None:
        step = self.slew_per_s * dt
        self.rate += float(np.clip(self.target - self.rate, -step, step))
        self.clip_time += self.rate * dt
