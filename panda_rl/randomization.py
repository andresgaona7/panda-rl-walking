"""A slightly different robot every episode.

The real robot's masses are estimates, no two builds are the same, and it
wears a fabric costume. Each episode therefore scales every link's mass and
inertia, moves the body's centre of mass, and adds a fabric cover whose mass
is spread over the links by their surface area.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class RandomizationSettings:
    mass: float = 0.10              # each link's mass within ±10%
    inertia: float = 0.10           # and its inertia within a further ±10%
    com_offset_m: float = 0.02      # body centre of mass within a 2 cm cube
    cover_fraction_max: float = 0.15  # cover of 0 to 15% of the robot's mass
    cover_jitter: float = 0.5       # each link's share of the cover ±50%

    @classmethod
    def none(cls) -> "RandomizationSettings":
        return cls(0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def active(self) -> bool:
        return bool(self.mass or self.inertia or self.com_offset_m or self.cover_fraction_max)


class BodyRandomizer:
    def __init__(self, model: mujoco.MjModel, root_body: int,
                 settings: RandomizationSettings):
        self.model = model
        self.root = root_body
        self.settings = settings
        self.mass = model.body_mass.copy()
        self.inertia = model.body_inertia.copy()
        self.ipos = model.body_ipos.copy()
        # The cover wraps the outside of each link: share it by the surface
        # of the box around each of the link's geoms.
        area = np.zeros(model.nbody)
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            if body == 0:
                continue
            hx, hy, hz = model.geom_aabb[geom, 3:]
            area[body] += 8.0 * (hx*hy + hy*hz + hx*hz)
        self.cover_weights = area / area.sum()

    def apply(self, data: mujoco.MjData, rng: np.random.Generator) -> float:
        """Sample one robot into the model. Returns the cover's mass, kg."""
        s, model = self.settings, self.model
        mass, inertia, ipos = self.mass.copy(), self.inertia.copy(), self.ipos.copy()
        links = slice(1, model.nbody)
        count = model.nbody - 1
        if s.mass:
            scale = rng.uniform(1 - s.mass, 1 + s.mass, count)
            mass[links] *= scale
            inertia[links] *= scale[:, None]
        if s.inertia:
            inertia[links] *= rng.uniform(1 - s.inertia, 1 + s.inertia, count)[:, None]
        cover = 0.0
        if s.cover_fraction_max:
            cover = float(rng.uniform(0.0, s.cover_fraction_max) * self.mass.sum())
            weights = self.cover_weights.copy()
            if s.cover_jitter:
                weights[links] *= rng.uniform(1 - s.cover_jitter, 1 + s.cover_jitter, count)
                weights /= weights.sum()
            added = cover * weights
            # A thin shell: its inertia is 5/3 of a solid body's of the same
            # mass and size (hollow against solid sphere).
            gyration = np.divide(inertia, mass[:, None], out=np.zeros_like(inertia),
                                 where=mass[:, None] > 0)
            inertia += (5.0 / 3.0) * added[:, None] * gyration
            mass += added
        if s.com_offset_m:
            ipos[self.root] += rng.uniform(-s.com_offset_m, s.com_offset_m, 3)
        model.body_mass[:] = mass
        model.body_inertia[:] = inertia
        model.body_ipos[:] = ipos
        mujoco.mj_setConst(model, data)     # refresh subtree masses and solver weights
        return cover

    def restore(self, data: mujoco.MjData) -> None:
        self.model.body_mass[:] = self.mass
        self.model.body_inertia[:] = self.inertia
        self.model.body_ipos[:] = self.ipos
        mujoco.mj_setConst(self.model, data)
