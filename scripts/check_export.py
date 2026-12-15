"""Check an exported policy against the training environment.

    python scripts/check_export.py runs/stage3_speed/export --policy runs/stage3_speed/policy.zip

Checks:

  policy  the NumPy network gives the same actions as the trained PyTorch one
          (needs --policy)
  ticks   while the training environment runs the policy at changing speeds,
          the controller is given the environment's state every tick and must
          compute the same observation, action and joint targets
  drive   the controller alone drives a MuJoCo simulation through a list of
          speed commands; reports the distance walked and whether it fell
          (only meaningful for a trained policy)

The first two must print ok. A policy that runs in a different loop than the
one it was trained in fails without warning on the robot, so this check runs
every time a policy is exported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from panda_rl import robot, walk  # noqa: E402
from panda_rl.controller import WalkController  # noqa: E402
from panda_rl.env import PandaWalkEnv  # noqa: E402

TOLERANCE = {"policy": 1e-4, "observation": 1e-6, "targets": 1e-9}


def check_policy(model, controller: WalkController, observations: np.ndarray) -> float:
    """Largest difference between the PyTorch and the NumPy actions."""
    torch_actions, _ = model.predict(observations, deterministic=True)
    numpy_actions = np.array([controller.policy(o) for o in observations])
    return float(np.max(np.abs(torch_actions - numpy_actions)))


def check_ticks(bundle_dir: Path, seconds: float = 20.0, seed: int = 0) -> dict:
    """Run env and controller side by side; return the largest differences
    and the observations seen (for check_policy)."""
    controller = WalkController(bundle_dir)
    env = PandaWalkEnv(mode="walk", reference_path=bundle_dir / "reference.npz",
                       episode_seconds=seconds + 1.0, rate_range=tuple(controller.rate_range),
                       kp=controller.kp, kd=controller.kd, action_scale=controller.action_scale,
                       rate_slew_per_s=controller.clock.slew_per_s, random_start=False)
    rng = np.random.default_rng(seed)
    worst = {"observation": 0.0, "action": 0.0, "targets": 0.0}
    observations, restarts = [], 0

    def restart():
        start_time = float(rng.uniform(0.0, controller.reference.cycle_s))
        start_rate = float(rng.uniform(*controller.rate_range))
        obs, _ = env.reset(seed=int(rng.integers(1 << 31)),
                           options={"clip_time": start_time, "rate": start_rate})
        controller.start(env.state(), start_time, start_rate)
        return obs

    obs = restart()
    ticks = int(round(seconds / walk.CONTROL_DT))
    for tick in range(ticks):
        if tick % 100 == 0:                       # a new speed every 2 s
            rate = float(rng.uniform(*controller.rate_range))
            env.set_speed(rate)
            controller.set_rate(rate)
        command = controller.tick(env.state())
        action = controller.policy(obs)           # what the env-side policy does
        worst["observation"] = max(worst["observation"],
                                   float(np.max(np.abs(controller.last_observation - obs))))
        worst["action"] = max(worst["action"], float(np.max(np.abs(controller.last_action - action))))
        observations.append(obs)
        obs, _, terminated, truncated, _ = env.step(action)
        worst["targets"] = max(worst["targets"], float(np.max(np.abs(command.position - env.last_targets))))
        if terminated or truncated:
            restarts += 1
            obs = restart()
    return {**worst, "restarts": restarts, "observations": np.array(observations)}


def drive(bundle_dir: Path, speeds: list[float], seconds_each: float = 8.0) -> dict:
    """The controller alone walks a simulated robot through `speeds` (m/s)."""
    controller = WalkController(bundle_dir)
    model = robot.load_model()
    data = mujoco.MjData(model)
    start = controller.reference.sample(0.0)
    data.qpos[:] = start.q
    data.qpos[:2] = 0.0
    mujoco.mj_forward(model, data)
    controller.start(walk.State.from_qpos_qvel(data.qpos, data.qvel), 0.0,
                     speeds[0] / controller.speed_at_rate_1)
    substeps = int(round(walk.CONTROL_DT / model.opt.timestep))
    segments = []
    for speed in speeds:
        walked = controller.set_speed(speed)
        x0 = data.qpos[:2].copy()
        for _ in range(int(round(seconds_each / walk.CONTROL_DT))):
            command = controller.tick(walk.State.from_qpos_qvel(data.qpos, data.qvel))
            for _ in range(substeps):
                data.ctrl[:] = walk.pd_torque(command.position, data.qpos[7:], data.qvel[6:],
                                              command.kp, command.kd, command.torque_limit)
                mujoco.mj_step(model, data)
            up = walk.quat_matrix(data.qpos[3:7])[2, 2]
            if data.qpos[2] < 0.5 * robot.STAND_HEIGHT_M or up < 0.5:
                segments.append({"command_m_s": walked, "fell": True})
                return {"segments": segments, "fell": True}
        distance = float(np.linalg.norm(data.qpos[:2] - x0))
        segments.append({"command_m_s": round(walked, 3),
                         "measured_m_s": round(distance / seconds_each, 3), "fell": False})
    return {"segments": segments, "fell": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("--policy", type=Path, help="the policy.zip that was exported")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--drive", type=float, nargs="*", metavar="M_S",
                        help="also drive a simulation at these speeds, e.g. --drive 0.2 0.05 0.22")
    args = parser.parse_args()

    ticks = check_ticks(args.export, args.seconds)
    result = {"ticks": "ok" if (ticks["observation"] <= TOLERANCE["observation"]
                                and ticks["action"] <= TOLERANCE["policy"]
                                and ticks["targets"] <= TOLERANCE["targets"]) else "FAILED"}
    print("ticks:", {k: v for k, v in ticks.items() if k != "observations"})
    if args.policy:
        from train import CriticRatePPO
        model = CriticRatePPO.load(args.policy, device="cpu")
        difference = check_policy(model, WalkController(args.export), ticks["observations"])
        print(f"policy: largest action difference {difference:.2e}")
        result["policy"] = "ok" if difference <= TOLERANCE["policy"] else "FAILED"
    if args.drive:
        result["drive"] = drive(args.export, args.drive)
    print(json.dumps(result, indent=2))
    if "FAILED" in (result["ticks"], result.get("policy")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
