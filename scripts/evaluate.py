"""Play a trained policy at several speeds and print a results table.

    python scripts/evaluate.py runs/stage3_speed/policy.zip
    python scripts/evaluate.py runs/stage2_walk/policy.zip --speeds 0.20 --seconds 29
    python scripts/evaluate.py runs/stage3_speed/policy.zip --cover-kg 1.7

One run per speed, without randomization, on a flat floor. Columns: the
speed measured over the run, the mean distance from the reference path, the
largest body tilt, the share of time with fewer than three feet down, and the
RMS torque of the busiest wrist or hock motor as a share of its rated torque.
One run per speed shows the policy works; it is not a robustness test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from panda_rl import robot, walk  # noqa: E402
from panda_rl.env import PandaWalkEnv  # noqa: E402
from panda_rl.randomization import RandomizationSettings  # noqa: E402

# The small motors at the end of each leg run closest to their rating.
PAW_MOTORS = [i for i, j in enumerate(robot.JOINTS)
              if j.name.endswith(("wrist_pitch", "hock"))]


def run(model, speed: float, seconds: float, seed: int, cover_kg: float = 0.0) -> dict:
    env = PandaWalkEnv(mode="walk", episode_seconds=seconds, random_start=False,
                       randomization=RandomizationSettings.none())
    rate = speed / env.reference.speed_m_s
    env.rate_range = (rate, rate)
    if cover_kg:
        # A fixed cover of this mass, spread over the links by surface area.
        env.model.body_mass[:] += cover_kg * env.randomizer.cover_weights
        mujoco.mj_setConst(env.model, env.data)
    obs, _ = env.reset(seed=seed)
    start = env.data.qpos[:2].copy()
    path, tilt, few_feet, torque_sq, ticks, fell = [], 0.0, 0, np.zeros(robot.NU), 0, False
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        m = info["metrics"]
        path.append(m.path_error_m)
        tilt = max(tilt, info["tilt_deg"])
        few_feet += info["feet_down"] < 3
        torque_sq += info["mean_squared_torque_nm2"]
        ticks += 1
        if terminated or truncated:
            fell = terminated
            break
    elapsed = ticks * walk.CONTROL_DT
    distance = float(np.linalg.norm(env.data.qpos[:2] - start))
    rms_share = np.sqrt(torque_sq / ticks) / robot.rated_torques()
    return {"speed": speed, "measured": distance / elapsed, "seconds": elapsed,
            "path_error": float(np.mean(path)), "tilt": tilt,
            "few_feet": few_feet / ticks, "paw_rms": float(rms_share[PAW_MOTORS].max()),
            "all_rms": float(rms_share.max()), "fell": fell}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.22])
    parser.add_argument("--seconds", type=float, default=29.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cover-kg", type=float, default=0.0)
    args = parser.parse_args()

    from train import CriticRatePPO
    model = CriticRatePPO.load(args.policy, device="cpu")
    print("| Speed | Measured | Time up | Mean path error | Largest tilt | <3 feet down "
          "| Wrist/hock RMS of rated | Any motor RMS of rated |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for speed in args.speeds:
        r = run(model, speed, args.seconds, args.seed, args.cover_kg)
        print(f"| {r['speed']:.2f} m/s | {r['measured']:.3f} m/s | {r['seconds']:.1f} s"
              f"{' (fell)' if r['fell'] else ''} | {r['path_error']:.3f} m | {r['tilt']:.1f}° "
              f"| {100 * r['few_feet']:.0f}% | {100 * r['paw_rms']:.0f}% | {100 * r['all_rms']:.0f}% |")


if __name__ == "__main__":
    main()
