"""Train one stage with PPO from Stable-Baselines3.

    python scripts/train.py 1                 # stand, from scratch
    python scripts/train.py 2                 # walk, from stage 1's policy
    python scripts/train.py 3 --steps 500000  # speed command, shorter run

Outputs go to runs/stage<N>_<name>/: policy.zip, config.json, checkpoints
and one Monitor log per environment. Each stage after the first starts from
runs/stage<N-1>_<name>/policy.zip.

The policy and the critic are each a network with two hidden layers of 128
units. The critic learns with its own, larger learning rate, so it keeps up
when a new stage changes what the episodes are worth.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from panda_rl.env import PandaWalkEnv  # noqa: E402
from panda_rl.stages import STAGES, Stage  # noqa: E402

RUNS = ROOT / "runs"
NET_ARCH = {"pi": [128, 128], "vf": [128, 128]}


class CriticRatePPO(PPO):
    """PPO with a separate learning rate for the value network."""

    def __init__(self, *args, critic_learning_rate: float | None = None, **kwargs):
        self.critic_learning_rate = critic_learning_rate
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        if self.critic_learning_rate is None:
            return
        critic = (list(self.policy.mlp_extractor.value_net.parameters())
                  + list(self.policy.value_net.parameters()))
        critic_ids = {id(p) for p in critic}
        actor = [p for p in self.policy.parameters() if id(p) not in critic_ids]
        original = self.policy.optimizer
        self.policy.optimizer = type(original)(
            [{"params": actor}, {"params": critic}], **original.defaults)

    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        if self.critic_learning_rate is not None:
            self.policy.optimizer.param_groups[1]["lr"] = self.critic_learning_rate


def stage_dir(number: int) -> Path:
    return RUNS / f"stage{number}_{STAGES[number].name}"


def make_env(stage: Stage, **overrides) -> PandaWalkEnv:
    settings = dict(mode=stage.mode, episode_seconds=stage.episode_seconds,
                    rate_range=stage.rate_range, rate_change_seconds=stage.rate_change_seconds,
                    rated_torque_squared=stage.rated_torque_squared,
                    randomization=stage.randomization)
    settings.update(overrides)
    return PandaWalkEnv(**settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", type=int, choices=sorted(STAGES))
    parser.add_argument("--steps", type=int, help="override the stage's step count")
    parser.add_argument("--envs", type=int, default=16, help="simulations run in parallel")
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, help="output folder (default runs/stageN_name)")
    parser.add_argument("--resume", type=Path, help="policy to start from (default: previous stage)")
    args = parser.parse_args()

    stage = STAGES[args.stage]
    out = args.out or stage_dir(args.stage)
    out.mkdir(parents=True, exist_ok=True)
    steps = args.steps or stage.steps

    def constructor(rank: int):
        def build():
            return Monitor(make_env(stage), str(out / f"monitor_{rank}.csv"))
        return build

    builders = [constructor(rank) for rank in range(args.envs)]
    env = SubprocVecEnv(builders) if args.envs > 1 else DummyVecEnv(builders)
    env.seed(args.seed)

    resume = args.resume or (stage_dir(args.stage - 1) / "policy.zip" if args.stage > 1 else None)
    if resume is not None:
        if not resume.exists():
            raise SystemExit(f"no policy to start from: {resume} (train the previous stage first)")
        model = CriticRatePPO.load(resume, env=env, custom_objects={
            "learning_rate": stage.learning_rate, "n_steps": args.rollout_steps})
        for group in model.policy.optimizer.param_groups[:1]:
            group["lr"] = stage.learning_rate
    else:
        model = CriticRatePPO(
            "MlpPolicy", env, learning_rate=stage.learning_rate, n_steps=args.rollout_steps,
            batch_size=512, n_epochs=5, gamma=0.995, gae_lambda=0.98, target_kl=0.02,
            critic_learning_rate=3e-4, policy_kwargs={"net_arch": NET_ARCH},
            seed=args.seed, verbose=1, device="cpu")
    model.policy.log_std.data.fill_(math.log(stage.exploration_std))

    config = {"stage": args.stage, **asdict(stage), "steps": steps, "envs": args.envs,
              "rollout_steps": args.rollout_steps, "seed": args.seed,
              "resumed_from": str(resume) if resume else None}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    started = time.time()
    model.learn(steps, callback=CheckpointCallback(max(steps // 10 // args.envs, 1),
                                                   str(out / "checkpoints")),
                reset_num_timesteps=resume is None)
    model.save(out / "policy.zip")
    env.close()
    print(f"saved {out / 'policy.zip'} after {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
