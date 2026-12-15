"""Export a trained policy as plain files the controller can run.

    python scripts/export_policy.py runs/stage3_speed/policy.zip

Writes export/ next to the policy: bundle.json, policy.npz and reference.npz
(see panda_rl/controller.py). Then run scripts/check_export.py on it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from panda_rl import robot  # noqa: E402
from panda_rl.controller import BUNDLE_FORMAT, sha256  # noqa: E402
from panda_rl.env import DEFAULT_REFERENCE  # noqa: E402
from panda_rl.walk import observation_size  # noqa: E402


def actor_layers(model) -> list[tuple[np.ndarray, np.ndarray]]:
    """The actor's weights, input layer first, from a Stable-Baselines3 PPO."""
    state = {k: v.detach().cpu().numpy().astype(np.float64)
             for k, v in model.policy.state_dict().items()}
    linear = sorted({int(k.split(".")[2]) for k in state if k.startswith("mlp_extractor.policy_net.")})
    layers = [(state[f"mlp_extractor.policy_net.{i}.weight"], state[f"mlp_extractor.policy_net.{i}.bias"])
              for i in linear]
    layers.append((state["action_net.weight"], state["action_net.bias"]))
    activation = type(model.policy.activation_fn()).__name__
    if activation != "Tanh":
        raise ValueError(f"the controller implements tanh layers, not {activation}")
    return layers


def env_defaults() -> dict:
    """The loop settings training used: the environment's defaults."""
    import inspect
    from panda_rl.env import PandaWalkEnv
    parameters = inspect.signature(PandaWalkEnv.__init__).parameters
    return {name: parameters[name].default
            for name in ("action_scale", "kp", "kd", "rate_slew_per_s")}


def export(policy_zip: Path, out: Path, env_settings: dict, reference: Path = DEFAULT_REFERENCE,
           model=None) -> Path:
    if model is None:
        from train import CriticRatePPO
        model = CriticRatePPO.load(policy_zip, device="cpu")
    out.mkdir(parents=True, exist_ok=True)
    layers = actor_layers(model)
    if layers[0][0].shape[1] != observation_size(robot.NU):
        raise ValueError("the policy's input size is not this environment's observation size")
    np.savez(out / "policy.npz", **{f"w{i}": w for i, (w, _) in enumerate(layers)},
             **{f"b{i}": b for i, (_, b) in enumerate(layers)})
    shutil.copyfile(reference, out / "reference.npz")
    low, high = robot.joint_limits()
    bundle = {
        "format": BUNDLE_FORMAT,
        "joint_names": list(robot.JOINT_NAMES),
        "joint_low": low.tolist(), "joint_high": high.tolist(),
        "peak_torque": robot.peak_torques().tolist(),
        "action_scale": env_settings["action_scale"],
        "kp": env_settings["kp"], "kd": env_settings["kd"],
        "rate_range": list(env_settings["rate_range"]),
        "rate_slew_per_s": env_settings["rate_slew_per_s"],
        "source_policy": str(policy_zip),
        "sha256": {"policy.npz": sha256(out / "policy.npz"),
                   "reference.npz": sha256(out / "reference.npz")},
    }
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    config_path = args.policy.parent / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    rate_range = config.get("rate_range", (1.0, 1.0))
    # The controller limits speed commands to the range seen in training.
    settings = {**env_defaults(), "rate_range": list(rate_range)}
    out = export(args.policy, args.policy.parent / "export", settings)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
