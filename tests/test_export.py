"""Export a policy and check the controller against the training environment.

Uses an untrained policy: the check is about the loop being the same, not
about walking well.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("stable_baselines3")

from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from check_export import TOLERANCE, check_policy, check_ticks  # noqa: E402
from export_policy import env_defaults, export  # noqa: E402
from panda_rl.controller import WalkController  # noqa: E402
from panda_rl.env import PandaWalkEnv  # noqa: E402
from train import NET_ARCH, CriticRatePPO  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    folder = tmp_path_factory.mktemp("policy")
    env = DummyVecEnv([lambda: PandaWalkEnv(rate_range=(0.25, 1.1))])
    model = CriticRatePPO("MlpPolicy", env, n_steps=64, batch_size=64, seed=3,
                          critic_learning_rate=3e-4, policy_kwargs={"net_arch": NET_ARCH},
                          device="cpu")
    model.learn(128)                # a couple of updates, so weights are not the defaults
    model.save(folder / "policy.zip")
    out = export(folder / "policy.zip", folder / "export",
                 {**env_defaults(), "rate_range": [0.25, 1.1]}, model=model)
    return model, out


def test_bundle_has_what_the_controller_needs(exported):
    _, out = exported
    bundle = json.loads((out / "bundle.json").read_text())
    assert len(bundle["joint_names"]) == 20
    assert bundle["action_scale"] == 0.3 and bundle["kp"] == 120.0
    with np.load(out / "policy.npz") as policy:
        assert policy["w0"].shape == (128, 120) and policy["w2"].shape == (20, 128)


def test_controller_repeats_the_training_loop(exported):
    model, out = exported
    result = check_ticks(out, seconds=6.0, seed=1)
    assert result["observation"] <= TOLERANCE["observation"]
    assert result["targets"] <= TOLERANCE["targets"]
    assert check_policy(model, WalkController(out), result["observations"]) <= TOLERANCE["policy"]


def test_tampered_file_is_refused(exported, tmp_path):
    _, out = exported
    for name in ("bundle.json", "policy.npz", "reference.npz"):
        (tmp_path / name).write_bytes((out / name).read_bytes())
    with np.load(tmp_path / "policy.npz") as saved:
        arrays = {k: saved[k] for k in saved.files}
    arrays["b0"] = arrays["b0"] + 1.0
    np.savez(tmp_path / "policy.npz", **arrays)
    with pytest.raises(ValueError, match="policy.npz"):
        WalkController(tmp_path)


def test_speed_command_is_limited_to_the_trained_range(exported):
    _, out = exported
    controller = WalkController(out)
    assert controller.set_speed(1.0) == pytest.approx(0.22)
    assert controller.set_speed(0.0) == pytest.approx(0.05)
