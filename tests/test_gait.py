"""The procedural reference walk and the leg inverse kinematics."""

import mujoco
import numpy as np
import pytest

from panda_rl import gait, robot
from panda_rl.env import DEFAULT_REFERENCE
from panda_rl.reference import Reference


@pytest.fixture(scope="module")
def walk():
    return Reference.from_arrays(gait.make_walk())


def foot_positions(model, data, qpos):
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    r = data.xmat[1].reshape(3, 3)
    sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, l.foot_site) for l in robot.LIMBS]
    return (data.site_xpos[sites] - data.qpos[:3]) @ r


def test_ik_puts_every_foot_where_asked(walk):
    """MuJoCo's forward kinematics of the IK angles land on the targets."""
    model = robot.load_model()
    data = mujoco.MjData(model)
    for frame in range(0, len(walk.t), 7):
        np.testing.assert_allclose(foot_positions(model, data, walk.q[frame]),
                                   walk.paws[frame], atol=1e-9)


def test_stand_feet_touch_the_floor():
    model = robot.load_model()
    data = mujoco.MjData(model)
    feet = foot_positions(model, data, gait.stand_pose())
    np.testing.assert_allclose(feet[:, 2] + robot.STAND_HEIGHT_M, robot.FOOT_RADIUS_M, atol=1e-9)


def test_paw_link_stays_upright(walk):
    """Hip pitch, knee and paw joint add up to zero in every leg."""
    index = {n: i for i, n in enumerate(robot.JOINT_NAMES)}
    for limb in robot.LIMBS:
        pitch = [index[n] for n in limb.joints[1:4]]
        np.testing.assert_allclose(walk.q[:, 7:][:, pitch].sum(axis=1), 0.0, atol=1e-12)


def test_three_feet_down_at_all_times(walk):
    assert walk.contacts.sum(axis=1).min() == 3
    # Each foot swings exactly a quarter of the cycle.
    np.testing.assert_allclose((1 - walk.contacts).mean(axis=0), 0.25)


def test_planted_feet_do_not_slide(walk):
    """A planted foot stays at one place on the floor while the body moves."""
    for k in range(4):
        world_x = walk.paws[:, k, 0] + walk.q[:, 0]
        world_y = walk.paws[:, k, 1] + walk.q[:, 1]
        planted = walk.contacts[:, k].astype(bool)
        steps = np.flatnonzero(planted[1:] & planted[:-1])
        assert np.max(np.abs(np.diff(world_x)[steps])) < 1e-12
        assert np.max(np.abs(np.diff(world_y)[steps])) < 1e-12


def test_joints_inside_their_limits(walk):
    low, high = robot.joint_limits()
    assert np.all(walk.q[:, 7:] >= low) and np.all(walk.q[:, 7:] <= high)


def test_walk_loops_without_a_jump(walk):
    """The last frame flows into the first frame of the next cycle."""
    end = walk.sample(walk.cycle_s - walk.dt)
    next_cycle = walk.sample(walk.cycle_s)
    largest_step_inside = np.max(np.abs(np.diff(walk.q[:, 7:], axis=0)))
    assert np.max(np.abs(next_cycle.q[7:] - end.q[7:])) <= largest_step_inside + 1e-12
    np.testing.assert_allclose(next_cycle.q[0] - walk.q[0, 0], walk.speed_m_s * walk.cycle_s)


def test_speed_follows_the_playback_rate(walk):
    for rate in (0.25, 1.0, 1.1):
        mean = np.mean([walk.world_velocity(t, rate)[0] for t in walk.t])
        assert mean == pytest.approx(rate * 0.20, rel=1e-9)


def test_unreachable_foot_is_refused():
    limb = robot.LIMBS[0]
    with pytest.raises(ValueError, match="out of reach"):
        gait.leg_ik(limb, limb.hip + np.array([0.0, 0.0, -0.5]))


def test_saved_reference_matches_the_generator(walk):
    saved = Reference.load(DEFAULT_REFERENCE)
    np.testing.assert_allclose(saved.q, walk.q)
    np.testing.assert_array_equal(saved.contacts, walk.contacts)
