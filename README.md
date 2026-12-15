# panda-rl-walking

Training a four-legged robot to walk by imitating a reference walk, with
reinforcement learning (PPO) in MuJoCo, and exporting the result so it runs
outside the training code.

This is a trimmed, self-contained version of the walking-policy training I
built for a panda-shaped quadruped robot. The portfolio post describes the
project: [Teaching the Panda Robot to Walk with Reinforcement Learning](https://andresgaona7.github.io/posts/post_15/).

## What the code shows

- **A MuJoCo training environment** ([`panda_rl/env.py`](panda_rl/env.py)).
  Every 20 ms the policy sees the robot's state and the reference walk now
  and 0.2 s ahead, and returns an offset of up to 0.3 rad for each of the 20
  joint targets. A position controller turns the targets into motor torque at
  500 Hz, capped at each motor's peak torque.
- **Imitation and survival rewards** ([`panda_rl/rewards.py`](panda_rl/rewards.py)):
  bell-curve rewards for following the reference, capped path penalties, a
  reward for staying up, and a penalty for torque above each motor's rated
  (continuous) torque. The tests reproduce why the survival reward and the caps
  are needed: without them, an untrained robot scores better by falling at
  once than by walking badly.
- **Domain randomization** ([`panda_rl/randomization.py`](panda_rl/randomization.py)):
  every episode scales link masses and inertias, moves the centre of mass,
  and adds a fabric cover of up to 15% of the robot's mass (about 1.7 kg)
  spread over the links by surface area.
- **A speed command** ([`panda_rl/reference.py`](panda_rl/reference.py)): the
  same steps played faster or slower, from 0.05 to 0.22 m/s. The policy is
  never given the speed as a number; it sees it through the reference.
- **Staged training** ([`panda_rl/stages.py`](panda_rl/stages.py),
  [`scripts/train.py`](scripts/train.py)): stand, then walk, then walk with a
  changing speed, each stage starting from the last. PPO from
  Stable-Baselines3, with a policy and a critic of two 128-unit hidden layers.
- **Export and the export check** ([`panda_rl/controller.py`](panda_rl/controller.py),
  [`scripts/export_policy.py`](scripts/export_policy.py),
  [`scripts/check_export.py`](scripts/check_export.py)): the policy is
  written as plain NumPy files, and a controller that needs only NumPy runs
  it from the robot's state. The check runs the training environment and the
  controller side by side and requires the same observations, actions and
  joint targets every tick. On the robot this controller sits inside the ROS 2
  walking node.
- **A procedural reference walk** ([`panda_rl/gait.py`](panda_rl/gait.py)) so
  training starts without a motion pipeline: three feet on the ground at all
  times, planted feet that never slide, the body swaying away from the
  swinging foot, and the last link of each leg kept upright.

## What is different from the robot's own code

The original project trained on the robot's CAD-based model, imitating dog
motion generated with a pretrained animation model and fitted to the robot.
Neither the model nor that motion is published here. Instead:

| On the robot | In this repository |
| --- | --- |
| MuJoCo model built from the mechanical team's CAD | A simplified model of boxes, capsules and spheres ([`panda_rl/robot.py`](panda_rl/robot.py)) with the same 20 joints, motors of the same classes and a similar mass (11.5 kg). Its link lengths and masses are round numbers, not the robot's |
| Reference walks fitted from generated dog motion | A procedural three-feet-down walk |
| Stages for turning, stopping and starting, and a behavior selector | Not included: they need fitted turning and stopping clips |
| A training environment with many experimental options (assist forces through the feet, contact and support-polygon terms, warm starts, pushes) | The core loop, rewards and randomization only |
| Export to the ROS 2 walking node, then Gazebo and the robot | Export to a standalone NumPy controller, checked against the environment |

Nothing in this repository has run on the robot. On the robot itself, the
walking policy has so far run in simulation (MuJoCo and Gazebo); floor tests
are next.

## Results on the simplified model

Trained with the three stages above (seed 7, 16 simulations, 7.3 million
steps, 32 minutes on a shared 32-core workstation), then played once per
speed for 29 s with `scripts/evaluate.py`: flat floor, no randomization, no
pushes. These numbers are for this sample's simplified robot only. They are
not the real robot's results, which are in the portfolio post.

| Speed | Measured | Time up | Mean path error | Largest tilt | Fewer than 3 feet down | Wrist/hock RMS torque, share of rated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 m/s | 0.052 m/s | 29 s | 0.05 m | 1.5° | 7% | 48% |
| 0.10 m/s | 0.103 m/s | 29 s | 0.10 m | 2.9° | 16% | 64% |
| 0.15 m/s | 0.150 m/s | 29 s | 0.25 m | 3.4° | 20% | 84% |
| 0.20 m/s | 0.195 m/s | 29 s | 0.64 m | 3.8° | 21% | 98% |
| 0.22 m/s | 0.212 m/s | 29 s | 0.84 m | 4.0° | 24% | 105% |

It did not fall in any run, and with a fixed 1.7 kg cover it walked the same
at 0.20 m/s (0.197 m/s, 3.5° tilt). The exported controller, driving the
simulation alone through 0.20, 0.05 and 0.22 m/s, walked without falling,
and the export check matched the training environment exactly (largest
action difference between PyTorch and NumPy: 3e-7).

Weak points, left as they are: the robot drifts sideways from the path at
higher speeds (0.6 to 0.8 m over 29 s), it often has only two feet down,
and at 0.22 m/s the wrist and hock motors run slightly above their rating.
The reward weights and the procedural walk were not tuned for this model.
One run per speed shows the pipeline works; it is not a robustness test.

## Run it

Python 3.10 or newer on Linux or macOS. MuJoCo and PyTorch install from pip;
no GPU is needed.

```sh
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, Linux
pip install -r requirements.txt
python -m pytest -q
```

Train the three stages (16 parallel simulations; about 30 minutes in all on
a 32-core workstation):

```sh
python scripts/train.py 1          # stand
python scripts/train.py 2          # walk at 0.20 m/s
python scripts/train.py 3          # walk with a changing speed command
```

Evaluate, export and check:

```sh
python scripts/evaluate.py runs/stage3_speed/policy.zip
python scripts/export_policy.py runs/stage3_speed/policy.zip
python scripts/check_export.py runs/stage3_speed/export --policy runs/stage3_speed/policy.zip --drive 0.20 0.05 0.22
```

The check prints `"ticks": "ok"` and `"policy": "ok"`; `--drive` also lets
the controller alone walk a simulation through the listed speeds.

To use your own reference walk, save one step cycle in the format described
in [`panda_rl/reference.py`](panda_rl/reference.py) and pass its path to
`PandaWalkEnv(reference_path=...)`. `python scripts/make_reference.py --plot`
rebuilds the default walk and plots its foot paths.

## Observation

120 values, in this order:

| Values | What |
| ---: | --- |
| 20 | Joint angles |
| 20 | Joint velocities |
| 3 | Body angular velocity (gyroscope) |
| 3 | Gravity direction in the body frame (IMU) |
| 20 | The previous action |
| 20 | Reference joint angles now |
| 20 | Reference joint angles 0.2 s ahead |
| 3 | Reference body velocity, body frame |
| 1 | Reference body height |
| 3 | Reference gravity direction (its tilt) |
| 3 | Estimated body velocity, body frame |
| 2 | Distance from the reference path, x and y |
| 2 | Heading error, as sine and cosine |

## Layout

```
panda_rl/
  robot.py          simplified robot model and motor data
  gait.py           procedural reference walk and leg inverse kinematics
  reference.py      reference playback and the speed command
  walk.py           one 20 ms tick: observation, joint targets, joint control
  env.py            Gymnasium environment
  rewards.py        reward terms
  randomization.py  per-episode robot randomization
  stages.py         staged training recipe
  controller.py     exported-policy controller (NumPy only)
  data/             the default reference walk
scripts/            train, evaluate, export, check, make_reference
tests/              pytest
```

## License

MIT. See [LICENSE](LICENSE).
