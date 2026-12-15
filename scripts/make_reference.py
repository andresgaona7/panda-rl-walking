"""Write the procedural reference walk to panda_rl/data/three_paw_walk.npz.

    python scripts/make_reference.py            # write the default walk
    python scripts/make_reference.py --plot     # also save a plot of the feet

To use your own walk instead, save one step cycle in the same format (see
panda_rl/reference.py) and pass its path to PandaWalkEnv(reference_path=...).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from panda_rl import gait, robot  # noqa: E402
from panda_rl.env import DEFAULT_REFERENCE  # noqa: E402
from panda_rl.reference import Reference  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--plot", action="store_true", help="save <out>.png with matplotlib")
    args = parser.parse_args()

    walk = Reference.from_arrays(gait.make_walk())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    walk.save(args.out)
    print(f"wrote {args.out}: {len(walk.t)} frames, {walk.cycle_s:.2f} s cycle, "
          f"{walk.speed_m_s:.2f} m/s at rate 1, "
          f"at least {int(walk.contacts.sum(axis=1).min())} feet down")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, (top, side) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        for k, limb in enumerate(robot.LIMBS):
            top.plot(walk.t, walk.paws[:, k, 0], label=limb.name)
            side.plot(walk.t, walk.paws[:, k, 2] - walk.paws[:, k, 2].min(), label=limb.name)
        top.set_ylabel("foot x, body frame (m)")
        side.set_ylabel("foot lift (m)")
        side.set_xlabel("time in the step cycle (s)")
        top.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out.with_suffix(".png"), dpi=120)
        print(f"wrote {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
