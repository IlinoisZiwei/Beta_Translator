"""Run one pre-specified arm of the final contact or capacity experiment."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beta_translator.body_model import BodyModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["B", "C"])
    parser.add_argument("arm", choices=["baseline", "variant"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    trial, frames = ("trial3", [296, 331]) if args.experiment == "B" else ("trial1", [113, 136])
    profile = json.loads((ROOT / "configs/users/trial_user_175.json").read_text())
    scale = 45.0
    if args.arm == "variant":
        if args.experiment == "B":
            scale = 90.0
        else:
            capacities = profile["biomechanics"]
            for key in ("torque_positive_nm", "torque_negative_nm"):
                capacities[key] = [[1.5 * nm for nm in joint] for joint in capacities[key]]
    model = BodyModel(user_profile=profile, hard_foot_friction=True, contact_residual_scale=scale)
    result = model.fit(trial, project=ROOT, frames=frames, iterations=35, candidates=("steady",),
                       render=False, output_root=args.output / args.experiment / args.arm)
    print("Saved run:", result["output_dir"], flush=True)


if __name__ == "__main__":
    main()
