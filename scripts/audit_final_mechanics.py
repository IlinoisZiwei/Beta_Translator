"""Validate the two paired experiments from saved trajectories and write comparison.csv."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beta_translator.body_pipeline import verified_run
from beta_translator.body_constraints import DEFAULT_LIMITS
from compare_trial3_friction import independent_friction_audit


def run_path(folder):
    paths = list(folder.glob("target_*/summary.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one finished run under {folder}")
    return paths[0].parent


def compare_inputs(a, b, experiment):
    pa, pb = (verified_run(path)["provenance"] for path in (a, b))
    assert pa["input_sha256"] == pb["input_sha256"]
    expected = deepcopy(pa["config"])
    assert expected["hard_foot_friction"] and expected["iterations"] == 35
    assert expected["contact_residual_scale"] == 45 and expected["candidates"] == {"steady": 2.5}
    if experiment == "B":
        expected["contact_residual_scale"] = 90
    else:
        for key in ("torque_positive_nm", "torque_negative_nm"):
            x = expected["user_profile"]["biomechanics"][key]
            expected["user_profile"]["biomechanics"][key] = (1.5 * np.asarray(x)).tolist()
    assert pb["config"] == expected
    with np.load(a/"initialization.npz") as x, np.load(b/"initialization.npz") as y:
        assert set(x.files) == set(y.files)
        for name in x.files:
            np.testing.assert_array_equal(x[name], y[name])
    for name in ("scene.json", "steady/contact_episodes.json"):
        assert (a/name).read_bytes() == (b/name).read_bytes()
    with np.load(a/"steady/trajectory.npz") as x, np.load(b/"steady/trajectory.npz") as y:
        for name in ("frames", "known", "ground", "labels", "raw_labels"):
            np.testing.assert_array_equal(x[name], y[name])


def score(path, experiment, arm):
    case = path/"steady"
    m = pd.read_csv(case/"metrics.csv")
    s = json.loads((case/"summary.json").read_text())
    violation, _, frames, *_ = independent_friction_audit(path)
    bounds = (296, 331) if experiment == "B" else (113, 136)
    np.testing.assert_array_equal(frames, np.arange(bounds[0], bounds[1]+1))
    np.testing.assert_array_equal(violation > 1e-7, m.optimized_friction_failed)
    np.testing.assert_allclose(violation, m.max_optimized_friction_violation_bw, atol=1e-12)
    with np.load(case/"trajectory.npz") as z:
        gaps = np.linalg.norm(z["contact_points"] - z["contacts"], axis=-1)
        max_gap = np.where(z["known"], gaps, 0).max(axis=1)
        utilization = np.linalg.norm(z["joint_moments_nm"] / z["joint_capacity_nm"], axis=-1).max(axis=1)
    np.testing.assert_allclose(max_gap, m.max_contact_gap_cm, atol=1e-9)
    np.testing.assert_array_equal(max_gap > DEFAULT_LIMITS.contact_cm, m.contact_failed)
    np.testing.assert_allclose(utilization, m.max_joint_moment_utilization, atol=1e-9)
    np.testing.assert_array_equal(utilization > 1 + 1e-6, m.torque_capacity_failed)
    # Velocity discount and signs are unchanged between C profiles. For the
    # variant's own motion, multiplying by 1.5 restores the original denominator.
    nominal_utilization = utilization * (1.5 if (experiment,arm)==("C","variant") else 1.)
    return dict(experiment=experiment, arm=arm, frames=len(m), iterations=s["solver"]["nit"],
                converged=s["solver"]["success"], stop_reason=s["solver"]["message"],
                friction_failure_frames=int((violation > 1e-7).sum()),
                contact_failure_frames=int(m.contact_failed.sum()), max_contact_gap_cm=max_gap.max(),
                support_failure_frames=int((~m.conditional_balance).sum()),
                torque_capacity_failure_frames=int(m.torque_capacity_failed.sum()),
                original_capacity_failure_frames=int((nominal_utilization > 1+1e-6).sum()),
                peak_joint_moment_utilization=utilization.max(), peak_original_capacity_utilization=nominal_utilization.max(),
                dynamic_balance_failure_frames=int(m.dynamic_balance_failed.sum()),
                frames_failing_any_check=s["metrics"]["total_failed_frames"],
                final_optimality=s["solver"]["optimality"], run=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for experiment in ("B", "C"):
        runs = {arm: run_path(args.output/experiment/arm) for arm in ("baseline", "variant")}
        compare_inputs(runs["baseline"], runs["variant"], experiment)
        for arm, path in runs.items():
            rows.append(score(path, experiment, arm))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output/"mechanics_comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
