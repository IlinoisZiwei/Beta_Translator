"""Compare timing on exactly the same reference transfers in both decoder arms."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = pd.read_csv(args.output / "heldout_transfers.csv")
    keys = ["clip", "limb", "old", "new", "ref_release", "ref_arrival"]
    known = rows[rows.status != "extra"]
    arms = [known[known.arm == arm].set_index(keys).sort_index() for arm in ("baseline", "variant")]
    a, b = arms
    assert a.index.is_unique and a.index.equals(b.index)
    common = (a.status == "matched") & (b.status == "matched")
    paired = pd.DataFrame(index=a.index[common]).reset_index()
    for arm, table in zip(("baseline", "variant"), arms):
        for phase in ("release", "arrival"):
            paired[arm + "_" + phase + "_abs_error_frames"] = (
                table.loc[common,"pred_" + phase].to_numpy() - paired["ref_" + phase]).abs().astype(int)
    paired.to_csv(args.output / "common_matched_transfers.csv", index=False)
    metrics = [c for c in paired if c.endswith("_abs_error_frames")]
    by_clip = paired.groupby("clip")[metrics].mean()
    by_clip["common_transfers"] = paired.groupby("clip").size()
    by_clip.loc["all",metrics] = paired[metrics].mean().to_numpy()
    by_clip.loc["all","common_transfers"] = len(paired)
    by_clip.to_csv(args.output / "common_timing_by_clip.csv")
    print(by_clip.to_string())


if __name__ == "__main__":
    main()
