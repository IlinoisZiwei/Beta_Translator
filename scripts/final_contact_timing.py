"""Evaluate an offline contact-boundary refinement with frozen TCN weights."""
import argparse
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beta_translator.contact_decoding import decode_probabilities, ensemble_probabilities
from beta_translator.contact_evaluation import event_metrics, segments
from beta_translator.contact_features import LIMBS
from beta_translator.project_io import file_sha256
from evaluate_contact_model import clips_for, model_logits

# Fixed before evaluating the four test clips. The old decoder often marks the
# start and end of a transfer as free while the neighboring hold is still plausible.
MAX_EXTENSION_SECONDS = 0.12
MIN_HOLD_TO_FREE_ODDS = 1 / 3


def refine_free_intervals(probabilities, decoded, fps):
    """Extend adjacent holds into ambiguous free frames using three-frame evidence."""
    free = probabilities.shape[-1] - 2
    radius = round(MAX_EXTENSION_SECONDS * fps)
    refined = decoded.copy()
    for limb in range(decoded.shape[1]):
        original = decoded[:, limb]
        p = probabilities[:, limb]
        padded = np.pad(p, ((1, 1), (0, 0)), mode="edge")
        smooth = (padded[:-2] + padded[1:-1] + padded[2:]) / 3
        for state, start, end in segments(original):
            if state != free:
                continue
            # Reserve the middle free frame even when both contacts extend.
            extent = min(radius, (end - start) // 2)
            for boundary, step in ((start, 1), (end, -1)):
                neighbor = boundary - step
                if not 0 <= neighbor < len(original) or original[neighbor] >= free:
                    continue
                hold = original[neighbor]
                for offset in range(extent):
                    t = boundary + step * offset
                    if smooth[t, hold] < MIN_HOLD_TO_FREE_ODDS * smooth[t, free]:
                        break
                    refined[t, limb] = hold
    return refined


def transfers(sequence, holds):
    """Require old hold -> at least one free frame -> a different hold."""
    spans = segments(sequence)
    moves = []
    for old, gap, new in zip(spans, spans[1:], spans[2:]):
        if 0 <= old[0] < holds and gap[0] == holds and 0 <= new[0] < holds and old[0] != new[0]:
            moves.append((old, new))
    return moves


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[1], b[1]) + 1)
    return overlap / ((a[2] - a[1] + 1) + (b[2] - b[1] + 1) - overlap)


def match_transfers(truth, guess):
    # Both bracketing contacts must match in identity and overlap. There is
    # no tolerance on the timing errors we then measure.
    score = np.zeros((len(truth), len(guess)))
    for i, (a, b) in enumerate(truth):
        for j, (c, d) in enumerate(guess):
            if (a[0], b[0]) == (c[0], d[0]):
                overlap = min(iou(a, c), iou(b, d))
                if overlap >= 0.5:
                    score[i, j] = 1 + min(len(truth), len(guess)) + overlap
    rows, cols = linear_sum_assignment(-score)
    return {i: j for i, j in zip(rows, cols) if score[i, j] > 0}


def move_rows(clip, decoded, arm):
    meta, labels = clip["meta"], clip["labels"]
    rows = []
    for index, limb in enumerate(LIMBS):
        observed = labels[:, index] >= 0
        actual = transfers(labels[:, index], meta["holds"])
        proposed = transfers(np.where(observed, decoded[:, index], -1), meta["holds"])
        matches = match_transfers(actual, proposed)
        pairs = [(move, proposed[matches[i]] if i in matches else None) for i, move in enumerate(actual)]
        used = set(matches.values())
        pairs.extend((None, move) for j, move in enumerate(proposed) if j not in used)
        for target, prediction in pairs:
            old, new = target or prediction
            row = dict(clip=meta["id"], arm=arm, limb=limb, old=old[0], new=new[0],
                       status="matched" if target and prediction else "missed" if target else "extra")
            for name, value in (("ref", target), ("pred", prediction)):
                row[name + "_release"] = value[0][2] + 1 if value else None
                row[name + "_arrival"] = value[1][1] if value else None
            rows.append(row)
    return rows


def evaluate_project(output, config):
    folder = ROOT / "outputs/automatic/predictions"
    annotation = json.loads((ROOT / "outputs/state/endpoint_annotations.json").read_text())
    with np.load(folder / "contact_probabilities.npz") as cache:
        p, ids, fps = cache["probabilities"], cache["hold_ids"].tolist(), float(cache["fps"])
    limb = annotation["moving_limb"]
    old = ids.index(annotation["contacts"]["before"][limb])
    new = ids.index(annotation["contacts"]["after"][limb])
    baseline = decode_probabilities(p, config["switch_penalty"] * fps / config["training_fps"])
    result = []
    for name, decoded in [("baseline", baseline), ("variant", refine_free_intervals(p, baseline, fps))]:
        candidates = [(a, b) for a, b in transfers(decoded[:, LIMBS.index(limb)], len(ids))
                      if (a[0], b[0]) == (old, new)]
        if len(candidates) != 1:
            raise ValueError("Expected a unique Trial 1 H44-to-H28 transfer")
        a, b = candidates[0]
        result.append(dict(arm=name, limb=limb, from_hold=ids[old], to_hold=ids[new],
                           ref_release=annotation["motion"]["release_frame"], pred_release=a[2]+1,
                           ref_arrival=annotation["motion"]["arrival_frame"], pred_arrival=b[1], fps=fps))
    archived = json.loads((ROOT / "outputs/automatic/project_integration_check.json").read_text())
    assert (result[0]["pred_release"], result[0]["pred_arrival"]) == (archived["predicted_release"], archived["predicted_arrival"])
    pd.DataFrame(result).to_csv(output / "project_trial1.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    package = ROOT / "models/contact_v1"
    config = json.loads((package / "deployment.json").read_text())
    assert file_sha256(args.features / "manifest.json") == file_sha256(package / "dataset_manifest.json")
    evaluate_project(args.output, config)
    clips = clips_for(args.features, "test")
    assert {c["meta"]["id"] for c in clips} == {"p9_green", "p9_orange", "p10_green", "p10_orange"}
    weights = [package / ckpt["file"] for ckpt in config["checkpoints"]]
    for path, ckpt in zip(weights, config["checkpoints"]):
        assert file_sha256(path) == ckpt["sha256"]
    torch.set_num_threads(1)
    model_logits(weights, clips, "cpu")
    events, moves, evidence = [], [], {}
    for clip in clips:
        meta = clip["meta"]
        p = ensemble_probabilities(clip["logits"], config["temperature"])
        base = decode_probabilities(p, config["switch_penalty"])
        for arm, pred in [("baseline", base), ("variant", refine_free_intervals(p, base, meta["fps"]))]:
            e = event_metrics(pred, clip["labels"], meta["holds"], meta["fps"])
            events.append(dict(clip=meta["id"], arm=arm, matched=e["matched_events"], truth=e["true_events"],
                               predicted=e["predicted_events"], changed_limb_frames=int((base != pred).sum())))
            moves.extend(move_rows(clip, pred, arm))
        evidence[meta["id"]] = {"feature_file_sha256": file_sha256(args.features/(meta["id"]+".npz")),
                                "source_label_sha256": meta["label_sha256"], "fps": meta["fps"]}
    event_table = pd.DataFrame(events)
    base_events = event_table.query("arm == 'baseline'")[["matched","truth","predicted"]].sum()
    saved = json.loads((package / "test_report.json").read_text())["model"]["aggregate"]
    assert list(base_events) == [saved["matched_events"], saved["true_events"], saved["predicted_events"]]
    event_table.to_csv(args.output / "contact_events.csv", index=False)
    move_table = pd.DataFrame(moves)
    move_table.to_csv(args.output / "heldout_transfers.csv", index=False)
    summaries = []
    for arm, table in move_table.groupby("arm", sort=False):
        matched = table[table.status == "matched"]
        summaries.append(dict(arm=arm, matched=len(matched), missed=int((table.status == "missed").sum()),
                              extra=int((table.status == "extra").sum()),
                              release_mae_frames=(matched.ref_release-matched.pred_release).abs().mean(),
                              arrival_mae_frames=(matched.ref_arrival-matched.pred_arrival).abs().mean()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.output / "heldout_summary.csv", index=False)
    inputs = ["models/contact_v1/deployment.json","models/contact_v1/dataset_manifest.json",
              "outputs/automatic/predictions/contact_probabilities.npz","outputs/state/endpoint_annotations.json"]
    provenance = dict(max_extension_sec=MAX_EXTENSION_SECONDS, min_hold_to_free_odds=MIN_HOLD_TO_FREE_ODDS,
                      temporal_window=3, device="cpu", numpy=np.__version__, torch=torch.__version__,
                      clips=evidence, inputs={name: file_sha256(ROOT/name) for name in inputs},
                      checkpoints=config["checkpoints"], script_sha256=file_sha256(Path(__file__)))
    (args.output/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
