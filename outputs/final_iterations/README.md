# Three final development experiments

The three comparisons below were run on December 6, 2026. The experiment implementation is [c2f5f2c](https://github.com/IlinoisZiwei/Beta_Translator/commit/c2f5f2c4318d5cca0ccb9f605ca732cf91585740), based on 699a8c6. All four mechanics arms were fitted from initialization. The saved full-length Anny trajectories are separate results.

| Experiment | Change | Baseline → variant |
| --- | --- | --- |
| A. Contact timing | Extend a decoded contact into adjacent ambiguous free frames when three-frame evidence supports the hold | On the same 126 matched held-out transfers, mean absolute release error 1.55 → 1.67 frames and arrival error 2.63 → 2.60 frames. Both arms missed 18 of 144 reference transfers and produced 17 extra transfers. |
| B. Contact position under hard friction | Double the contact-position residual coefficient from 45 to 90 | Worst gap 0.761 → 0.476 cm. Both arms had 35/36 contact-failure frames and 0/36 friction-failure frames. |
| C. Joint-moment capacity | Multiply all assumed positive and negative joint-moment limits by 1.5 | Worst contact gap 3.221 → 1.827 cm. Against the same original capacity limits, peak demand-to-capacity ratio 3.80 → 2.69. Both arms still failed the capacity and support checks in 24/24 frames. |

## A. Refining contact timing

The original decoder placed the release and arrival of the Trial 1 H44 → H28 transfer at frames 113 and 136. The reviewed reference gives 117 and 128. We tested a local adjustment to the frozen TCN's decoded boundaries. It averages posterior probabilities across three frames and extends an adjacent hold if its probability is at least one third of the free-state probability. The extension is capped at 0.12 seconds and preserves at least one free frame. For this development example the adjusted boundaries were 114 and 133: the absolute errors fell from 4 to 3 frames for release and from 8 to 5 for arrival at 30 FPS.

We then ran the same fixed rule on the four human-annotated *The Way Up* test videos (p9 and p10, 25 FPS), using the original model weights, features, and decoder in both arms. A transfer requires a change between two distinct holds separated by free frames. Matches are one-to-one for the same limb and hold pair, with temporal IoU of at least 0.5 on **each** bracketing contact interval. Unannotated or conflicting states break transfers. Error is averaged over matched transfers; missed and extra transfers are reported separately. Release denotes the first frame after the old contact and arrival the first frame on the new hold. This is a different denominator from the single-contact event metric in the model card. The original event counts were independently reproduced (163 matched of 172 reference contacts, 173 predicted). Across the four videos, release timing worsened slightly and arrival timing changed by less than 0.04 frames on average. We retained the original decoder as the default. The project clip contributes one reviewed example; the four external test videos provide the independently labeled comparison.

[Project example](A/project_trial1.csv) · [Held-out totals](A/heldout_summary.csv) · [Every proposed and reference transfer](A/heldout_transfers.csv) · [Same-transfer errors by clip](A/common_timing_by_clip.csv) · [Feature, label and weight hashes](A/provenance.json) · [Dataset and preparation](../../docs/automatic_contacts.md)

## B. Increasing the contact-position penalty

In Trial 3 frames 296–331, the hard-friction baseline reproduced the earlier result of 35 contact-failure frames and zero friction-failure frames. We kept hard friction enabled and doubled the coefficient on the position residual, increasing that term's contribution to the squared objective fourfold for a given displacement. The same 175 cm body, contact schedule, initial pose, steady candidate, and 35-iteration budget were used for both fits. The maximum gap across known contacts fell by 37.5%, from 0.761 to 0.476 cm. Both conditions still exceeded the 0.1 cm tolerance on 35 of 36 frames, and both satisfied the friction check on every frame. The change reduced the worst error without increasing the number of frames meeting the contact tolerance. Neither fit reached its stopping criterion.

[Fresh baseline](B/baseline) · [Fresh variant](B/variant) · [Earlier hard-friction reference](../trial3/friction_comparison/20261108_priority1/comparison.csv)

## C. Testing sensitivity to assumed joint capacity

We refitted Trial 1 frames 113–136 with the steady candidate and a fixed 35-iteration budget, first with the default joint-moment limits and then with limits increased by 50%. Geometry, contact timing, initialization and all other parameters were held fixed. Peak joint-moment utilization fell from 3.80 to 1.79 times each run's own assumed limit. To account for the changed denominator, we also scored the refitted motion against the original limits: its peak was 2.69 times the original limit. The maximum contact gap fell from 3.221 to 1.827 cm. All 24 frames still failed the capacity, contact and support checks in both arms, and neither fit converged. These results describe sensitivity to a modeling assumption on one clip. The archived 450-iteration experiment is separate.

[Fresh baseline](C/baseline) · [Fresh variant](C/variant) · [Paired mechanics results, including convergence and common-limit scores](mechanics_comparison.csv)

## Reproduce or inspect the evidence

Each B/C run directory includes per-frame metrics, the candidate's trajectory, its solver trace, initial pose, user profile, input hashes, code snapshot, environment, and a hash-verified output manifest. The paired audit verifies identical source inputs, frame numbers, contact labels and episodes, scene, and initialization, with only the intended configuration change. It recomputes friction violations from forces and surface normals, measured contact gaps from patch/target positions, and joint-moment utilization from moments and capacities. Support failure here means the recorded conditional-support check failed. Numerical convergence and physical checks are recorded separately.

From the repository root, use the project Python environment and restore report media with the repository setup instructions. For A, supply the features prepared using [the original dataset workflow](../../docs/automatic_contacts.md). Use a fresh output directory for a new run.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=outputs/final_iterations_reproduction
python scripts/final_contact_timing.py --features training_data/features --output "$out/A"
python scripts/summarize_final_transfers.py "$out/A"
for experiment in B C; do
  for arm in baseline variant; do
    python scripts/run_final_mechanics.py "$experiment" "$arm" --output "$out"
  done
done
python scripts/audit_final_mechanics.py "$out"
```

To audit the committed mechanics results without fitting again, run `python scripts/audit_final_mechanics.py outputs/final_iterations`. The 25 existing friction, personalized-body, and learned-contact tests passed. [Solver and test logs](logs) · [Saved evidence checksums](SHA256SUMS)
