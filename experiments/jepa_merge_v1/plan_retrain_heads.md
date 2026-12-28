# PLAN, NOT APPROVED, NOTHING STARTED: retrain the small output parts of merged model A on the new masks (2026-12-28 17:31 ET)
Asked by Robert, 2026-12-28 ("maybe we need ro retrain it", then "Yes please" to writing the plan). Needs Robert's "go" before step 1.

## Why
The new masks are better masks, but they move the crops and change the mask sizes that the output parts learned from. At 3,100 of 4,647 validation studies, new minus old masks: CTO AUPRC -.024 [-.047, -.005], iFR value r -.062 [-.123, .026], blocked artery AUPRC -.059 [-.092, -.025]. The blocked artery part takes the mask size as a direct input.

## What is retrained
- Retrained, starting from merged model A's weights: the CTO part, the FFR/iFR part, the blocked artery part.
- Frozen and identical: image encoder, new mask part, crop pooling, % stenosis and stenosis yes/no, calcification, thrombus, dominance, procedure. So stenosis r and AUROC cannot change, up or down.

## Data
- Training patients of curated_v17 only (34,483 studies, v19.2's own set). 8,000 studies: all 4,536 with a CTO, every eligible training study with a measured LAD FFR or iFR (1,374 labelled at most), the rest drawn at random with a fixed seed.
- Left out: validation, test, reader-study, the 2026-12-25 test sample and the 71 reserved 2026 core-lab patients. Checked by patient before anything runs.
- 10% of the training patients are set aside to choose the stopping point. The validation set is used once, at the end.

## Steps
1. Run the frozen model with new masks once on the 8,000 training studies and the 4,647 validation studies, and save what the output parts receive. Check: the saved inputs must give back the model's own outputs (mean difference below .001).
2. Fit the three parts, one recipe, three seeds, same losses as v19.2. The middle seed on the 10% set-aside patients is kept.
3. Score once on validation, against new masks without retraining, old masks, and v19.2 (paired patient bootstrap, 2,000 draws).
4. Only if step 3 passes: the same refit on the old masks, to show whether the gain comes from the masks or from retraining alone.

## Rule
Adopted if all are met:
- CTO AUPRC (micro) higher than new masks without retraining, 95% interval above 0, and not below the old masks on the point estimate.
- Pooled FFR/iFR AUROC and iFR value r not more than .03 below the old masks on the point estimate.
- Common-scale combined score at or above the old masks, and above v19.2 with its 95% interval above 0.
Blocked arteries: reported, not in the rule (Robert). The three retrained parts are adopted or rejected together; no part is swapped back after seeing the result.
If not adopted: old masks for the readings, new masks as the shown output, unless Robert decides otherwise.

## Known limits
- Two earlier refits of output parts on frozen features did not beat their controls (Nov 2026, v13: CTO/calcification/thrombus and FFR/iFR). The aim here is narrower, to recover what the mask change cost, but success is uncertain.
- The stenosis r condition of the mask rule is not helped by this.
- FFR/iFR has few measured studies, so its result will have wide intervals.

## Time and GPUs
- Step 1: 12,647 studies at the 16 studies per minute measured today = about 13 GPU-hours; about 7 hours on GPUs 1 and 3 together, beside the other jobs there. Never GPU 0. 18 GB cap per process.
- Steps 2 and 3: under 1 hour. Step 4: another 13 GPU-hours, only after a pass.
- The test read waits for the end of this plan if Robert approves it.
