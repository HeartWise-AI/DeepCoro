# PLAN APPROVED by Robert Avram 2026-12-28 17:37 ET ("sounds good lets goo"): retrain the small output parts of merged model A on the new masks
Asked by Robert, 2026-12-28 ("maybe we need ro retrain it", then "Yes please" to writing the plan). Go given before step 1 and before the full validation result of the new masks.

## Why
The new masks are better masks, but they move the crops and change the mask sizes that the output parts learned from. At 3,100 of 4,647 validation studies, new minus old masks: CTO AUPRC -.024 [-.047, -.005], iFR value r -.062 [-.123, .026], blocked artery AUPRC -.059 [-.092, -.025]. The blocked artery part takes the mask size as a direct input.

## What is retrained
- Retrained, starting from merged model A's weights: the CTO part, the FFR/iFR part, the blocked artery part.
- Frozen and identical: image encoder, new mask part, crop pooling, % stenosis and stenosis yes/no, calcification, thrombus, dominance, procedure. So stenosis r and AUROC cannot change, up or down.

## Data
(Corrected 2026-12-28, before any run: v19.2's own training rows are curated_v16, not v17. CTO and FFR/iFR labels are identical in both.)
- v19.2's own frozen training rows: 34,146 rows (22,394 diagnostic, 11,752 after PCI), 19,463 patients, reserved review patients already removed.
- 8,000 rows: all 4,478 with a CTO, all 2,715 with a measured FFR or iFR (312 are both), the other 1,119 at random (seed 19).
- Left out: validation, test, reader-study, the 2026-12-25 test sample and the 71 reserved 2026 core-lab patients. Checked by patient and by study in cache.py; it stops on any overlap.
- 10% of the patients are set aside to choose the stopping point, diagnostic rows only (as in validation). Validation is used once, at the end.

## Steps
1. Run the frozen model with new masks once on the 8,000 training studies and the 4,647 validation studies, and save what the output parts receive. Check: the saved inputs must give back the model's own outputs (mean difference below .001).
2. Fit the three parts, one recipe, three seeds, same losses as v19.2. The middle seed on the 10% set-aside patients is kept.
   Fixed before any fit: CTO part = the CTO rows of the lesion output and of the study-level lesion output (the shared layers stay frozen, so calcification and thrombus do not move); FFR/iFR part and blocked artery part = all their weights. AdamW as v19.2, learning rate 1e-4, 8 rows per step, at most 30 passes. Loss terms and weights copied from v19.2, including its teacher terms. Each part stops at its own lowest set-aside loss; pass 0 (no change) is a candidate. Seeds 19, 20, 21; middle seed = middle total set-aside loss.
3. Score once on validation, against new masks without retraining, old masks, and v19.2 (paired patient bootstrap, 2,000 draws).
4. Only if step 3 passes: the same refit on the old masks, to show whether the gain comes from the masks or from retraining alone.

## Rule
Adopted if all are met:
- CTO AUPRC (micro) higher than new masks without retraining, 95% interval above 0, and not below the old masks on the point estimate.
- Pooled FFR/iFR AUROC and iFR value r not more than .03 below the old masks on the point estimate.
- Common-scale combined score at or above the old masks, and above v19.2 with its 95% interval above 0.
Blocked arteries: reported, not in the rule (Robert). The three retrained parts are adopted or rejected together; no part is swapped back after seeing the result.
If not adopted: old masks for the readings, new masks as the shown output, unless Robert decides otherwise.
(2026-12-28, before any retrained result: Robert decided otherwise. If not adopted: new masks without the retrained parts. The adoption rule itself is unchanged.)

## Known limits
- The image encoder already saw these training rows, so the saved inputs look cleaner than on new patients. This can make the refit overconfident; the set-aside patients have the same problem.
- Two earlier refits of output parts on frozen features did not beat their controls (Nov 2026, v13: CTO/calcification/thrombus and FFR/iFR). The aim here is narrower, to recover what the mask change cost, but success is uncertain.
- The stenosis r condition of the mask rule is not helped by this.
- FFR/iFR has few measured studies, so its result will have wide intervals.

## Time and GPUs
- Step 1: 12,647 studies at the 16 studies per minute measured today = about 13 GPU-hours; about 7 hours on GPUs 1 and 3 together, beside the other jobs there. Never GPU 0. 18 GB cap per process.
- Steps 2 and 3: under 1 hour. Step 4: another 13 GPU-hours, only after a pass.
- The test read waits for the end of this plan if Robert approves it.

## Log
- 2026-12-28 5:53 PM ET: rows fixed (12,647: 7,195 to fit, 805 set aside of which 415 diagnostic, 4,647 validation); no overlap by patient or study with any excluded set. Reproduction check on 6 rows: cached run equals the saved validation predictions; outputs rebuilt from the saved inputs within .001 on average (CTO 3e-5 in full precision, blocked artery 0 and FFR/iFR 4e-4 in bfloat16, as the model runs them). Side of each video from curated_v21/side_lookup_v21.parquet (100% found) because the older table was deleted on 2026-12-21.
- Known launch fault: the model load sometimes crashes in the random weight initialization (rare, cause not found, before any computation). The worker retries and resumes.
- 2026-12-29 12:07 AM ET **RESULT: NOT ADOPTED** (4,647 validation studies, 2,000 draws; retrain_heads/result_fit.json; seed 21 kept). Four of six checks missed:
  - CTO AUPRC, retrained minus new masks: +.005 [-.009, .019] (needs an interval above 0): missed. Retrained .151, old masks .172 (needs at least the old value): missed (-.022 [-.041, -.004]).
  - Common-scale score, retrained minus old masks: -.33 [-.85, .21] (needs 0 or more): missed. Against v19.2: +.36 [-.15, .93] (needs an interval above 0): missed.
  - Pooled FFR/iFR AUROC .776 (old .767): met. iFR r .505 (old .499): met.
  - Reported only: blocked artery AUPRC .483 (old .459, new .404), retrained minus new +.080 [.056, .102].
  - Stenosis outputs were frozen, so every stenosis number equals the new masks version.
  - The three parts are adopted or rejected together, so the FFR/iFR and blocked artery gains are not taken alone. Step 4 (same refit on the old masks) is not run: it was conditional on a pass.
