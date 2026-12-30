# v25 pre-registration (plan approved 2026-12-22 ET; not launched): train on the diagnostic runs chosen by the v2 phase model

Status: plan approved by Robert 2026-12-22 (section 9). Nothing launched. Launch still needs Robert's OK on this file (written verbatim to `step3/v25_prep/GO`). Only Robert amends it.

## 1. Hypothesis
v3-v23 chose videos with the production classifier (stent / contrast / side flags plus a "nothing after a stent" cascade). Against the cath reports that
classifier calls PCI in 54% of studies with no reported PCI, so it throws away diagnostic runs. The v2 phase model finds a device run in 97.6% of studies
with a reported PCI and 11.4% of studies without. Hypothesis: bags of v2-diagnostic runs give the model more of the right images, and improve
stenosis %, distal and branch segments and LAD physiology without losing any gated target.

## 2. One change: the video selection
| | DIAG | CTL |
|---|---|---|
| Cohort | `cohorts/curated_v25_split21` | `cohorts/curated_v21` |
| Init | v23 checkpoint selected by prereg_v23 section 5 | same file, same sha256 |
| Recipe | v23 overrides (cosine to 10%, warm-up 200, study batch 2, mask cache, losses) | same |
| Budget, seed | 4 epochs x 13,000 visits, seed 25 | same |
Post-PCI rows (7,467) are identical in both arms and stay a separate 20% stream.
2025 split (DECIDED: option B, Robert, 2026-12-22 ET, "Yes please" to keeping v23's training / validation split): the V2 file gives new 2025 patients a random 70/15/15 split; v21-v23 used Robert's 2026-12-15 rule (all 2025 in train / val).
559 of v23's 2025 training studies are "test" in the file and 551 are "val", so they can never serve as a test set for v23 or its descendants.
Option A `curated_v25`: file Split as is. Option B `curated_v25_split21` (recommended): 2025 studies keep the curated_v21 assignment, so only the videos change.
Both keep v23's validation and 2017-2024 test studies.

**Split, settled (2026-12-22 18:21 ET; Robert's decision, relayed by session 229_DEEPCORO_VIEWCLASSIFIER, and consistent with the 2026-12-22 decision above):**
- 2025 studies keep the train / val assignment v23 used (`curated_v21`). The V2 archive file's `Split` column is not used for 2025.
- Test: only the original 2017-2024 test set. No 2025 study is used for testing.
- Checked on `curated_v25_split21` (study lists only, no test result read): 27,832 train and 4,526 val studies, no overlap; 0 v25 train studies in v23's val and 0 v25 val studies in v23's train; the 3,321 test studies are all from 2017-2024 and none is in v25 train or val.
- This settles the split only. Launching v25, reading the test set and changing the v23 plan each still need Robert's own OK.
Known deviations from "one change", reported with every result: DIAG also has studies that had no usable run before, and lacks studies with no run left under the new rule
or whose patient is reserved (numbers in curated_v25_split21/README.md). The init has already trained on most of the latter.

## 3. Step 0, no training (runs first, about 6 GPU-hours)
The selected v23 checkpoint is run on two kinds of validation bags: v23's original bags and the v2-selected bags. Same studies, labels and scoring
(`score_v21.py --common-bags`), paired patient bootstrap (2,000).
Rule: if the new bags alone improve the score of section 5 by >= .5 z with no gate failure, that is reported first, and Robert decides whether retraining is still wanted.

## 4. Evaluation
Every epoch of both arms is scored on both kinds of validation bags (4 tables). Study set = the validation studies present in both bag files.
Imaged-segment and CABG accounting always come from the original bags, so the accounting cannot favour an arm.
Reported each epoch: stenosis AUROC and r, distal LAD / LCx / RCA, D1, D2, OM1, OM2, PDA, PL, LVP, CTO, occlusion, thrombus, calcification, FFR and iFR (AUROC, r, MAE),
and the separate Stanford FAME 3 row (descriptive).

## 5. Selection, futility, claim
- Gate and score: prereg_v23 section 5 (= prereg_v21 section 3: 5 gate items vs v19.2, mean z over 7 items). Each arm picks its own epoch on the v2-selected bags.
  Tie within .05 z: earlier epoch.
- Futility: after epoch 2 of DIAG, stop if its best score is below the step-0 score of the init on the same bags AND stenosis AUROC is more than .01 below it.
- Claim "video selection helps": DIAG minus CTL at their selected epochs, same bags, paired patient bootstrap (2,000): score > 0 with 95% CI > 0 on the v2 bags, and
  point estimate >= 0 on the original bags. If only the v2-bag comparison is positive, the claim is limited to "helps when deployed with v2 selection".
- If no epoch passes the gate: not releasable, v19.2 stays.
- Release: prereg_v21 section 4 rule vs v19.2, unchanged. Test set: read once, for one locked checkpoint, only with Robert's OK.

## 6. Compute (one GPU, arms one after the other; from v23's measured 15 h training + 2.7 h validation per 13,000-visit epoch)
Per arm: 4 x 17.7 h = 71 GPU-hours. Both arms: 142 GPU-hours, about 6 days on one GPU, plus step 0 (6 h). End date: set at launch (launch + 6.2 days).

## 7. Data and deployment
- Label check before launch: 50 runs that production calls stented and v2 calls diagnostic (25,679 such runs in 2017-2024; stratified by year and position in the study), reviewed by a reader. Robert decides on the upload.
- v25 may go live only with classifier 2.0.0, so production selects videos the way training did.
- No PHI, study identifiers, file names or frames in git, W&B, Slack or Notion.

## 8. Relation to v24
v24 (better branch masks: segmentation teacher v5, decoder) is a different change and is not mixed into v25. If both help, combining them is a later version.

## 9. Amendment A1 (2026-12-22 ET; approved by Robert before any v24 or v25 fit)
Robert: "can we run 24 and 25 in parallel from the same checkpoint?" and, to the three-run plan, "I approve it. Go."
- Three arms from the same v23 checkpoint (prereg_v23 selection), same budget (4 x 13,000 visits) and seed 25: DIAG (= v25), V24 (`../jepa_v24_decoder/prereg_v24.md`) and one shared CTL.
- CTL serves both comparisons. v25 minus CTL: as in section 5, on the v2-selected bags. v24 minus CTL: on the original bags. CTL's epoch is picked separately on each kind of bag.
- The two comparisons test different hypotheses; both are always reported, whatever the result, and no arm is dropped because another one looks better.
- V24 and DIAG are not compared head to head as a claim (two things differ). Combining them is a later version.
- Compute: 3 x 71 = 213 GPU-hours (3 days on three GPUs, 6 on two), plus step 0 (6 h) and the v24 decoder (about 2 h).
- Label check DONE (2026-12-22 ET; AI-assisted answers, trusted by Robert, "It can be trusted"): 50 of 50 runs read as diagnostic (exact 95% CI 93-100%). Artery: 29 left, 20 right, 1 unsure;
  the 49 with an answer all match classifier 2.0.0.
- Runs after stenting (the reader could not judge this): checked against the procedure data. 11 of 50 had a PCI reported on the same artery, all 11 filmed before the first device run on it.
  The other 39 have no PCI reported on that artery. None was filmed at or after a device run on the same artery.
- Weak spots, kept as is: 1 run has an unengaged catheter and no coronary filling (2%, exact 95% CI 0-11%); 6 are grainy, so a thin wire could be missed (none of the 6 has a PCI reported on that artery).
