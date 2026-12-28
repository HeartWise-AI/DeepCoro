# Single test read of merged model A: LOCKED 2026-12-28 12:50 ET (drafted 2026-12-27; no test prediction or result of this model exists yet)

Approved by Robert Avram on 2026-12-28, after the lock, these rules and the single read were put to him: "Go", then "GO and if it works move to nas". A pass therefore also allows a copy to the lab NAS. Later the same day, before any result: "Yes and PACs ai / hugginface too but privat". A pass therefore also allows a private Hugging Face upload and the PACS-AI release steps (container change reviewed as usual). Nothing public.

## Locked model
merge_A = equal weight average of v16 epoch 3, v17 epoch 3 and v19.2 (prereg_merge.md). sha256 4dd48330cb6c2ddd986255ecfa5b60a2f749b72613e517c1e406e23de61eda42.
Compared with v19.2 on the same studies, same inputs, same scorer (score_v21.py), paired patient bootstrap, 2,000 draws.

## Cohort
2017-2024 test set (3,194 studies / 2,941 patients) minus every patient of the 2026-12-25 test sample and minus every reader-study patient: 2,148 studies / 2,048 patients.
Fixed and hashed as a file before any score is computed.

## Pass (all needed)
1. Gain: at least one of three measures named now is higher than v19.2 with a 98.33% interval above 0 (three measures): 17-segment stenosis r, CTO AUPRC micro, calcification AUPRC micro.
2. No loss on the main measure: stenosis r difference above 0 and its 95% lower limit above -.005.
3. Lower limits (95%): stenosis macro AUROC above -.005; ~~blocked artery AUPRC above -.03~~ (dropped, see amendment 1); pooled FFR/iFR AUROC above -.03 on the point estimate (too few cases for an interval rule).
4. Thrombus AUPRC macro and micro: per-model 95% intervals overlap or higher.

## Reported whatever the result
Every target, both combined scores, distal LAD / LCx / RCA, D1, D2, OM1, OM2, PDA, PL, LVP. The Stanford row stays separate and private.

## Known before the read
- The expected stenosis r gain is small. From validation (+.005, interval .002 to .008), a clear r gain on 2,148 studies has roughly a 70% chance if the validation gain is real in full, and roughly 25% if it is half real (normal approximation). That is why CTO and calcification are named too.
- This follows more than 50 checkpoints scored on validation, so the validation gain is optimistic.
- Read once. No second model, threshold or epoch is chosen from it. A pass makes merged model A eligible for the release steps; the release steps allowed after a pass are listed at the top.
- This changes the release rule of prereg_v21 section 4 for this model (three named measures instead of any of seven); approved with the rest on 2026-12-28.

## Procedure fixed before the read
- Both models are run now with the same tool (v19.2's own frozen source, curated_test_bags_v1 bags, side_lookup_v21, peak_s2 frames). The comparison uses this v19.2 rerun. The v19.2 predictions saved on 2026-11-20 are only a cross-check: mean absolute stenosis difference below 0.1 points, checked without labels before scoring; otherwise stop and report.
- Both models must have a finite prediction for every cohort study before scoring starts. Labels are joined only in the scoring step.
- score_test.py is checked on validation first (it must reproduce result_validation.json). Bootstrap: patients, 2,000 draws, seed = draw number. 98.33% interval = percentiles 0.833 and 99.167.
- Thrombus rule: the upper 95% limit of merged model A is at or above the lower 95% limit of v19.2, for macro and micro.

## Amendment 1 (2026-12-28 17:31 ET, before any test label was read for this model)
Robert Avram: "Yes please rewrite it and drop blocked armies fro test url", after "I dont care about blocked arteries its not even CTO".
- The blocked artery AUPRC condition is removed from the pass rule. The measure is still reported, with its interval.
- Everything else is unchanged: one gain in stenosis r, CTO AUPRC or calcification AUPRC; stenosis r; macro AUROC; pooled FFR/iFR AUROC; thrombus.
- Made after validation looks at the version with new masks (900 to 3,100 of 4,647 studies), where this measure was lower than v19.2 (.385 vs .443). No test result was known.
- The version to score (old or new masks, retrained or not) is not chosen yet. Its checksum is added here before scoring, and it is scored once.
