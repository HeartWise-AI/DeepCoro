# DRAFT: single test read of merged model A (written 2026-12-27 ET; NOT approved, no test result opened)

Needs Robert's explicit yes to (1) lock merged model A, (2) these rules, (3) the read itself. Until then the test set stays unread.

## Locked model
merge_A = equal weight average of v16 epoch 3, v17 epoch 3 and v19.2 (prereg_merge.md). sha256 4dd48330cb6c2ddd986255ecfa5b60a2f749b72613e517c1e406e23de61eda42.
Compared with v19.2 on the same studies, same inputs, same scorer (score_v21.py), paired patient bootstrap, 2,000 draws.

## Cohort
2017-2024 test set (3,194 studies / 2,941 patients) minus every patient of the 2026-12-25 test sample and minus every reader-study patient: 2,148 studies / 2,048 patients.
Fixed and hashed as a file before any score is computed.

## Pass (all needed)
1. Gain: at least one of three measures named now is higher than v19.2 with a 98.33% interval above 0 (three measures): 17-segment stenosis r, CTO AUPRC micro, calcification AUPRC micro.
2. No loss on the main measure: stenosis r difference above 0 and its 95% lower limit above -.005.
3. Lower limits (95%): stenosis macro AUROC above -.005; blocked artery AUPRC above -.03; pooled FFR/iFR AUROC above -.03 on the point estimate (too few cases for an interval rule).
4. Thrombus AUPRC macro and micro: per-model 95% intervals overlap or higher.

## Reported whatever the result
Every target, both combined scores, distal LAD / LCx / RCA, D1, D2, OM1, OM2, PDA, PL, LVP. The Stanford row stays separate and private.

## Known before the read
- The expected stenosis r gain is small. From validation (+.005, interval .002 to .008), a clear r gain on 2,148 studies has roughly a 70% chance if the validation gain is real in full, and roughly 25% if it is half real (normal approximation). That is why CTO and calcification are named too.
- This follows more than 50 checkpoints scored on validation, so the validation gain is optimistic.
- Read once. No second model, threshold or epoch is chosen from it. A pass makes merged model A eligible for the release steps; release needs a separate yes.
- This changes the release rule of prereg_v21 section 4 for this model (three named measures instead of any of seven); Robert to confirm or amend.
