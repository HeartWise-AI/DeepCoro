# v24 pre-registration (2026-12-22 ET): better segment masks inside DeepCORO

> **OFF HOLD, Robert 2026-12-22 (~22:20 ET):** "The full mask training (v24) is off hold. I want to run it" and "If the plan leaves nothing for me to choose, start it as soon as a GPU has room." Covers V24 and its control CTL (about 142 GPU-h), not v25. Conditions: do not stop or slow v23 or anyone's job, GPU 0 untouched, test set unread. (It was on hold from 18:20 ET after test 1, r .537 to .534.)
> Start confirmed, Robert 2026-12-23: wait for v23 to finish, as in section 2 (starting early from epoch 3 was offered and declined).
> Order: V24 first, then CTL. Teacher: names40_A3 (names test B), or the 80-frame network if it meets prereg_names80.md before the decoder is taught.

> **Amended by Robert, 2026-12-23 (~21:30 ET): "Yes go for 24/ stop 23".** v23 was stopped in epoch 8 of 9, so epochs 8 and 9 are not candidates; start = v23 epoch 3, the best of epochs 2-7 by prereg_v23 section 5 (-1.29).
> Teacher: the new combination (names40_A3; where the average of the three networks retrained on 310 approved images draws a side branch, that average replaces it; prereg_names310.md, rule met) is tried first. Written before its decoder is taught:
> it is used only if (1) Gate C passes against v23's own decoder and (2) its branch Dice on ARCADE VAL is above that of the names40_A3 decoder (.4084). Otherwise V24 uses the names40_A3 decoder, which already passed Gate C (+.041 [.009, .072]). Everything else is unchanged. ARCADE VAL has now been used for several choices, so its numbers are optimistic.
> **Result (22:17 ET): rule met, V24 uses the new teacher.** Branch Dice .368 own, .408 names40_A3 decoder, .432 new; new minus own +.064 [.030, .098], distal +.029 [.013, .047]; new minus names40_A3 decoder +.024 [-.002, .050].

Status: plan approved by Robert 2026-12-22 ("I approve it. Go.", three-run plan). Not launched; launch needs Robert's final OK (`step3/v24v25_prep/GO`). Only Robert amends it.
Replaces prereg_v24_DRAFT.md. Changes from the draft: no larger frame extraction (decoder screen, Robert 2026-12-22); teacher v4 or v5 decided by the teacher swap test, not on ARCADE TEST;
decoder gate on ARCADE VAL, so ARCADE TEST stays unread; shared control and seed 25 with v25.

## 1. Hypothesis
v23 places its crops with a small mask decoder that copies the segmentation teacher and is weak on side branches (ARCADE VAL branch Dice .354). Its weights are frozen during v23.
A better decoder places crops better on side branches and distal segments, and improves those segments without losing a gated target.

## 2. One change: the masks
| | V24 | CTL (shared with v25) |
|---|---|---|
| Init | v23 checkpoint selected by prereg_v23, with the new decoder body swapped in and its intermediate gate reset to 0 | the same checkpoint, unchanged |
| Mask cache for the retention loss | 1,000 ARCADE + 8,620 MHI frames, chosen teacher | v23's cache |
| Videos | curated_v21 | curated_v21 |
| Recipe, budget, seed | v23 overrides, 4 x 13,000 visits, seed 25 | same |

## 3. Steps before training
1. Teacher: rule in `step3/v24_prep/teacher_swap/prereg_teacher_swap.md` (v5 only if it wins there, otherwise v4).
2. Decoder: tokens of the training frames recomputed with the selected v23 encoder, then recipe longW (branch weight 3, 30 epochs).
3. Gate C, ARCADE VAL (200), new decoder vs v23's own decoder, both on the v23 encoder, paired image bootstrap 2,000: branch Dice delta >= .02 with CI > 0 AND distal delta >= -.02.
   If it fails, V24 is not launched and Robert is told.

## 4. Evaluation, selection, claim
- Every epoch on validation, original bags, `score_v21.py`: all targets, distal LAD / LCx / RCA, D1, D2, OM1, OM2, PDA, PL, LVP, FFR and iFR, and the separate Stanford FAME 3 row (descriptive).
- Gate and score: prereg_v23 section 5. Tie within .05 z: earlier epoch. Futility: after epoch 2, stop if the best score is below the init's AND stenosis AUROC is more than .01 below it.
- Claim "better masks help": V24 minus CTL at their selected epochs, original bags, paired patient bootstrap (2,000), score > 0 with 95% CI > 0. Branch and distal deltas are reported, secondary.
- If no epoch passes the gate: not releasable, v19.2 stays. Test set: read once, for one locked checkpoint, only with Robert's OK.

## 5. Limits
One seed per arm. Validation selects the epoch, so its numbers are optimistic. ARCADE VAL was used for the decoder screen, the teacher and Gate C.
