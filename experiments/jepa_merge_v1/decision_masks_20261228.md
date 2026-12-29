# Which masks place the crops: Robert's provisional choice (2026-12-28 15:53 ET, no test label read)
Robert, 2026-12-28, after the interim table at 2,100 of 4,647 validation studies: "i see a slight increase in distal; but not marginals and diagonals i think we keep teh new masks for now".
- Recorded as a provisional choice of the NEW version (merge_A_newmasks.pt, sha256 f168fd18...). prereg_mask_reading.md stays as written and is still applied to all 4,647 studies; if its recommendation differs, that is reported beside the choice, not changed.
- Label-free test predictions of NEW are made now, same cohort file and tool. Scoring stays held (no GO_SCORE) until Robert confirms one version after the full validation result.
- Interim at that time, new minus old: distal AUROC +.009 [-.007, .026]; blocked artery AUPRC -.067 [-.109, -.026]. The locked test rule needs blocked artery AUPRC against v19.2 above -.03 at the lower limit.

## Blocked arteries no longer count in the mask decision (2026-12-28 17:29 ET, no test label read, final validation result not yet available)
Robert, 2026-12-28: "I dont care about blocked arteries its not even CTO idk how we use that label but maybe we need ro retrain it".
- The blocked artery AUPRC condition is dropped from the old vs new mask decision. It is still reported. Made after the interim looks at 900, 2,100 and 3,100 studies, where this condition was failing.
- The other conditions of prereg_mask_reading.md stay. At 3,100 studies, new minus old masks: stenosis r lower limit -.010 (needs above -.005) and common-scale combined score -.60 (needs 0 or more), so both are still missed; macro AUROC and pooled FFR/iFR are met.
- The locked test rule (prereg_test_read.md) also has a blocked artery condition. It is unchanged until Robert says so.
- Label: segment stenosis of 99% or more in the cath report, chronic or acute. The head uses the mask size of the segment and its parent as input, so it was fitted to the old masks. Retraining is a proposal, not started.

## Robert keeps the new masks; the rule is not changed (2026-12-28 18:06 ET, no test label read, full validation result not yet available)
Robert, 2026-12-28, after the interim look at 4,300 of 4,647 studies: "Yes, please keep the rule. I would keep the new masks."
- The rule in prereg_mask_reading.md stays as written (blocked arteries reported only, his earlier decision). Its result will be reported as it comes out, even if it says remove.
- The new masks are kept by Robert's decision, not by the rule. At that look the rule said remove, on two conditions: stenosis r lower limit -.0057 (needs above -.005) and common-scale score -.42 against the old masks (needs 0 or more). Any report of this model must say so.
- What this settles: plan_retrain_heads.md falls back to the old masks if the retrained parts are not adopted, "unless Robert decides otherwise". He has: the fallback is now the new masks without retraining.
- Test read: still held. The version (new masks with or without the retrained parts) is known only after the retraining result. Its checksum goes into prereg_test_read.md before scoring.

## Full validation result (4,647 studies, 2,000 draws, 2026-12-28 6:23 PM ET): the rule says REMOVE
Met: macro AUROC lower limit (+.0011, needs above -.005), pooled FFR/iFR AUROC (-.0006, needs above -.03). Missed, four conditions:
- stenosis r, new minus old, lower limit -.0058 (needs above -.005);
- common-scale score, new minus old, -.47 [-.93, .03] (needs 0 or more);
- stenosis r against v19.2, +.0053 [-.0005, .0114] (needs an interval above 0);
- common-scale score against v19.2, +.23 [-.28, .79] (needs an interval above 0; old masks +.69 [.43, .95]).
Reported only: blocked artery AUPRC -.055 [-.082, -.028]. Robert's decision to keep the new masks was made before this result; he has been shown it and asked to confirm.

## Retraining of the output parts: not adopted (2026-12-29 12:07 AM ET, no test label read)
CTO AUPRC did not recover (.151; new masks .146, old masks .172) and the common-scale score stays below the old masks (-.33 [-.85, .21]). Details in plan_retrain_heads.md. By Robert's decision of Dec 28 the fallback is the new masks without retraining; he has been asked, and has not answered, whether that still holds now that the retraining failed. The mixed version (why_masks/prereg_mixed_masks.md) is still running.

## Mixed version passes its rule (2026-12-29 1:46 AM ET, no test label read)
New masks for the crops, old masks for the full views: all eight checks met (why_masks/prereg_mixed_masks.md). It is the proposed version. Nothing is adopted and no test prediction is made for it until Robert decides.
