# Merged model A with new masks for the crops and old masks for the full views (written 2026-12-28, 10:40 PM ET, before the run)

**What.** Same weights as merged model A. The new mask decoder chooses the crops and weights the inside of the crops; the old mask decoder weights the full views and gives the mask size inputs. No training. One model file with two mask decoder parts, one pass of the encoder.

**Why.** Swap test on 1,219 validation studies (`score_swap.py`, `score_swap_stenosis.py`): the new crops give the stenosis gain and do not change CTO; the new full view weighting causes the whole CTO loss.

**Known limit.** The idea was chosen on 1,219 of the 4,647 validation studies, and these hold all 430 studies with a CTO. The full run is therefore no independent confirmation for CTO. It adds what the sample could not show: FFR/iFR, calcification, the common scale score and stenosis on all studies. Independent confirmation is only the single test read.

**Run.** All 4,647 validation studies, 2,000 patient bootstrap draws, same scoring code as `mask_head/score_reading.py`. First check: the runner must reproduce saved predictions of the old and the new version, and the swap test values for the mixed version.

**Passes if all hold**
1. against old masks: stenosis r (17 segments, imaged) and macro AUROC, 95% lower bound > -.005
2. CTO AUPRC (all segments together): point at least that of the old masks, and higher than the new masks with a 95% interval above 0
3. pooled FFR/iFR AUROC and iFR r: point not more than .03 below the old masks
4. common scale score: point at least that of the old masks, and above v19.2 with a 95% interval above 0

Reported only: blocked arteries, thrombus, distal and branch segments one by one.

**Against the retrained output parts (new masks everywhere).** If only one of the two passes, that one is proposed. If both pass, the higher common scale score is proposed, unless the 95% interval of the difference includes 0; then the mixed version, because it needs no new training. Robert decides; nothing is adopted and the test set stays closed until then.

## Result (2026-12-29 1:46 AM ET, 4,647 studies, 2,000 draws; result_mixed.json): PASSES, all checks met
| Check | Result |
|---|---|
| Stenosis r, mixed minus old masks | +.008 [.003, .012] |
| Macro AUROC, mixed minus old | +.007 [.004, .009] |
| CTO AUPRC | .175; old .172; mixed minus new +.030 [.015, .046] |
| Pooled FFR/iFR AUROC, mixed minus old | +.002 (point) |
| iFR r, mixed minus old | -.014 (point) |
| Common scale, mixed minus old | +.30 [-.03, .71] |
| Common scale, mixed minus v19.2 | +1.00 [.59, 1.45] |

The retrained version did not pass, so the mixed version is the one proposed. Not adopted: Robert decides.

**Exploratory check, not part of the rule, decided after the result:** the 3,238 studies (2,929 patients) with no patient in the swap test sample (score_mixed_unseen.py, result_mixed_unseen.json; no CTO there). Mixed minus old: macro AUROC +.005 [.002, .009], branches AUROC +.006 [-.001, .013], stenosis r .000 [-.007, .007], distal r -.005 [-.022, .014]. Mixed minus v19.2: macro AUROC +.008 [.004, .011], stenosis r +.006 [-.001, .012]. So the AUROC gain holds in studies that did not suggest the idea; the stenosis r gain over the old masks does not. The full-set r gain is probably optimistic.
