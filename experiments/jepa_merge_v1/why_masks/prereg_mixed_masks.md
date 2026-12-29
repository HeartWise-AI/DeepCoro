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
