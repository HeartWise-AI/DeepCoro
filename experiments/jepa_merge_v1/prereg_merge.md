# Merge test: one model from averaged weights (written 2026-12-24 21:13 ET, before any merged model was scored)

Robert, 2026-12-24 (question dialog): a merged-weights model counts as one model; report a fixed-spread score beside the agreed one
and require both; use the 766 held-out 2025 studies (not the test set) as a veto. No training. Validation only. The test set stays unread.

## Recipes (fixed)
- A = equal average of v16 epoch 3, v17 epoch 3 and v19.2.
- B = equal average of v16 epoch 3, v19.2 and v21 control epoch 2.
- All shared tensors are averaged except the vessel-mask decoder (mask_decoder), which stays v19.2's. Occlusion head: v19.2 (A), v19.2 and v21 control (B).
- Inputs: v19.2's own frozen source, validation bags, frame sampling (peak_s2) and crops.

## Steps
1. Tool check: v19.2 rerun on 500 random validation studies (seed 0). Pass: mean absolute difference below 0.1 stenosis points and 17-segment r within .0005 of the saved predictions. If it fails: stop.
2. Early stop: 1,000 random validation studies (seed 1). A recipe whose 17-segment r is below v19.2 on them stops there.
3. Full validation (4,647 studies), paired with v19.2, 2,000 patient bootstraps, 97.5% intervals (two recipes).

## Pass (all needed)
- 17-segment stenosis r: difference at least +.004, interval above 0.
- Fixed-spread score: at least +0.4, interval above 0. Spreads (SD of the paired difference, fixed for every model): stenosis r .00395, FFR AUROC .0525, FFR r .0736, iFR AUROC .0231, iFR r .0447, CTO AUPRC macro .0132 / micro .0126, calcification AUPRC macro .00945 / micro .00716; same 7-item mean as the agreed score.
- Agreed score (prereg_v23 section 5) above 0, and all five gate items pass.
- Lower limits: occlusion AUPRC above -.03, stenosis macro AUROC above -.005, pooled FFR/iFR AUROC above -.03.
- If both pass: the higher fixed-spread score.

## Veto (winner only)
766 held-out 2025 studies: dropped if the r difference from v19.2 is below 0 or its 95% lower limit is below -.005. A pass is not proof of a gain.

## Limits stated in advance
The idea came from the same validation set (more than 50 scored checkpoints), so a pass is optimistic. A pass makes a candidate, not a release. Any test read needs Robert's yes.
