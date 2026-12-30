# Can better masks alone improve v19.2? Segmentation network used directly, no decoder, no training
Written 2026-12-22 13:44 ET, before any result. Robert 2026-12-22 13:44 ET: "Let's do number 1 and number 2."
Data: the 4,647 validation studies used for every version. No test data.
Arms: (0) v19.2 as deployed (saved predictions); (S2) v19.2 with the v4-taught decoder, no training (saved, 2026-12-15 screen; same crop settings as N);
(N) v19.2 where every mask comes straight from the segmentation network seg_train/v5/runs/names40_A3/best.pt (MiT-B4, 512 px, side + view + angles; unknown side = the more confident of the two).
N replaces the masks everywhere they are used: crop placement, evidence weighting, mask statistics. Encoder, heads and thresholds are v19.2's, unchanged. Soft fallback .15 and patched catheter filter as S2.
Primary: mean r over 7 branch segments (D1, D2, OM1, OM2, ramus, PDA, posterolateral), imaged segments, N minus v19.2, paired patient bootstrap 2,000, seed 0.
Better masks help without training if: branch gain >= +.010 with interval above 0, 17-segment r not below -.005, stenosis AUROC (17) not below -.005.
Reported too: N minus S2; every segment; distal LAD / LCx / RCA; FFR, iFR, CTO, calcification, thrombus, occlusion; share of studies with an own crop per segment.
If met: propose a training run with these masks (Robert decides). If not met: masks alone do not help a model trained on the old masks. That does NOT rule out a gain after training with them, because v19.2's heads learned on the old crops.
Extra read-out for that question (descriptive): in the segments where N gives a crop and v19.2 had none, does r improve?
Note 2026-12-22 13:59 ET, before any result: v19.2's saved predictions hold only the number of crops per study, not which segments had one. The "newly cropped" read-out therefore compares with S2 (v4 decoder), not v19.2. The rule is unchanged.
