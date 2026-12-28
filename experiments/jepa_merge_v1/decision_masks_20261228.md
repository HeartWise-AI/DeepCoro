# Which masks place the crops: Robert's provisional choice (2026-12-28 15:53 ET, no test label read)
Robert, 2026-12-28, after the interim table at 2,100 of 4,647 validation studies: "i see a slight increase in distal; but not marginals and diagonals i think we keep teh new masks for now".
- Recorded as a provisional choice of the NEW version (merge_A_newmasks.pt, sha256 f168fd18...). prereg_mask_reading.md stays as written and is still applied to all 4,647 studies; if its recommendation differs, that is reported beside the choice, not changed.
- Label-free test predictions of NEW are made now, same cohort file and tool. Scoring stays held (no GO_SCORE) until Robert confirms one version after the full validation result.
- Interim at that time, new minus old: distal AUROC +.009 [-.007, .026]; blocked artery AUPRC -.067 [-.109, -.026]. The locked test rule needs blocked artery AUPRC against v19.2 above -.03 at the lower limit.
