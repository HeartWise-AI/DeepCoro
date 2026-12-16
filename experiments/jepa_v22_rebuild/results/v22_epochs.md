# v22 per-epoch validation log (4,647 studies / 4,052 patients; vs v19.2, paired patient bootstrap, 500 draws)

| Epoch | Sten. AUROC | Sten. micro | Sten. r | Distal r | CTO AUROC | Thromb. AUROC | Calcif. AUROC | Occl. AUROC | FFR AUROC | FFR r | iFR AUROC | iFR r | Gate | Score (z) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v19.2 | 0.866 | 0.896 | 0.537 | 0.507 | 0.833 | 0.908 | 0.864 | 0.944 | 0.757 | 0.468 | 0.774 | 0.502 | | |
| 1 (not a candidate) | 0.833 (-0.033*) | 0.868 (-0.029*) | 0.410 (-0.127*) | 0.352 (-0.155*) | 0.803 (-0.030*) | 0.771 (-0.137*) | 0.828 (-0.037*) | 0.910 (-0.034*) | 0.659 (-0.099) | 0.265 (-0.203*) | 0.733 (-0.041) | 0.410 (-0.092*) | FAIL | -6.07 |

(difference vs v19.2; * = paired 95% CI excludes 0). Score = prereg section 3 formula (mean z of 7 items), monitoring only.
