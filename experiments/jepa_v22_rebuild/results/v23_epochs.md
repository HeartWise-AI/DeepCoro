# v23 per-epoch validation log (4,647 studies / 4,052 patients; vs v19.2, paired patient bootstrap, 500 draws)

| Epoch | Sten. AUROC | Sten. micro | Sten. r | Distal r | CTO AUROC | Thromb. AUROC | Calcif. AUROC | Occl. AUROC | FFR AUROC | FFR r | iFR AUROC | iFR r | Gate | Score (z) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v19.2 | 0.866 | 0.896 | 0.537 | 0.507 | 0.833 | 0.908 | 0.864 | 0.944 | 0.757 | 0.468 | 0.774 | 0.502 | | |
| 1 (not a candidate) | 0.855 (-0.011*) | 0.888 (-0.009*) | 0.495 (-0.043*) | 0.461 (-0.045*) | 0.842 (+0.009) | 0.887 (-0.021) | 0.858 (-0.006) | 0.948 (+0.005) | 0.676 (-0.081) | 0.405 (-0.063) | 0.765 (-0.009) | 0.530 (+0.028) | pass | -1.60 |

(difference vs v19.2; * = paired 95% CI excludes 0). Score = prereg section 3 formula (mean z of 7 items), monitoring only.
