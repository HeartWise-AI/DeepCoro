# Does the network trained on all of Robert's images replace names40_A3 as teacher? (written 2026-12-23 06:18 ET; batch 3 is being annotated, none of its labels has been exported or scored)
Data: the 110 named images plus batch 3 (100 new patients, pre-filled by names40_A3). Run once, when batch 3 is complete.
1. First score names40_A3 as it is on batch 3 (it never trained on these images).
2. Candidate: same recipe as own_curve.py (start A3, 400 steps, 4 of 8 images per batch are Robert's). 5 folds of batch 3 by patient: train on the 110 plus 80 of batch 3, score the 20 left out. Seeds 0-2.
3. Score: per image, share of pixels with the right name on Robert's vessel that both networks draw; same for side branches; candidate minus names40_A3, mean of the seeds, bootstrap by patient 5,000.
Rule, all three needed: (a) all vessels: 95% interval above 0; (b) side branches: difference not below 0; (c) ARCADE VAL Dice, 17 segments and branches: not more than .01 below names40_A3.
Met: train one final network on all 210 images, seed 0; it becomes the proposed teacher. Not met: names40_A3 stays.
Reported, not in the rule: each segment (second diagonal and left posterolateral did not improve in the learning curve), left and right side, missed and extra vessel pixels.
Limits: batch 3 was corrected from names40_A3 pre-fills, which favours names40_A3, so a win is conservative; images were chosen for hard branches.
Use in v24 changes the v24 plan and needs Robert's OK; it was asked on 2026-12-23 and is not answered. v24 is not delayed for this.
