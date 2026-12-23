# Do 310 approved images give a better teacher? (written 2026-12-23 16:49 ET; batch 4 is complete in Labelbox, none of its labels has been exported or scored)
Images: the 210 of prereg_names210.md plus batch 4 (100 new patients). Labels drafted by Claude, corrected by Claude and Robert, approved by Robert.
Networks: current = names40_A3. Candidate = current everywhere, but where the network retrained on Robert's images draws a side branch its name wins (the "override" of prereg_combo.md, chosen before this batch existed).
Retraining: recipe unchanged (start A3, 400 steps, 4 of 8 images per batch are Robert's), 5 folds of batch 4 by patient: train on 210 + 80, score the 20 left out, seeds 0-2.
Score: share of pixels with the right name, on Robert's vessel that every network draws; mean of the seeds; bootstrap by patient 5,000.
Rule, all three needed, candidate minus current:
(a) batch 4 left out, side branches: 95% interval above 0;
(b) batch 4 left out, all vessels: 95% interval above -1 point;
(c) ARCADE VAL (200 images, expert masks, never trained on): five side branches (D1, D2, OM1, OM2, ramus) at least +.01 Dice, and 17 segments not more than .005 lower.
Met: train the final networks on all 310 images (seeds 0-2); the combination becomes the proposed teacher. Not met: names40_A3 stays the teacher.
Second question, is another batch worth it? Yes only if the network trained on 290 images beats the one trained on 210 (retrained210_s0-2, which never saw batch 4) on batch 4 side branches with a 95% interval above 0.
Reported, not in the rule: each segment, distal segments, left and right, the retrained network alone.
Limits: batch 4 was pre-filled with the 210-image combination, which favours the candidate over current in (a) and (b), so (c) is the outside check; ARCADE VAL was already used to choose the override rule. The same pre-fill favours the 210-image network in the second question, so a yes there is conservative. Images were chosen for hard side branches.
Use in v24 changes the v24 plan and needs Robert's OK (asked 2026-12-23, not answered). v24 is not delayed for this.
