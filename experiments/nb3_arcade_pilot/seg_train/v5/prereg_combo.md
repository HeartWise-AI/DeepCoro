# Which mask pre-fills Labelbox batch 4? (2026-12-23 11:26 ET, before any combination was scored)
Robert 2026-12-23: "since the issue is in the side branches, can we generate new masks using both and combine both outputs for annotation on label box" / "Let's annotate maybe a new batch with a new teacher as well."
Networks: current = names40_A3; retrained = same recipe on all 210 named images (seeds 0-2). The labels are AI-assisted; batch 3 has not been reviewed by Robert.
Candidates: (1) current; (2) retrained; (3) override: current, but where the retrained network draws a side branch its name wins; (4) either: where either network draws a side branch the retrained network decides; (5) average of the two networks' probabilities.
Choice, on ARCADE VAL (200 images, expert masks, in no training set): best mean Dice over the five side branches (D1, D2, OM1, OM2, ramus) among candidates whose 17-segment mean is not more than .005 below current. Mean of 3 seeds.
Reported next to it, not deciding: batch 3 left-out images, all 100 and the 70 without a flag from the annotator.
This picks a pre-fill only. The teacher for v24 stays names40_A3.

Note 2026-12-23 ~11:30 ET, before the result: Robert says the labels, batch 3 included, were drafted by Claude, corrected by Claude and Robert, and approved by Robert. This replaces "has not been reviewed" above. The choice rule is unchanged.
