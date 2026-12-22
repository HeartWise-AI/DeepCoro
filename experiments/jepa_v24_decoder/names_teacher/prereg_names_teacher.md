# Does the network retrained on Robert's names help, on frames it never saw corrected? (2026-12-22 13:59 ET, before any fit and before the blind read closed)
Robert 2026-12-22: "Let's do number 1 and number 2. The blind read is almost done."
Networks: A3 (before names) and names40_A3 (after 400 steps on 40 corrected left coronary frames). Check: the 30 blind-read frames (21 left, 9 right), other frames than the 40.
Reference on a frame: Robert corrected it twice (once from v4's outline, once from Nano Banana's). Only pixels where both corrections give the same segment count, so neither starting point decides the name.
Test A, networks: share of right names on those pixels where both networks have a vessel; paired bootstrap by frame 5,000. Helps if names40 minus before > 0 with interval above 0. v4 (one network) shown for reference.
Test B, as teachers: two DeepCORO decoders, same recipe as teacher_swap (longW, 30 epochs, seed 0, frozen encoder), U5 taught by A3, U6 by names40_A3. The 40 AND the 30 frames are left out of both.
names40_A3 replaces A3 as the v24 teacher if U6 minus U5 on right names (30 frames) has its interval above 0, and ARCADE VAL 17-segment, branch and distal Dice each fall by no more than .01.
Test A positive but B not: the decoder does not pass the better names on; keep A3 for the decoder. Left and right shown separately (the 40 were all left).
Limits: one seed; A3, names40_A3 and v4 all saw the 30 images earlier with v4's labels (same for both networks compared; favours v4 in the reference row); some of the 30 may show patients who have other frames in training. ARCADE TEST not read.
