# Does the new segmentation network (v5) make a better teacher for DeepCORO's mask decoder than v4? (2026-12-22 ~12:05 ET, before any fit)
Robert 2026-12-22: "You can also try the new segmentation model". Cheap test before any v24 training; encoder frozen (ej_ft_ep15).
Arms, identical except for the MHI masks: T4 = v4 (3 networks averaged); T5 = v5 A3 (one MiT-B4 network, winner on ARCADE VAL .646 vs v4 .602-.619 single / .621 averaged).
Frames: longW set (1,000 ARCADE hand-labelled + 2,604 + 6,056 MHI) minus the 40 Labelbox frames, left out of both arms. Same confidence rule in both arms:
MHI pixels count where the teacher's highest probability is >= .5 (0 in the anonymization border of the v3 frames). Recipe longW: branch weight 3, 30 epochs, lr 1e-4, batch 8, seed 0.
Read-out 1: ARCADE VAL (200), Dice for 17 segments, branches, distal; paired image bootstrap 2,000.
Read-out 2: the 40 MHI frames with Robert's names: share of pixels with the right DeepCORO segment where both decoders and the reader have a vessel; paired bootstrap by frame 5,000.
T5 becomes the v24 candidate if ARCADE VAL branch OR 17-segment delta has CI > 0, distal delta >= -.01, and the MHI delta >= -.01. Otherwise v4 stays.
Limits: one seed; ARCADE VAL also selects the epoch and chose A3; v5 A3 and v4 both saw most MHI frames in training, v5 with v4's labels; other frames of the 40 patients may remain in
training (same in both arms); edits started from v4's masks, which favours T4 on read-out 2. ARCADE TEST not read.
