# v24 pre-registration (DRAFT, 2026-12-19 ET): better branch masks for the crops

Status: DRAFT. Robert 2026-12-19: "yes let's do it ... most frames are generated with Nano Banana so I can scale it up".
Nothing launched. Only Robert approves or amends.

## 1. Problem (measured)
v23's crops come from the mask decoder inside the model, trained to copy a segmentation teacher on 3,804 frames
(ARCADE hand labels + 868 MHI studies, one video each). Its held-out Dice on the small branches is low and did not move when
the teacher changed from production frozen/v1 to v4 (v1-v20 decoder vs v22/v23 decoder): D2 .13/.10, OM1 (12a) .28/.18,
OM2 (12b) .13/.16, left PL (14) .18/.19, D1 .41/.43. v4 itself on ARCADE test: D2 .40, OM .51, D1 .48.
=> the bottleneck is the copy (too few frames, branches are few pixels), not the teacher. v23's weakest validation items are
distal LAD (-.04 vs v19.2), stenosis % r and distal r, and the branch segments.

## 2. Stages (each has its own gate; a failed gate stops the chain and is reported)
A. More MHI labels from Nano Banana 3 (NB3).
   - Export N new anonymized key frames with nb3_mhi/export_keyframes.py into mhi_keyframes_nb3/v3 (v1/v2 untouched):
     curated TRAIN split only, patients not already in v1, pixels only, text masked, random names, mapping in private/ (700).
     Over-sample left cranial/caudal and right views where D1/D2/OM/PL are visible (view classifier labels), and up to 2 key
     frames per video (different cardiac phase).
   - NB3: ONE run per frame, the v2 prompt (SIDE | DOMINANCE | VIEW + angles), same cleaning (clean_mhi_v4.py rules).
   - Gate A: QC sheet of 40 random frames + independent review (as for labels_clean_v4) = GO; rejected-frame rate <= 10%.
   - N and $ cap: Robert sets (proposal: N = 6,000, about $330 at the v2 rate of ~$0.055/frame; shared NB3 budget $2,000).
B. Segmentation teacher v5 = the v4 recipe (train_seg26_cond.py, view+side conditioned MiT-B2) on ARCADE train + MHI v2 + v3.
   3 seeds. Adopt v5 as teacher only if, on ARCADE TEST (300 images, paired image bootstrap vs v4): 13-segment macro Dice
   delta CI > 0 OR branch mean Dice (D1, D2, OM, PDA, PL) delta >= +.03 with CI > 0, and no segment falls by > .03.
   Secondary (descriptive): official ARCADE score with the presence classifier (v4 = .436). Otherwise the teacher stays v4.
C. Decoder v24. Teacher (v5 or v4) labels MHI training frames at scale: up to 3 key frames per video, 2 videos per study,
   curated train split (~20,000-40,000 frames; local GPU, no API). Training set = ARCADE train hand labels + NB3 clean labels
   (all MHI v2+v3 frames, direct) + teacher soft labels. Loss: cross-entropy with class weights proportional to
   1/sqrt(pixel frequency) (branches up-weighted), same 224 grid. Warm start = v23's decoder. Encoder frozen (v23 selected).
   Gate C (held-out, never used for training or selection of anything else):
   (i) ARCADE TEST hand labels at 224: branch mean Dice (D1, D2, 12a, 12b, 14, 16, 4) >= current + .05, CI > 0;
   (ii) distal LAD, LCx, RCA Dice not lower than current by > .02;
   (iii) MHI held-out NB3 frames (500, patient-disjoint): same direction as (i);
   (iv) crop audit on MHI validation studies: crop recall for D1, D2, OM1, OM2, PL not lower than current (descriptive gain).
D. v24 training. Init = the v23 checkpoint selected under prereg_v23 (after v23 ends, ~Dec 24), with the Gate-C decoder
   swapped in. Same recipe as v23 (full passes of 13,000 studies, batch 2, mask cache = stage C set, mask weight .2),
   4 epochs, seed 24. Control arm v24-CTL: same init, same epochs, v23 decoder unchanged (needs a second GPU; if none,
   descriptive comparison to the selected v23 only, stated as weaker evidence).
   Selection and release: prereg_v23 sections 3-6 unchanged (gate vs v19.2, score, futility), plus distal/branch table and
   the Stanford FAME 3 row every epoch. Test set read once for the selected checkpoint only if the gate passes.

## 3. Not in scope
- Running v4/v5 at inference to place crops (option 2): more passes per study; kept as a fallback if Gate C fails.
- Higher-resolution decoder (option 3).

## 4. Data and rules
New frames: training split only, anonymized as v1/v2 (NB3 approved for anonymized images, Robert 2026-12-11). New dataset
version registered (heartwise-dataset-update). No validation or test patient frame is labelled or used to train any stage.

## 5. Open for Robert
1. N new frames and the $ cap for NB3 (and how much of the $2,000 is left after RADAR).
2. GPU for stages B/C while v23 runs: all 4 GPUs are busy today (v23 on GPU 2; 0, 1, 3 used by other sessions).
3. Control arm in stage D: yes if a second GPU is free.
