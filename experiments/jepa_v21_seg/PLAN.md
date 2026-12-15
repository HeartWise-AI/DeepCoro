# Plan: v21 hill climb (start v19.2, lever = better masks, then mask-derived geometry)

Status 2026-12-15: written and updated with Robert's decisions, nothing launched. Each phase ends with a decision; a phase that fails stops that line and is
logged (go / same / stop) in HANDOFF.md and the decision tree. GPU estimates assume one 48 GB card.

## Phase 0. Baselines on one scorer (CPU + ~2 GPU-h, no training)

1. One scorer `score_v21.py` for all targets (T1-T8 in GOAL.md), same test rows for every model, patient bootstrap,
   paired deltas. Rows: CLIP, EchoJEPA A/B, v16, v19.2 (+ v20 as an extra row).
2. Add what is missing today: **continuous FFR and iFR** (r, MAE, ICC vs the measured value; prox/mid LAD) and
   **stenosis MAE** in percentage points. Validation first; the test columns are computed once per locked model, never
   for choosing.
3. Reproduce v19.2's released numbers within .002 before trusting the scorer.

## Phase 0b. Add 2025 to training (cohort curated_v21; before any fit) - DECIDED: option 2 (Robert, 2026-12-15 ET)

2025 inventory (read 2026-12-15 by a helper agent, local files + Notion "DeepCORO original reports"):
- `/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2025-2025_{STUDY,VIDEO}_LEVEL.parquet`: 6,426 studies /
  5,562 patients / 126,109 videos; stenosis %, calcification, thrombus, CTO, collateral, TIMI, FFR / iFR / CFR (2025 iFR
  column `_IFRHYPEREMIE` = `_IFRHYPER`). DICOMs `/media/data1/ravram/DeepCORO/2025`. No Original Datasets entry yet.
- 1,249 studies (19%) are from patients already in 2017-2024; the rest are new patients.
- **`cohorts/temporal_test_2025_v1` (locked 2026-11-23 with Robert's OK) already holds the new-patient studies with a
  curated readable video: 4,110 studies / 3,809 patients** (209 prox/mid LAD pressure values: 21 FFR, 188 iFR). Read budget
  12/year, 4 used (v16, v19.2 reference reads). 1,066 other new-patient studies have no curated video.
- Pitfall: the `Split` column on 2025 rows of the 2017-2025 merged parquet ignores the lock. Never build training from it.

**Decision (Robert, 2026-12-15 ET, from the menu below): option 2.** All 2025 goes to train/val by patient (returning
patients keep their existing split; new patients split train/val, no 2025 test); `temporal_test_2025_v1` is retired as a
test set (recorded in its LOCK/READ_LOG as superseded; reads 01-04 stay on record); **`temporal_test_2026_v1`** is built and
locked before any v21 fit, once 2026 videos arrive. Until then v21 is tested on the original 2017-2024 test (3,194 studies)
only, and the 2026 read follows. Options considered:
1. **No lock change:** add only the 1,249 returning-patient studies whose patient is already in train (val / test patients
   keep their split). Small gain in data; 2025 test intact.
2. **Full 2025 into train/val, lock 2026 instead** (`temporal_test_2026_v1`; 2026 reports exist through Nov 3, 2026 video
   request in progress). Most data; v16 / v19.2 reference reads on 2025 become non-independent; v21 waits for 2026 videos
   for its temporal test.
3. **Split 2025 by time:** first ~9 months of new patients to train/val, last months locked as `temporal_test_2025_v2`
   (reads 01-04 recorded as on v1). Pressure positives in the test shrink to roughly 50-70.

Whatever the option: patient-disjoint, versioned files, Notion Original Datasets entry (heartwise-dataset-update), counts by
year and label; both Phase 3 arms train on the same cohort; one descriptive run (v19.2 recipe, curated_v16 vs curated_v21)
shows what the 2025 data alone buys.

## Phase 1. Diagnose (validation, ~1 day CPU/GPU)

- **Mask quality inside JEPA:** decoder Dice of the v19.2 own decoder on ARCADE val/test vs v4 (.661) and frozen/v1 (.583),
  per segment.
- **Crop coverage on MHI:** share of studies where each target segment gets >= 1 crop, by side and view (the earlier audit
  found 92% missing crops for one output). Already done on ARCADE (`step3/v4teacher_prep`, `crop_coverage_v4*`).
- **Error slices:** r / AUROC by segment x imaged x crop present; FFR error by whether LAD prox/mid have crops; CTO misses
  by whether the distal vessel is visible (collateral filling) in the mask.
- Output: one table that says where the error is. If crops are already present on > 90% of target segments, masks are not
  the bottleneck and Phase 3 is reranked below Phase 4.

## Phase 2. Cheap screens (validation, frozen v19.2, ~3-5 GPU-h)

| Screen | What | Read-out |
|---|---|---|
| S1 zero-training | Run v19.2 with crops built from **v4** masks (external, inference-only) | descriptive: does any target move? |
| S2 decoder swap | v19.2 encoder + `integrated_decoder_mixed_v2` (v4 teacher, already trained) + patched catheter filter, no other change | crop gate (pre-declared) + targets |
| S3 head-only, matched | refit heads on cached pass-2 features: v4 crops vs v19.2 crops, same recipe, same seed | difference = the crops |
| S4 geometry | turn on mask geometry (`geometry_dim` > 0: min lumen width, length, reference diameter per segment) into the pressure and % heads; head-only, matched control | FFR continuous r / MAE, stenosis MAE |
| S5 CTO cue | distal fill / collateral mass from masks as an occluded/CTO input; head-only | CTO AUPRC |

A screen winner earns a place in Phase 3; it does not go to test by itself.

## Phase 2b. Fix the PDA / mid RCA crop failure, then regate (Robert 2026-12-15: fix, keep the gate)

The pre-declared crop gate (`step3/v4teacher_prep/gate`) fails on PDA (-.037 [-.092, +.009]; 3 ARCADE val images, ids 4,
13, 99, get no PDA box) and the in-model check flags mid RCA (-.032 [-.065, -.007]). Steps, the gate itself unchanged:
1. Look at the 3 PDA images and the worst mid RCA cases: mask vs expert mask vs v4 output; is the segment missing, merged
   into a neighbour (dist RCA / PL), too small for `min_pixels`, or cut by the catheter filter?
2. Fixes, smallest first, each scored on validation only:
   a. **No-lost-crop fallback:** if the new decoder yields no box for a segment that the old decoder boxed, keep the old
      box (crops can only be added, never removed by the teacher change).
   b. Segment-specific `min_pixels` for PDA / PL (small distal branches).
   c. Retrain the decoder (`mixed_v3`) with RCA-branch weighting: up-weight PDA / PL / mid RCA pixels and add the right-side
      MHI frames of v4 at full names for 16a-16c.
3. Rerun the same gate on ARCADE val with the same CIs; pass = no target segment worse than -.02 and the 5 wins kept. Only
   then Phase 3. If nothing passes, Phase 3 runs without the decoder change (geometry / CTO cues only) and this is logged.

## Phase 3. Full arms (pre-registered, ~11 GPU-h each)

- **NEW:** warm start v19.2 e2; decoder = v4-teacher decoder (`mixed_v2` or a retrain with RCA/PDA fixed); patched catheter
  filter; retention cache with v4 soft masks; screen winners from S4/S5. Same schedule as v19 (3 epochs x 4,000, seed 21).
- **CTL:** identical recipe without the mask change (separates "retraining" from "better masks").
- Optional: unfreeze the decoder (`train_mask_decoder True`, mask weight .2) with v4 targets, only if S2 shows the frozen
  decoder is the limit.
- Prereg `prereg_v21.md` before launch: selection = gate on T1/T6/T8 (CI overlap with v19.2) + maximise the **equal-weight**
  mean (Robert 2026-12-15) of z-scored validation deltas vs v19.2 for: T2 stenosis continuous (imaged r), T3 FFR binary AUROC,
  T3 FFR continuous r, T4 iFR binary AUROC, T4 iFR continuous r, T5 CTO AUPRC, T7 calcification AUPRC; tie -> higher imaged r.
  Release rule on test: NEW beats v19.2 on >= 1 of these with paired CI > 0, and no guard-rail or binary-stenosis loss
  (CI overlap). FFR/iFR are also read on the locked 2025 test slice to add patients.

## Phase 4. Ideas after the masks (ranked later, from the Phase 1 table)

- FFR / iFR: geometry + lesion length along the centerline (QFR-style features from the mask); continuous loss on FFR value with
  censoring at .80; add iFR/FFR from 2025 temporal cohort for evaluation power.
- Stenosis continuous: ordinal / CORAL head; calibration rescale fitted on validation (ICC).
- Calcification: frames before contrast (calcium is visible pre-contrast), mask-guided crops on those frames.
- View/side conditioning of the decoder (as in v4) once the view classifier on the JEPA encoder exists (procedure/view
  classifier 2.0, tmux pvc2_*, GPU 2): inference stays one model.

## Not worth a run (reasons)

- Bolt v4 on as a third network at inference: breaks the one-model / two-pass rule; S1 is an upper bound only.
- Ensembles / distillation toward mean(v16, v17, v19): v20 tried, no transfer (RELEASE_RULE_NOT_MET).
- More head-only refits on unchanged features: R112/R113 showed nothing.

## Cost and order

Phase 0-1: ~1-2 days, no fit. Phase 2: ~1 day. Phase 3: 2 arms x ~11 GPU-h + validation (~4 h) + test read. Total about
1 week wall time if a GPU is free. Each phase updates HANDOFF.md, W&B (mhi_ai/deepcoro-segmentation, group v21), the
Notion handoff mirror and the decision tree.

## Decisions (Robert, 2026-12-15 ET)

1. Crop gate failure: fix first (Phase 2b), gate kept. 2. Equal weights. 3. FFR and iFR, binary and continuous, are release
targets. 4. 2025 data added to training with a locked patient-disjoint 2025 test slice (Phase 0b).
