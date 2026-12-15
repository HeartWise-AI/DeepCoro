# Plan: v21 hill climb (start v19.2, lever = better masks, then mask-derived geometry)

Status 2026-12-15: written, nothing launched. Each phase ends with a decision; a phase that fails stops that line and is
logged (go / same / stop) in HANDOFF.md and the decision tree. GPU estimates assume one 48 GB card.

## Phase 0. Baselines on one scorer (CPU + ~2 GPU-h, no training)

1. One scorer `score_v21.py` for all targets (T1-T8 in GOAL.md), same test rows for every model, patient bootstrap,
   paired deltas. Rows: CLIP, EchoJEPA A/B, v16, v19.2 (+ v20 as an extra row).
2. Add what is missing today: **continuous FFR and iFR** (r, MAE, ICC vs the measured value; prox/mid LAD) and
   **stenosis MAE** in percentage points. Validation first; the test columns are computed once per locked model, never
   for choosing.
3. Reproduce v19.2's released numbers within .002 before trusting the scorer.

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

Known blocker (2026-12-14, `step3/v4teacher_prep/gate`): the pre-declared crop gate for S2 **fails on PDA** (-.037 [-.092,
+.009], 3 val images without a PDA box); in-model check also flags mid RCA -.032. **Robert decides**: keep the gate (fix
PDA/RCA first, e.g. side-aware fill-in for RCA branches, then regate) or overrule it in writing.

## Phase 3. Full arms (pre-registered, ~11 GPU-h each)

- **NEW:** warm start v19.2 e2; decoder = v4-teacher decoder (`mixed_v2` or a retrain with RCA/PDA fixed); patched catheter
  filter; retention cache with v4 soft masks; screen winners from S4/S5. Same schedule as v19 (3 epochs x 4,000, seed 21).
- **CTL:** identical recipe without the mask change (separates "retraining" from "better masks").
- Optional: unfreeze the decoder (`train_mask_decoder True`, mask weight .2) with v4 targets, only if S2 shows the frozen
  decoder is the limit.
- Prereg `prereg_v21.md` before launch: selection = gate on T1/T6/T8 (CI overlap with v19.2) + maximise a score of T2
  imaged r, T3 pressure AUROC, T5 CTO AUPRC, T7 calcification AUPRC (equal weights on z-scored validation deltas); tie ->
  higher imaged r. Release rule on test: NEW beats v19.2 on >= 1 of T2/T3/T5/T7 with paired CI > 0, no guard-rail loss.

## Phase 4. Ideas after the masks (ranked later, from the Phase 1 table)

- FFR: geometry + lesion length along the centerline (QFR-style features from the mask); continuous loss on FFR value with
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

## Decisions needed from Robert

1. v4-teacher crop gate failure on PDA / mid RCA: keep the gate (fix first) or overrule.
2. Weights of the four improvement targets in the selection score (default: equal).
3. Whether T4 (continuous FFR) becomes a release target once Phase 0 gives the v19.2 number.
