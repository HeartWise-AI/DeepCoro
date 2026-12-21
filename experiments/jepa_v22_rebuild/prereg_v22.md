# v22 pre-registration: APPROVED by Robert 2026-12-16 ~10:15 ET ("Yes, labels only. 10 epochs please, but make sure you log the
# performance and validation each epoch. Go for it."); written before any v22 fit. Amendments A1-A4 below were made after
# approval and before any v22 fit, for the reasons given; they do not change the selection or release rules.

Decision (Robert, 2026-12-15): start a new lineage from the plain EchoJEPA encoder with new heads, instead of continuing the
v19.2 chain. Reason: every model v1 -> v19.2 was trained around crops placed by the old v1 masks; v21 (new v4 masks added on top
of v19.2 for 3 epochs) did not improve on v19.2 (selection 2026-12-16 02:05 ET: new-mask arm best combined score -0.27).

## 0. Encoder and leakage check (done 2026-12-16, counts only)
Encoder: the fine-tuned EchoJEPA (`frozen/echojepa/ej_ft_ep15_encoder.pt`, identical tensors to
`/media/data1/models/EchoJEPA/probes/stenosis-multihead-finetuned-ep15/best.pt`, sha256 eda40e64...; audit
`experiments/audit_20261029/checkpoint_lineage.json`). It has no mask history but already knows angiograms. Fallback: the
self-supervised-only encoder, only if the check below fails.
Check against the canonical cohort (`cohorts/canonical_v2.parquet`): of the 4,700 eligible validation and 4,642 eligible test
studies, 0 were in the encoder's supervised training (`supervised_exposed`), 0 in its supervised ancestor
(`supervisedancestor_train_exposed`), 0 in the SSL pretraining manifest (`ssl_exposed`; audit status "no exposure found" for all).
-> The fine-tuned encoder is used; the fallback is not needed.

## 1. Arm (one arm; v19.2 and the locked v21 models are references, not retrained)

| | v22 |
|---|---|
| Encoder init | ej_ft_ep15 (above) |
| Heads | all new, random init: stenosis (18 segments, binary + %), CTO, calcification, thrombus, total occlusion, LAD FFR/iFR, dominance, procedure |
| Mask decoder | v4 teacher decoder recipe, frozen body, from step 0 (retrained on the v22 encoder: amendment A1) |
| Crops | v4 masks + patched catheter filter + soft fallback (tau .15) = v21 NEW's crop planning, from step 0 |
| Mask-retention cache | `integrated_mixed_cache_v4teacher` images and v4 targets; tokens from the v22 encoder (A1) |
| Data | curated_v21 train (2017-2025), labels only |
| Distillation from v16/v19 teachers | none: labels only (Robert 2026-12-16). anchor_weight 0, lesion_distill_weight 0, pressure_distill_weight 0 |

Recipe = v21 NEW `run_config.json` except: no warm start; encoder blocks trained 6 -> 12 with layer-wise LR decay (encoder 1e-5 at
the top block, x0.8 per block), heads 3e-4 with 500-step warm-up; 10 epochs x 4,000 sampled study visits; seed 22. Estimated
~37 GPU-h on one GPU (v21 epoch ~3.7 h incl. validation). Validation after every epoch.

## 2. Validation and references
Same 2017-2024 validation set as v21 (4,647 studies / 4,052 patients after alignment), same scorer `score_v21.py`, 500 patient
bootstraps for epoch screening, 2,000 for the locked model. References on the same rows: v19.2, v21 NEW (epoch 1, locked
ad70a2d4...), v21 CTL (epoch 2, locked 3c9bb17a...). Every report includes distal LAD/LCx/RCA, D1/D2, OM1/OM2, PDA, posterolateral and
LVP per segment, LAD FFR/iFR by position, and a separate Stanford FAME 3 row (50 error-enriched cases, descriptive).

## 3. Checkpoint selection
Candidates: epochs 3-9 (the first three are expected to be under-trained; they are scored and shown, not candidates).
Gate and score exactly as prereg_v21 section 3 (gate vs v19.2: stenosis macro AUROC, occluded AUROC/AUPRC, thrombus AUPRC macro and
micro, CIs overlap or higher; score: equal-weight mean z of stenosis imaged r, FFR AUROC, FFR r, iFR AUROC, iFR r, CTO AUPRC,
calcification AUPRC; tie within .05 z -> higher imaged r). None passes -> no test read, logged as stop.
Early stop (futility, decided now): if after epoch 6 the best combined score so far is below -1.0 AND stenosis macro AUROC is more
than .02 below v19.2, stop the run and report.

## 4. Release rule
As prereg_v21 section 4, with v22 in place of NEW: releasable iff (a) at least one of the 7 score metrics improves vs v19.2 with
paired 95% CI > 0 on the 3,194-study 2017-2024 test, (b) stenosis macro AUROC paired lower bound > -.01, (c) no gate metric loses.
Test read once, next to v16, v19.2, v21 NEW and CTL, DeepCORO-CLIP and EchoJEPA. Release itself needs Robert's separate approval
(model-publishing + pacs-ai-model).

## 5. Known caveats
- A model trained from the encoder may need more than 10 epochs to match a chain that had ~19 versions of training; the futility
  rule and the per-epoch curve make that visible rather than hidden.
- All 2025 videos were in the EchoJEPA SSL set (pixels, no labels); 2025 patients are therefore not in validation (as in v21).
- FFR test n is 76 FFR + 199 iFR; a real FFR gain may not reach CI > 0.

## Answers (Robert, 2026-12-16 ~10:15 ET)
1. Labels only (no distillation from the old chain).
2. 10 epochs. Log performance and validation after every epoch.

## Amendments after approval, before any v22 fit (2026-12-16 ET)
A1. Mask decoder retrained on the v22 encoder. Measured before launch (`step3/v22_prep/crop_check/inmodel_table.md`, ARCADE val
    200, in-model, patched filter): the v4 decoder as planned was trained on Run 24 (ft_all18w_c) encoder tokens; under the EchoJEPA
    encoder its crop recall collapsed (D1 .947 -> .252, mid LAD .909 -> .550, prox LAD .973 -> .669, OM1 .747 -> .405,
    posterolateral .955 -> .809 vs the v21 NEW warm start). The plan's intent (new masks from step 0) would not hold. Fix: same v4
    soft-teacher cache (3,804 samples) with tokens recomputed by ej_ft_ep15 alone (`v22_prep/cache_ej_v4teacher`), the same decoder
    recipe trained from scratch for 30 epochs (the ARCADE-v1 decoder init was trained on Run 24 tokens and is refused by the
    trainer's lineage check), best epoch by ARCADE val distal Dice -> `v22_prep/integrated_decoder_ej_v4teacher`. Gate before
    launch: in-model crop recall of the v22 init not below the v21 NEW warm start by more than .05 on any of the groups with
    >= 50 ARCADE val supports (14 groups; '13' in commit f442cfd was a counting error) (point estimates); reported in full either way. If the gate fails: no launch; Robert decides
    (options: train the decoder jointly from step 0, or a longer decoder fit).
A2. The decoder's spatial-layer adapters (intermediate_proj) start fresh with intermediate_gate = 0 (the trainer always learns
    these two at decoder_lr 1e-4, as in v21); the old-chain values are not copied.
A3. Layer-wise LR and warm-up did not exist in the code; added to a v22 source copy (`v22_prep/src`, defaults = previous
    behaviour): `layer_decay` (0.8 per block below the top) and `warmup_steps` (500 optimizer updates, linear, ALL parameter
    groups, from the global update count so it survives resume). The plan said "heads ... with 500-step warm-up"; warm-up is
    applied to every group because the encoder would otherwise take full-rate gradients from random heads at step 0.
A4. Per-epoch logging (Robert): W&B per step and per epoch (losses, learning rates, the trainer's own validation table); after
    each epoch the full scorer (score_v21.py, 500 patient bootstraps, vs v19.2) runs automatically and a per-epoch curve and table
    are updated; Robert gets each epoch's numbers. Validation predictions are kept for every epoch.

## Crop gate result (A1), 2026-12-16 ~11:20 ET
Decoder `integrated_decoder_ej_v4teacher`: 30 epochs from scratch, best epoch 22 (0-indexed 21), ARCADE val distal Dice .442
(v4 decoder on Run 24 tokens: .459). init_v22.pt sha256 c66858fa52d1.... In-model crop recall vs v21 NEW warm start
(`results/crop_gate/v22_init_vs_v21NEW.md`): worst of the 14 gate groups prox LCx -.039 [-.076, -.013]; all others within
-.016..+.057 -> GATE PASSED. Outside the gate (n < 50): OM1 .747 -> .530 (-.217 [-.428, -.011], n=27), OM2 -.021 (n=18),
D2 +.025 (n=24), ramus +.212 (n=17). The rejected plan-as-written init (`rejected_v4decoder_vs_v21NEW.md`) lost up to -.695 (D1).

## Encoder provenance, traced to W&B (2026-12-16 ~13:10 ET, at Robert's request)
v22 encoder = `frozen/echojepa/ej_ft_ep15_encoder.pt` = the 292 encoder tensors of
`/media/data1/models/EchoJEPA/probes/stenosis-multihead-finetuned-ep15/best.pt` (sha256 eda40e64..., all tensors equal, audit
`audit_20261029/checkpoint_lineage.json`), copied into `init_v22.pt` unchanged (init_v22_check.json: encoder_equals_ej_ft_ep15 true).
- Fine-tune W&B run: https://wandb.ai/mhi_ai/echojepa-stenosis/runs/3w9j524o ("stenosis-multihead-vitl-224px-ft", started
  2026-02-22 09:53 ET, config `jdelfrate/EchoJEPA/configs/eval/vitl/stenosis_multihead_finetune.yaml`, 20 epochs planned, 16 logged).
  The checkpoint is its epoch 15: W&B epoch-15 val MAE 9.699791398696908 and val binary AUROC 0.8401348120441147 equal the values
  stored in best.pt to every digit. Recipe: ViT-L, 224 px, 16 frames, 10 views/study, 18 stenosis regression + 72 binary targets,
  partial encoder fine-tuning (encoder_lr 6.4e-6, encoder_freeze_ratio .848), train/val = multihead_train.csv / multihead_val.csv.
- That run started from the self-supervised encoder `checkpoints/cooldown/coro_large/vjepa2_vitl_224px_16f/latest.pt`
  (= NAS `EchoJEPA/encoders/echojepa-vitl-coro-cooldown-ep60`, sha256 a0303cae...: V-JEPA 2 ViT-L, 60-epoch cooldown on
  pretrain_coro_large.csv, annealed from the coro_large pretrain run), loaded with checkpoint_key target_encoder.
- Leakage: section 0 (0 of the 4,700 validation and 4,642 test studies in either training manifest).
