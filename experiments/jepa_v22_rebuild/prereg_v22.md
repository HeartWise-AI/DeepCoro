# v22 pre-registration: DRAFT for Robert's approval (written 2026-12-16 ET, before any v22 fit; not approved)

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
| Mask decoder | v4 teacher decoder (`integrated_decoder_mixed_v2`), frozen, from step 0 |
| Crops | v4 masks + patched catheter filter + soft fallback (tau .15) = v21 NEW's crop planning, from step 0 |
| Mask-retention cache | `integrated_mixed_cache_v4teacher` |
| Data | curated_v21 train (2017-2025), labels only |
| Distillation from v16/v19 teachers | none (a clean restart: no targets produced by the old-mask chain) [Robert to confirm] |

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

## Open questions for Robert
1. No distillation from the old teachers (clean restart), or keep v19's pressure/lesion distillation to help the sparse heads?
2. 10 epochs (~37 GPU-h, ~2 days on one shared GPU) acceptable, or a shorter 6-epoch first look?
