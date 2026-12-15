# Goal: hill-climb DeepCORO-JEPA from v19.2 with better segmentation (v21 campaign)

Written 2026-12-15 (ET) at Robert's request ("commit a plan and goal ... to hill climb [the production model] ... FFR, CTO,
calcification, stenosis, both binary and continuous"). Nothing launched. Plan: `PLAN.md`.

## The model we start from (facts, read 2026-12-15 from the NAS dossiers)

- **Deployed: v19.2**, PACS-AI container 2.2.0 (live since 2026-11-22). HF `heartwise/DeepCORO_JEPA` tag `v19.2`
  (6e192ebd), weights sha256 8af2e27a...7eed, dossier `/media/data1/models/DeepCORO_JEPA/v19/`, code `code_v19/`.
- **v16 was released (NAS/HF tag v16.1) but never deployed**; PACS-AI went v15 (2.1.0) -> v19.2 (2.2.0).
- Lineage: EchoJEPA ViT-L fine-tuned on angiography -> v8 ... v14 -> v15 -> **v16** (warm start v15 e1; 3 epochs x 4,000
  sampled studies; distillation from v12/v13/v15 for stenosis, pressure, lesions; seed 16) -> **v19** (warm start v16 e2;
  3 epochs x 4,000; seed 19; adds per-segment "occluded" head, % head trained on < 99% only, CTO <= occluded hinge; epoch 2
  selected; released by PI override, rule not met).
- Data: cohort curated_v16, MHI 2017-2024 cath reports; train 34,146 studies / 19,463 patients; val 4,647 / 4,052;
  test 3,194 studies / 2,941 patients (read once per locked model). Labels from report text: % stenosis per segment (18),
  calcification, thrombus, CTO, occluded (>= 99%), FFR <= .80 / iFR <= .89 on prox/mid LAD (continuous value also used by the
  pressure head), dominance (model-derived).
- Hardware/recipe: 1 GPU 48 GB, ~10.6 h per 3-epoch run, 6 top encoder blocks at lr 2.5e-6, heads 1e-4.

## How the segmentation mask enters the model (code_v19/deepcoro_model/integrated_model.py)

1. **Pass 1:** up to 12 left/right contrast runs, 16 frames around peak opacification, 224 px, through the shared EchoJEPA
   encoder. A `TokenMaskDecoder` (multilayer v2: taps of blocks 5/11/17 + final tokens) predicts a **26-class SYNTAX mask**
   per frame. The masks are the model's own; no external segmentation model runs at inference.
2. The mask is used three ways:
   - **Pooling bias:** each segment's attention over pass-1 tokens adds `mask_w[g] * log(mask fraction)`.
   - **Crops:** `_tracked_boxes` turns each segment's mask into a tracked box (with a straight-line "catheter" filter) and
     cuts up to 4 crops per segment at 320 px from the native 512 px frames -> **pass 2** through the same encoder ->
     per-segment bag attention (wrong-side runs masked out).
   - **Scalars:** the occluded head reads own-mask mass and SYNTAX-parent mass; the pressure head reads the 6 left
     segment vectors (LM, prox/mid/dist LAD, D1, D2); mask-geometry features exist (`physiology_mask_geometry`) but are
     off (`geometry_dim 0`).
3. **Where the decoder learned:** `integrated_decoder_mixed_v1` = ARCADE 1,000 expert masks + MHI pilot 868 studies x 3
   frames with soft targets from the **production ARCADE segmentation ensemble `frozen/v1`** (FPN + DeepLabV3+ + PAN,
   ARCADE-only). Since v15 the decoder is **frozen** (`train_mask_decoder False`); a mask-retention loss (weight .2, every 4
   steps) keeps the encoder compatible. So v16 and v19.2 see vessels through frozen/v1's eyes (test macro Dice .583).
4. The new research seg model **v4** (`/media/data1/models/DeepCoro_Segmentation/v4_mitb2_cond_mhiN_20261214`, view + side
   conditioned MiT-B2 U-Net, ARCADE + 2,062 MHI NB3 frames) reaches test macro Dice .661 (+.078 [.063, .094] vs frozen/v1;
   D1 +.106, D2 +.304, OM +.108, PDA +.107). It is a candidate **teacher** for the JEPA decoder, not a module to bolt on
   (constraint: at most 2 encoder passes, one model).

## Targets (held-out test, 3,194 studies; patient bootstrap 2,000; paired vs v19.2)

| # | Target | Metric | v19.2 now | Bar / goal |
|---|---|---|---|---|
| T1 | Stenosis, binary (>= 70%, LM >= 50%), 18 seg | macro AUROC | .879 | non-inferior: paired lower CI > -.01 |
| T2 | Stenosis, continuous, 17 seg, imaged | mean Pearson r / ICC(A,1) / MAE (pp) | r .543 imaged (.519 all), ICC .440, MAE to be measured | r +.010 with CI > 0; each segment > .5 is the long-term goal |
| T3 | FFR, binary (<= .80) and continuous (measured value), prox/mid LAD | AUROC; Pearson r, MAE, ICC | binary: pressure AUROC .705 [.634, .771] (FFR+iFR pooled; v16 .723); continuous: measured in Phase 0 | **release target, both** (Robert 2026-12-15): binary >= .75 long-term, minimum CI overlap v16 and point >= v19.2; continuous r +CI > 0 vs v19.2 |
| T4 | iFR, binary (<= .89) and continuous, prox/mid LAD (reported separately from FFR) | AUROC; Pearson r, MAE, ICC | measured in Phase 0 | **release target, both** (Robert 2026-12-15), same rule as T3 |
| T5 | CTO, 18 seg | AUPRC macro / micro | .136 / .172 | bar .139 / .201 (EchoJEPA B probe) |
| T6 | Occluded (>= 99%), epicardial | AUROC / AUPRC | .949 / .461 | kept (CI overlap) |
| T7 | Calcification, 18 seg | AUPRC macro / micro | .121 / .179 | bar .125 / .203 (EchoJEPA A) |
| T8 | Guard rails | thrombus AUPRC .404 / .327, dominance .946, post-PCI .819, occlusion display | | no loss beyond CI overlap |

Distal/branch slice for T2 (where the better masks should help): dist LAD, dist LCx, PDA, PL, D1, D2, OM1, OM2.

## Decisions (Robert, 2026-12-15 ET)

1. v4-teacher crop gate failure (PDA, mid RCA): **fix first, keep the gate** (no overrule). Fix in PLAN.md Phase 2b.
2. Selection score: **equal weights** across the improvement targets.
3. FFR and iFR: **binary and continuous are both release targets** (T3, T4).
4. **Add 2025 MHI studies to training** (cohort v21; PLAN.md Phase 0b). Most usable new-patient 2025 studies are the locked
   temporal test (4,110 studies); Robert chose (2026-12-15 ET) to put **all 2025 in train/val** and lock **2026** as the new
   temporal test (`temporal_test_2026_v1`, built when the 2026 videos arrive).

## Constraints (unchanged, Robert)

One model, at most 2 encoder passes per study, no ensembles at inference. Pre-register before every fit; select on
validation; test read once per locked model. Thresholds and display mappings fitted on validation only. Compare every
result with CLIP, EchoJEPA, v16, v19.2 (and v4/v6/v12-v20 where computed). Times in ET. Release only through
`model-publishing` + `pacs-ai-model`.

## Noise ceiling (known)

Report labels agree with independent readers at r ~ .5 on weak segments (HANDOFF 8.4), so T2 "> .5 on every segment" may
be label-limited. FFR test n is 270: a +.03 AUROC change is inside the CI; expect that T3 cannot be proven on this test set
alone (2025 temporal test cohort `cohorts/temporal_test_2025_v1` adds patients).

## Stepwise plan (do in order; each step ends with "done when" and is logged in HANDOFF.md before the next)

Detail and rationale per step: `PLAN.md`. GPU steps: `nvidia-smi` first, tmux + log, never a duplicate. Times in ET.

| Step | What | Done when | Cost | Status |
|---|---|---|---|---|
| 1 | **Scorer.** Write `score_v21.py`: all targets T1-T8 incl. FFR and iFR binary + continuous (r, MAE, ICC) and stenosis MAE; patient bootstrap 2,000; paired deltas; same rows for every model | Reproduces v19.2's released test numbers within .002 (from saved predictions, no new test read) | CPU, ~half day | todo |
| 2 | **Baselines on validation.** Score CLIP, EchoJEPA A/B, v16, v19.2 (v20 extra row) on validation with the scorer; add the missing continuous FFR / iFR and stenosis MAE numbers | Baseline table in `results/baselines_val.md`; T3/T4 continuous bars filled in this file | ~2 GPU-h | todo |
| 3 | **Cohort curated_v21 (2025 into training).** All 2025 studies (6,426) by patient: returning patients keep their split, new patients to train/val; versioned files; retire `temporal_test_2025_v1` as test (note in its LOCK/READ_LOG); Notion Original Datasets entry | Files + sha256 written, counts by year and label checked, Notion entry live; never built from the merged parquet's `Split` column | CPU, ~1 day | todo |
| 4 | **Lock temporal_test_2026_v1.** Build from 2026 videos + reports, patient-disjoint from curated_v21, lock with hash before any v21 fit reads anything | LOCK.json written | waits for 2026 videos | blocked (videos) |
| 5 | **Diagnose.** v19.2 mask Dice (own decoder vs v4 vs frozen/v1) per segment; crop coverage on MHI by segment / side / view; error slices by crop present; FFR/iFR error by LAD crops; CTO misses by distal fill | One "where is the error" table; plan reranked if crops are already present on > 90% | ~1 day | todo |
| 6 | **Fix PDA / mid RCA crops, regate.** Inspect ARCADE val 4 / 13 / 99 and worst mid RCA; try (a) no-lost-crop fallback, (b) PDA/PL min_pixels, (c) decoder retrain `mixed_v3` with RCA-branch weighting; same pre-declared gate | Gate PASS (no target segment < -.02, 5 wins kept), or logged FAIL -> step 9 runs without the decoder change | ~0.5-1 GPU-day | todo |
| 7 | **Cheap screens (validation, frozen v19.2).** S1 v4-mask crops, zero training (descriptive); S2 decoder swap; S3 head-only v4 vs v19.2 crops (matched); S4 mask geometry into FFR/iFR and % heads; S5 distal-fill cue for CTO | Each screen: go / same / stop with validation CI vs its matched control | ~3-5 GPU-h | todo |
| 8 | **Pre-register v21** (`prereg_v21.md`): arms NEW (v19.2 e2 warm start + fixed v4-teacher decoder + screen winners, curated_v21) and CTL (same, no mask change); selection gate T1/T6/T8 + equal-weight score (stenosis r, FFR AUROC, FFR r, iFR AUROC, iFR r, CTO AUPRC, calcification AUPRC); release rule | File dated and approved by Robert before launch | - | todo |
| 9 | **Train** NEW and CTL (3 epochs x 4,000 studies, seed 21, W&B group v21) + descriptive v19.2-recipe-on-curated_v21 run | All epochs saved, validation scored, sentinel lines in logs | ~3 x 11 GPU-h | todo |
| 10 | **Select on validation, lock.** Apply the rule as written; selection evidence + checkpoint sha256 | Locked checkpoint | ~4 GPU-h | todo |
| 11 | **Test once.** Locked NEW, CTL, v16, v19.2, CLIP, EchoJEPA on the 2017-2024 test (3,194); later on temporal_test_2026_v1 | Release rule read out (met / not met) with every target, incl. losses | ~2 GPU-h | todo |
| 12 | **Decide and log.** go / same / stop; HANDOFF, Notion handoff, decision tree, W&B; if met -> model-publishing + pacs-ai-model (separate approval) | Robert's release decision recorded | - | todo |

Stop and ask Robert when: a gate fails and the only way on is to change it; a target looks label-limited; new labels or
reader time are needed; two targets trade off.
