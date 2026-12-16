# v21 pre-registration (APPROVED by Robert Avram 2026-12-15 00:00 ET: "Gooo", in reply to the request to approve this draft; written 2026-12-15 before any v21 fit)

Approved (see title). No change to the text below after approval. Screens S2 (decoder swap, validation) and the crop diagnostic
are still running when this draft is written; the arms below do not depend on their numbers except where marked [S2].

## 1. Arms (one change between NEW and CTL: the masks)

| Arm | Warm start | Mask decoder | Crop planning | Mask-retention cache | Data |
|---|---|---|---|---|---|
| **NEW** | v19 e2 (= deployed v19.2, sha c26894ec...) | body = `integrated_decoder_mixed_v2` (v4 teacher), frozen as in v19 | patched catheter filter + F1 soft fallback (tau .15) | `integrated_mixed_cache_v4teacher` | curated_v21 (2017-2025) |
| **CTL** | v19 e2 | v19's own (= mixed_v1), frozen | deployed (original filter, no fallback) | `integrated_mixed_cache_metadata_v2` (as v19) | curated_v21 |
| DESC (descriptive only) | v19 e2 | v19's own | deployed | as v19 | curated_v16 (no 2025) |

Recipe identical for all arms = v19's `run_config.json` (3 epochs x 4,000 sampled study visits, 6 encoder blocks at 2.5e-6, heads
1e-4, occluded head and losses as v19, pressure / lesion distillation weights as v19; teacher columns are NaN on 2025 rows so
those rows get no distillation term), seed 21, same sampling plan generator; code = `step3/v21_prep/src`. ~11 GPU-h per arm.
DESC separates "what 2025 adds" (CTL vs DESC) from "what the masks add" (NEW vs CTL). Only NEW can be released.

## 2. Validation cohort and references
Validation = curated_v21 val (2017-2024 val unchanged + 2025 val patients). v19.2 is run once on the 2025 val studies (no
training) so that every comparison is on the same rows. Scorer `score_v21.py` (2,000 patient bootstraps, seed 0; continuous FFR /
iFR on values in [.40, 1.00]).

## 3. Checkpoint selection (NEW; CTL and DESC use the same rule for their own epoch)
Candidates: epochs 0, 1, 2. **Gate** (all required, vs v19.2 on validation): stenosis macro AUROC (T1), occluded AUROC and
AUPRC (T6), thrombus AUPRC macro and micro (T8): per-model 95% CIs overlap or higher. **Score** among passing epochs: equal-weight
mean (Robert 2026-12-15) of z = paired delta vs v19.2 / bootstrap SD of the delta, for: stenosis % imaged r (T2), FFR AUROC,
FFR r (T3), iFR AUROC, iFR r (T4), CTO AUPRC (mean of macro and micro, T5), calcification AUPRC (mean of macro and micro, T7).
Tie (within .05 z) -> higher imaged r. None passes -> no test read; logged as stop.

## 4. Release rule (test, read once for the locked NEW, CTL, DESC, v16, v19.2, CLIP, EchoJEPA on the 3,194-study 2017-2024 test)
NEW is releasable iff (a) at least one of the 7 score metrics improves vs v19.2 with paired 95% CI > 0, (b) T1 paired lower
bound > -.01, and (c) no gate metric loses beyond per-model CI overlap. All targets reported, including losses. The 2026
temporal test (`temporal_test_2026_v1`, locked before any v21 fit reads it) is read once when it exists; it confirms, it does not
re-select. Release itself goes through model-publishing + pacs-ai-model with Robert's separate approval.

## 5. Known caveats
- ARCADE val served diagnosis and gate for the F1 fix (optimistic); ARCADE test agreed (descriptive).
- FFR test n is 76 FFR + 199 iFR: a real FFR gain may not reach CI > 0 on this test.
- 2025 videos were in the EchoJEPA SSL pretraining set (pixels, no labels) as was all earlier data.

## Deviation recorded 2026-12-15 00:23 ET (after approval, before any v21 result exists)
Section 2 said validation = 2017-2024 val + 2025 val patients. The cohort builder could not put the 2025 val patients in the
validation file: the canonical cohort policy (load_canonical_cohort) refuses validation studies that were in the EchoJEPA SSL
pretraining set, and all 2025 videos were. They are held out of training and validation in
curated_v21/val_2025_heldout_studies.parquet (766 studies / 708 patients). Consequence: checkpoint selection runs on the
2017-2024 validation set exactly as before (byte-identical to curated_v16 val); the 2025 held-out patients are scored once per
locked model as a descriptive row. Decision rule unchanged. Robert to confirm or amend.

## Amendment 2026-12-15 17:18 ET (Robert, before any test read; descriptive only, selection and release rules unchanged)
Robert: "Please always validate on the Stanford FFR/FAME data as well separately." Every locked v21 model, v19.2 and v16 are also
scored on the Stanford FAME 3 cases available locally (50 cases, /media/data1/datasets/external_validations/DeepCoro/
Stanford_FAME3_review50_2026-12-05). Those 50 are enriched on ensemble errors: report FFR predictions, r and absolute error
against measured FFR and the abnormal call, all labelled descriptive and error-enriched. No role in selection or release. The full
~680-FFR set needs Jimmy Zheng's data.
