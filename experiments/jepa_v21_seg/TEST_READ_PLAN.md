# v21 test read: plan (prepared 2026-12-16 ET; NOT run; needs Robert's go)

Pre-registered (prereg_v21 section 4): one read of the 3,194-study 2017-2024 curated test for the locked models,
next to v16, v19.2, DeepCORO-CLIP and EchoJEPA (existing test predictions; not re-run).

Locked inputs (results/selection_evidence_v21.json):
- NEW epoch_00.pt sha256 ad70a2d4e70947a9aafa1483bf47a455062de511be7a4978bf20cde1e8470f53 (crop planning: patched filter + soft fallback .15)
- CTL epoch_01.pt sha256 3c9bb17ad99784cc9da7d56d24cdf82bafbf5178762b3a265eaf19f3dbdd8572 (deployed crop planning)
- DESC: locked by the same rule when its last validation is scored (descriptive row only)

Steps per model (template: step3/integrated_v19_curated_test_eval_v1/{predict,finish}.sh):
1. Protocol copy from integrated_final_eval_protocol_v19_v19_curated with producer_run = the v21 run, frame_sampling peak_s2,
   NEW only: patched_filter=True, soft_fallback_tau=.15 (must equal the run_config; checked before predict).
2. validation_selection.json = the lock above (sha re-checked by the guard).
3. predict (frozen entrypoint, resumable, ~1.5 h/model on a free GPU) -> predictions/test_predictions.parquet.
4. lesion extraction (lesions_v1 pattern) -> v21_{arm}_lesion_eval_v1/test_predictions.parquet.
5. Register test paths in score_v21.py REGISTRY; score once:
   python score_v21.py --split test --test-ok --boot 2000 --out results/test_v21.json v19 NEW_lock CTL_lock v16 ...
6. Release rule (section 4) applied as written; all targets reported incl. losses; per-segment + pressure + Stanford rows; 2025
   held-out patients descriptive row.
Before step 3: smoke-run the protocol on 20 validation studies and check predictions equal the run's own validation output.

## Findings while preparing (2026-12-16 ~03:00 ET; nothing run on test)
1. The frozen v19 entrypoint (integrated_final_eval_protocol_v19_v19_curated/source/infer_integrated_frozen_bags.py) loads the
   producer's own source but never sets the v21 crop settings, and the v21 model code defaults to patched_filter=True,
   soft_fallback_tau=None. Used as-is it would run NEW without its soft fallback and CTL/DESC with the patched filter.
   Fix: a v21 protocol copy whose entrypoint sets, after load_model, model.patched_filter / soft_fallback_tau from the
   producer run_config (NEW True/.15; CTL and DESC False/None). The validation predictions came from the training script,
   which set them this way (train_integrated_resumable.py:318-319).
2. prepare() requires the test bags' canonical cohort sha to equal the run's. Test bags: canonical_v1 (dae79cfa...); v21 runs:
   canonical_v2 (c868a56c...). Checked: on the 3,321 test-bag studies, eligible_corrected_test is identical in v1 and v2
   (3,194 eligible, 0 changed, 0 missing); v2 only adds 2025 rows. A re-bound copy of the bags (same studies, same videos,
   canonical sha = v2) is therefore a bookkeeping change; record it as a deviation.
3. The entrypoint's smoke mode only accepts 3-4 TRAIN engineering bags; the 20-validation-study equivalence check needs a small
   val-mode switch in the v21 copy (predict on val bags, compare to epoch_0N_val/val_predictions.parquet).
Stanford FAME inference already used the correct settings per model (patched/tau via code_v21new env, parity 0.0 vs code_v19).

## Done 2026-12-16 ~03:30 ET (validation only)
- v21 entrypoint copy: step3/integrated_final_eval_protocol_v21/source/infer_integrated_frozen_bags.py (diff in test_read_prep/).
- Equivalence check on the first 20 validation studies, locked checkpoints, settings from run_config: CTL epoch_01
  (patched False, tau None) and NEW epoch_00 (patched True, tau .15) both reproduce their validation predictions exactly
  (max abs difference 0.0 for every segment's % and probability). Remaining before the read: prepare/lock with the v2-rebound
  test bags, then predict (~1.5 h/model) and lesion extraction.
