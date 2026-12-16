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
