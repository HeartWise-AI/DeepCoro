# Test sample read, 2026-12-25 (written before any v23 or v24 test prediction exists)
Asked by Robert 2026-12-25 ("run maybe test sets for all 3 on like 1,000 sampled examples of the test, and including 2025 with some or a lot of abnormalities").
- **Sample, 1,000 studies, fixed seed 20261225, one study per patient.** 500 from the 2017-2024 curated test set and 500 from the 2025 patients held out of training. Each half: 100 studies with no segment at 70% or more (left main 50%), 200 with 1-2, 200 with 3 or more. On purpose enriched for disease, so values are not comparable with full test or validation values.
- **Excluded:** every reader-study patient (reader numbers stay blind to other models). The remaining 2017-2024 test studies stay unread for v23, v24 and later models; the final read leaves out patients sampled here.
- **Models:** production v19.2 (saved predictions), v23 epoch 3 (its selected epoch), v24 epoch 1 (selected so far: epochs 1 and 2 tie within .05, earlier wins). v24 is still training.
- **Read-out:** paired differences from v19.2, patient bootstrap 2,000, 95% CI, for 2017-2024, 2025 and per segment. Lesion values need 10 or more positives; FFR and iFR rest on few cases.
- **Use:** descriptive. It does not choose an epoch, change v24, or decide a release.
- **2025 caveat:** these 2025 videos (no labels) were in EchoJEPA's self-supervised pretraining, for all three models alike. They were already read once for v19.2 and v21.
- **Tool check first:** 20 validation studies per model must match the saved validation predictions (max difference < .01).
