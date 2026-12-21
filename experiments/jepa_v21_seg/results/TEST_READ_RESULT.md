# v21 test read: result (2026-12-16, scored 09:14-09:37 ET; read once, prereg_v21.md section 4)

Held-out curated test, 2017-2024: 3,194 studies / 2,941 patients; LAD pressure n = 76 FFR, 194 iFR. Paired patient bootstrap,
2,000 draws, seed 0. The scorer reproduces every released v19.2 test number (macro AUROC .879, imaged r .543, occluded .949 / .461,
CTO AUPRC .136 / .172). Files: `test_read_v21.json` (all metrics, CIs, paired deltas), `release_v21.json` / `release_v21.txt` (rule
read-out), figures `hw_test_release_rule`, `hw_test_locked_segments`, `hw_test_locked_pressure`.

## Decision: none of the three locked models meets the release rule (strict and lenient readings agree). v19.2 stays in production.

| Rule part | New masks (epoch 1) | Control (epoch 2) | Without 2025 (final, descriptive) |
|---|---|---|---|
| (a) one of 7 score metrics with paired CI > 0 | none | none | none |
| (b) stenosis AUROC (18 seg) paired lower bound > -.01 | -.003 (met) | -.003 (met) | -.007 (met) |
| (c) no gate loss beyond CI overlap | met | met | met |
| Releasable | **no** | **no** | **no** |

## Every target vs v19.2 (paired difference [95% CI]; v16 point in brackets for reference)

| Target | v19.2 | New masks | Control | Without 2025 |
|---|---|---|---|---|
| Stenosis AUROC, 18 seg macro (v16 .881) | .879 | .880, +.001 [-.003, +.005] | .880, +.001 [-.003, +.005] | .876, -.003 [-.007, +.002] |
| Stenosis AUROC, 17 seg macro | .879 | .882, **+.003 [+.000, +.006]** | .879, +.001 | .879, +.001 |
| Stenosis % r, imaged (v16 .543) | .543 | .545, +.002 [-.003, +.007] | .542, -.001 [-.006, +.004] | .537, **-.006 [-.011, -.002]** |
| Stenosis % ICC, imaged | .468 | .459, **-.009 [-.014, -.005]** | .460, **-.008 [-.013, -.004]** | .460, **-.008 [-.012, -.004]** |
| Stenosis % abs. error, imaged (points; lower better) | 10.99 | 11.21, **+.22 worse [+.18, +.26]** | 10.78, **-.21 better [-.25, -.17]** | 10.80, **-.19 better** |
| Distal r (dist LAD/LCx/RCA) | .470 | .461, -.009 [-.025, +.006] | .472, +.002 [-.016, +.022] | .467, -.003 |
| FFR AUROC (v16 .749) | .751 | .703, **-.048 [-.093, -.002]** | .722, -.029 [-.076, +.015] | .733, -.019 [-.063, +.024] |
| FFR r (v16 .333) | .264 | .251, -.013 [-.128, +.095] | .254, -.010 [-.112, +.096] | .300, +.036 [-.066, +.136] |
| iFR AUROC (v16 .714) | .693 | .703, +.010 [-.019, +.038] | .703, +.010 [-.016, +.035] | .699, +.006 |
| iFR r (v16 .456) | .411 | .440, +.030 [-.032, +.087] | .399, -.012 [-.073, +.048] | .408, -.002 |
| iFR ICC | .270 | .324, **+.055 [+.008, +.093]** | .263, -.007 | .309, **+.040 [+.004, +.072]** |
| CTO AUPRC macro / micro (v16 .136 / .175) | .136 / .172 | .140 / .179, +.004 / +.007 (CIs incl. 0) | .148 / .176, +.012 [-.003, +.036] / +.004 | .141 / .175, +.005 / +.004 |
| Calcification AUPRC macro / micro (v16 .123 / .189) | .121 / .179 | .119 / .178, -.003 / -.001 | .122 / .175, +.001 / -.004 | .126 / .181, +.005 / +.002 |
| Thrombus AUPRC macro / micro (gate; v16 .417 / .334) | .404 / .327 | .392 / .304, -.012 / -.023 (overlap) | .402 / .303, -.002 / -.024 (overlap) | .412 / .317, +.008 / -.010 |
| Occluded AUROC / AUPRC (gate) | .949 / .461 | .952 / .475, +.004 / +.014 | .950 / .466, +.001 / +.005 | .949 / .463 |

Bold = paired CI excludes 0. iFR ICC and stenosis absolute error are not among the 7 release-score metrics.

## Reading
- The new v4 segmentation teacher, added for 3 short epochs on top of v19.2, did not improve any release target on test. Its one
  significant change on a release target is a loss: FFR AUROC -.048 (n = 76, wide CI). Stenosis ranking is unchanged; stenosis %
  agreement (ICC, absolute error) is slightly worse.
- Retraining alone (control) moves nothing significant except stenosis % absolute error (-.21 points, better) and ICC (-.008).
- Validation had suggested an FFR r gain for the control (+.085 [+.027, +.148]); it did not replicate on test (-.010). This is
  the optimism of selecting among 6 epochs on one validation set, as the prereg warned.
- Consistent with the v22 decision (Robert, 2026-12-15): restart from the EchoJEPA encoder with crops from the new masks from
  step 0, rather than bolting the new masks onto the v19.2 chain.

## Deviations (all recorded before scoring)
- Test bags re-bound to canonical_v2 for NEW and CTL (identical eligibility; TEST_READ_PLAN.md finding 2). DESC uses the original
  canonical_v1 bags (same 3,321 studies).
- The first NEW/CTL predict attempt ran out of memory at 8 GiB; re-prepared at 16 GiB (v19's setting); aborted outputs kept.
- Section 4 also names CLIP and EchoJEPA: they have test-only predictions whose numbers are the bars in GOAL.md; they were not
  re-scored here. Against the EchoJEPA bars (point estimates only, no paired CI): CTO macro bar .139 is reached by all three
  (.140 / .148 / .141); CTO micro bar .201 by none (best .179); calcification macro bar .125 only by the without-2025 model (.126);
  calcification micro bar .203 by none (best .181).
- Not yet done: the 2025 held-out descriptive row (766 studies) and the 2026 temporal test (does not exist yet).
