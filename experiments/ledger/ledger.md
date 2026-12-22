| id | parent | idea | kind | status | val | test | ci | n | why | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4 |  | curated videos, frames at peak filling | safe | go |  | 0.500 | 0.487-0.515 | 3194 | first version well above both baselines | r_icc_all_versions_v20/r_icc_summary.json |
| v6 | v4 | squared-error loss on % narrowing | safe | go |  | 0.536 | 0.525-0.546 | 3194 | last clear gain: +.036 | r_icc_all_versions_v20/r_icc_summary.json |
| v12 | v6 | FFR/iFR trained with narrowing | safe | same |  | 0.543 | 0.531-0.554 | 3194 | pressure .721, narrowing unchanged | r_icc_all_versions_v20/r_icc_summary.json |
| v13 | v6 | one model for narrowing, lesions, FFR (via v8, v9, v11) | safe | go |  | 0.547 | 0.535-0.559 | 3194 | one model does everything | v19/performance/comparison.md |
| crops | v13 | does the zoomed-in second look matter? | audit | go |  |  |  |  | without it distal r falls .465 to .318 | decision_tree.mmd, crop-pass ablation 2026-11-29 |
| v15 | v13 | post-stent and dominance outputs | safe | go |  | 0.531 | 0.519-0.543 | 3194 | new outputs, narrowing slightly lower | v19/performance/comparison.md |
| v16 | v15 | copy the average of 3 earlier models | safe | go |  | 0.543 | 0.531-0.555 | 3194 | back to the v12-v13 level | v19/performance/comparison.md |
| v17 | v16 | repair 15% missing branch labels | safe | same |  | 0.546 | 0.535-0.558 | 3194 | no clear change | v19/performance/comparison.md |
| v18 | v17 | left/right-aware attention | safe | stop |  |  |  |  | validation not above v17, never tested | decision_tree.mmd I26-I27 |
| v19.2 | v16 | 100% occluded output | safe | go | 0.537 | 0.543 | 0.531-0.554 | 3194 | occlusion AUPRC .384 to .461; in production | v19/performance/comparison.md |
| v20 | v19.2 | copy the average of v16, v17, v19 | safe | same |  | 0.543 | 0.531-0.554 | 3194 | identical r | v20_prep/release_rule_v20.json |
| v21 masks | v19.2 | new segmentation teacher | safe | stop |  | 0.545 | 0.533-0.556 | 3194 | r +.002 n.s., FFR AUROC -.048 | jepa_v21_seg/results/test_read_v21.json |
| v21 control | v19.2 | same training, old masks | safe | stop |  | 0.542 | 0.531-0.554 | 3194 | r -.001 n.s. | jepa_v21_seg/results/test_read_v21.json |
| readers | v19.2 | how well do cardiologists agree with the report? | audit | run |  |  |  |  |  | Labelbox export 2026-12-22: 34 of 2,000 planned reads |
| v22 | v19.2 | rebuild from EchoJEPA with fresh heads | wild | same | 0.486 |  |  |  | stopped after 4 epochs, continued as v23 | epoch_scores/V22_e3.json |
| v23 | v22 | rebuild, 9 full passes over the data | wild | run | 0.502 |  |  |  |  | epoch_scores/V23_e4.json (epoch 5 of 9) |
| v24 | v23 | new masks and decoder | safe | plan |  |  |  |  |  |  |
| v25 | v23 | videos chosen by the new view classifier | safe | plan |  |  |  |  |  |  |
| control | v23 | same training, nothing new | safe | plan |  |  |  |  |  |  |
