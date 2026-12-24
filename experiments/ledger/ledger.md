| id | parent | idea | kind | status | val | test | ci | n | diff | why | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4 |  | curated videos, frames at peak filling | safe | go |  | 0.500 | 0.487-0.515 | 3194 | -0.042 [-0.052, -0.032] | first version well above both baselines | versions_vs_v19.json |
| v6 | v4 | squared-error loss on % narrowing | safe | go |  | 0.536 | 0.525-0.547 | 3194 | -0.007 [-0.014, 0.001] | last clear gain in r: +.036 | versions_vs_v19.json |
| v12 | v6 | FFR/iFR trained with narrowing | safe | same |  | 0.543 | 0.531-0.554 | 3194 | -0.000 [-0.007, 0.007] | pressure .721, narrowing unchanged | versions_vs_v19.json |
| v13 | v6 | one model for narrowing, lesions, FFR (via v8, v9, v11) | safe | go |  | 0.547 | 0.535-0.559 | 3194 | 0.004 [-0.002, 0.010] | one model does everything | versions_vs_v19.json |
| crops | v13 | does the zoomed-in second look matter? | audit | go |  |  |  |  |  | without it distal r falls .465 to .318 | /volume/DeepCoro/experiments/decision_tree/decision_tree.mmd crop-pass ablation 2026-11-29 |
| v15 | v13 | post-stent and dominance outputs | safe | go |  | 0.531 | 0.519-0.543 | 3194 | -0.012 [-0.017, -0.006] | new outputs, narrowing slightly lower | versions_vs_v19.json |
| v16 | v15 | copy the average of 3 earlier models | safe | go |  | 0.543 | 0.532-0.554 | 3194 | 0.000 [-0.004, 0.005] | back to the v12-v13 level | versions_vs_v19.json |
| v17 | v16 | repair 15% missing branch labels | safe | same |  | 0.546 | 0.535-0.558 | 3194 | 0.004 [-0.003, 0.011] | no clear change | versions_vs_v19.json |
| v18 | v17 | left/right-aware attention | safe | stop |  |  |  |  |  | validation not above v17, never tested | /volume/DeepCoro/experiments/decision_tree/decision_tree.mmd I26-I27 |
| v19.2 | v16 | 100% occluded output | safe | go | 0.537 | 0.543 | 0.531-0.554 | 3194 |  | occlusion AUPRC .384 to .461; in production | versions_vs_v19.json |
| v20 | v19.2 | copy the average of v16, v17, v19 | safe | same |  | 0.543 | 0.531-0.554 | 3194 | -0.000 [-0.004, 0.004] | identical r | versions_vs_v19.json |
| v21 masks | v19.2 | new segmentation teacher | safe | stop |  | 0.545 | 0.533-0.556 | 3194 | 0.002 [-0.003, 0.007] | r +.002 n.s., FFR AUROC -.048 | ../jepa_v21_seg/results/test_read_v21.json |
| v21 control | v19.2 | same training, old masks | safe | stop |  | 0.542 | 0.531-0.554 | 3194 | -0.001 [-0.005, 0.004] | r -.001 n.s. | ../jepa_v21_seg/results/test_read_v21.json |
| readers | v19.2 | how well do cardiologists agree with the report? | audit | run |  |  |  |  |  |  | /volume/DeepCoro/experiments/step3/reader_study_v1/README.md 34 of 2,000 reads on 2026-12-22 |
| v22 | v19.2 | rebuild from EchoJEPA with fresh heads | wild | same | 0.486 |  |  |  | -0.051 [-0.059, -0.044] | stopped after 4 epochs, continued as v23 | ../jepa_v22_rebuild/results/epoch_scores/V22_e3.json |
| v23 | v22 | rebuild, 9 full passes over the data | wild | stop | 0.502 |  |  |  | -0.035 [-0.044, -0.027] | stopped by Robert in epoch 8 of 9: behind production at every epoch, score falling since epoch 3 (-1.29) | ../jepa_v22_rebuild/results/epoch_scores/V23_e6.json (epoch 7 of 9) |
| v24 | v23 | new masks and decoder | safe | plan |  |  |  |  |  | off hold (Robert, 2026-12-22 evening): starts from v23's selected epoch once v23 ends and a GPU has room; its control follows |  |
| v25 | v23 | videos chosen by the new view classifier | safe | plan |  |  |  |  |  |  |  |
| control | v23 | same training, nothing new | safe | plan |  |  |  |  |  |  |  |
| v19.2+network-masks | v19.2 | segmentation network places the crops, no training | audit | stop | 0.534 |  |  |  | -0.003 [-0.009, 0.003] | branches -0.009 [-0.021, 0.003]; iFR value and occlusion worse; no training, so a gain after training is not ruled out | ../jepa_v24_decoder/direct_masks/result.json |
