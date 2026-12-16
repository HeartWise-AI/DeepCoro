# DeepCORO-JEPA lineage: headline metrics on validation

Same 4,647 studies / 4,052 patients for every version; checkpoint = the epoch that fed the next version. Stenosis: 17 segments (LVP out), ≥70% (left main ≥50%); r on imaged segments; distal r = mean of distal LAD, LCx, RCA. Lesions: AUROC macro over segments with ≥10 positives, micro pooled. FFR/iFR: LAD, r on .40–1.00. '–' = head did not exist yet. Bootstrap 500 by patient; bold = paired 95% CI vs v19.2 excludes 0.

| Version | Stenosis macro AUROC | Stenosis micro AUROC | Stenosis r (17 seg) | Distal r (LAD/LCx/RCA) | CTO macro AUROC | CTO micro AUROC | Thrombus macro AUROC | Thrombus micro AUROC | Calcif. macro AUROC | Calcif. micro AUROC | FFR AUROC | FFR r | iFR AUROC | iFR r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3 | **0.855** | **0.885** | **0.457** | **0.443** | – | – | – | – | – | – | – | – | – | – |
| v4 | 0.864 | **0.892** | **0.489** | **0.454** | – | – | – | – | – | – | – | – | – | – |
| v6 | **0.871** | 0.897 | 0.534 | 0.502 | – | – | – | – | – | – | – | – | – | – |
| v8 | **0.872** | **0.900** | 0.539 | 0.510 | – | – | – | – | – | – | – | – | – | – |
| v9 | **0.874** | **0.900** | 0.541 | 0.507 | – | – | – | – | – | – | – | – | – | – |
| v11 | **0.873** | 0.898 | 0.541 | 0.512 | 0.845 | 0.902 | 0.898 | 0.888 | 0.867 | 0.901 | – | – | – | – |
| v13 | 0.868 | 0.896 | 0.535 | 0.502 | 0.841 | 0.908 | 0.907 | 0.898 | 0.869 | 0.902 | 0.707 | 0.376 | 0.759 | **0.411** |
| v14 | **0.860** | **0.892** | **0.526** | **0.489** | 0.846 | 0.906 | **0.923** | **0.915** | 0.866 | 0.900 | 0.781 | **0.285** | 0.763 | **0.385** |
| v15 | 0.865 | 0.896 | **0.527** | 0.497 | **0.850** | **0.909** | 0.913 | 0.898 | 0.867 | 0.902 | 0.766 | 0.489 | 0.742 | **0.430** |
| v16 | 0.866 | 0.896 | 0.537 | 0.505 | **0.851** | **0.912** | 0.917 | 0.909 | **0.871** | **0.905** | 0.770 | 0.495 | 0.761 | 0.458 |
| v19.2 | 0.866 | 0.896 | 0.537 | 0.507 | 0.833 | 0.903 | 0.908 | 0.900 | 0.864 | 0.900 | 0.757 | 0.468 | 0.774 | 0.502 |
| v21 control e2 | 0.866 | **0.894** | **0.532** | 0.498 | 0.836 | 0.900 | 0.910 | 0.904 | 0.867 | 0.902 | 0.771 | **0.553** | 0.765 | 0.490 |
| v21 new e2 | 0.866 | **0.895** | **0.530** | **0.483** | 0.838 | 0.901 | 0.906 | 0.900 | 0.871 | 0.904 | 0.776 | 0.492 | 0.765 | 0.462 |
| v21 control final | **0.862** | **0.892** | **0.528** | 0.501 | 0.828 | 0.898 | 0.910 | 0.905 | **0.854** | **0.895** | 0.760 | 0.498 | 0.767 | 0.470 |
| v21 new final | 0.864 | **0.893** | **0.529** | 0.494 | 0.831 | 0.899 | 0.904 | 0.902 | 0.859 | **0.897** | 0.750 | 0.412 | 0.767 | 0.469 |
| v21 no-2025 e2 | **0.862** | **0.890** | **0.527** | **0.493** | 0.835 | **0.893** | **0.920** | **0.910** | 0.870 | 0.900 | 0.761 | **0.544** | 0.765 | 0.481 |
| v21 no-2025 final | 0.864 | **0.894** | **0.531** | 0.506 | 0.836 | **0.897** | 0.905 | 0.901 | 0.862 | 0.898 | 0.725 | 0.484 | 0.779 | 0.509 |

## One line per version (for Notion rows)

- v3: stenosis AUROC 0.855 macro / 0.885 micro, r 0.457, distal r 0.443; CTO –/–, thrombus –/–, calcification –/– (AUROC macro/micro); FFR AUROC – r –, iFR AUROC – r –
- v4: stenosis AUROC 0.864 macro / 0.892 micro, r 0.489, distal r 0.454; CTO –/–, thrombus –/–, calcification –/– (AUROC macro/micro); FFR AUROC – r –, iFR AUROC – r –
- v6: stenosis AUROC 0.871 macro / 0.897 micro, r 0.534, distal r 0.502; CTO –/–, thrombus –/–, calcification –/– (AUROC macro/micro); FFR AUROC – r –, iFR AUROC – r –
- v8: stenosis AUROC 0.872 macro / 0.900 micro, r 0.539, distal r 0.510; CTO –/–, thrombus –/–, calcification –/– (AUROC macro/micro); FFR AUROC – r –, iFR AUROC – r –
- v9: stenosis AUROC 0.874 macro / 0.900 micro, r 0.541, distal r 0.507; CTO –/–, thrombus –/–, calcification –/– (AUROC macro/micro); FFR AUROC – r –, iFR AUROC – r –
- v11: stenosis AUROC 0.873 macro / 0.898 micro, r 0.541, distal r 0.512; CTO 0.845/0.902, thrombus 0.898/0.888, calcification 0.867/0.901 (AUROC macro/micro); FFR AUROC – r –, iFR AUROC – r –
- v13: stenosis AUROC 0.868 macro / 0.896 micro, r 0.535, distal r 0.502; CTO 0.841/0.908, thrombus 0.907/0.898, calcification 0.869/0.902 (AUROC macro/micro); FFR AUROC 0.707 r 0.376, iFR AUROC 0.759 r 0.411
- v14: stenosis AUROC 0.860 macro / 0.892 micro, r 0.526, distal r 0.489; CTO 0.846/0.906, thrombus 0.923/0.915, calcification 0.866/0.900 (AUROC macro/micro); FFR AUROC 0.781 r 0.285, iFR AUROC 0.763 r 0.385
- v15: stenosis AUROC 0.865 macro / 0.896 micro, r 0.527, distal r 0.497; CTO 0.850/0.909, thrombus 0.913/0.898, calcification 0.867/0.902 (AUROC macro/micro); FFR AUROC 0.766 r 0.489, iFR AUROC 0.742 r 0.430
- v16: stenosis AUROC 0.866 macro / 0.896 micro, r 0.537, distal r 0.505; CTO 0.851/0.912, thrombus 0.917/0.909, calcification 0.871/0.905 (AUROC macro/micro); FFR AUROC 0.770 r 0.495, iFR AUROC 0.761 r 0.458
- v19.2: stenosis AUROC 0.866 macro / 0.896 micro, r 0.537, distal r 0.507; CTO 0.833/0.903, thrombus 0.908/0.900, calcification 0.864/0.900 (AUROC macro/micro); FFR AUROC 0.757 r 0.468, iFR AUROC 0.774 r 0.502
- v21 control e2: stenosis AUROC 0.866 macro / 0.894 micro, r 0.532, distal r 0.498; CTO 0.836/0.900, thrombus 0.910/0.904, calcification 0.867/0.902 (AUROC macro/micro); FFR AUROC 0.771 r 0.553, iFR AUROC 0.765 r 0.490
- v21 new e2: stenosis AUROC 0.866 macro / 0.895 micro, r 0.530, distal r 0.483; CTO 0.838/0.901, thrombus 0.906/0.900, calcification 0.871/0.904 (AUROC macro/micro); FFR AUROC 0.776 r 0.492, iFR AUROC 0.765 r 0.462
- v21 control final: stenosis AUROC 0.862 macro / 0.892 micro, r 0.528, distal r 0.501; CTO 0.828/0.898, thrombus 0.910/0.905, calcification 0.854/0.895 (AUROC macro/micro); FFR AUROC 0.760 r 0.498, iFR AUROC 0.767 r 0.470
- v21 new final: stenosis AUROC 0.864 macro / 0.893 micro, r 0.529, distal r 0.494; CTO 0.831/0.899, thrombus 0.904/0.902, calcification 0.859/0.897 (AUROC macro/micro); FFR AUROC 0.750 r 0.412, iFR AUROC 0.767 r 0.469
- v21 no-2025 e2: stenosis AUROC 0.862 macro / 0.890 micro, r 0.527, distal r 0.493; CTO 0.835/0.893, thrombus 0.920/0.910, calcification 0.870/0.900 (AUROC macro/micro); FFR AUROC 0.761 r 0.544, iFR AUROC 0.765 r 0.481
- v21 no-2025 final: stenosis AUROC 0.864 macro / 0.894 micro, r 0.531, distal r 0.506; CTO 0.836/0.897, thrombus 0.905/0.901, calcification 0.862/0.898 (AUROC macro/micro); FFR AUROC 0.725 r 0.484, iFR AUROC 0.779 r 0.509
