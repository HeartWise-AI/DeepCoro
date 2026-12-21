# Step 2: baselines on one scorer (score_v21.py, 2,000 patient bootstraps, seed 0)

Validation: 4647 studies / 4052 patients; prox/mid LAD pressure {'FFR': 75, 'iFR': 220, 'abnormal': 137}. Test (read-out of already locked models, not used for any choice): 3194 studies / 2941 patients; pressure {'FFR': 76, 'iFR': 194, 'abnormal': 123}.

Step 1 check: the scorer reproduces every released v16 / v19.2 test number (macro AUROC .881/.879, r .520/.519, imaged r .543/.543, ICC .443/.440, pressure .723/.705, calcification .123/.189 and .121/.179, thrombus .417/.334 and .404/.327, CTO .136/.175 and .136/.172, occluded .943/.384 (v16 P(CTO)) and .949/.461).

| Target | v19.2 val | v16 val | v20 val (not released) | v19.2 test | v16 test |
|---|---|---|---|---|---|
| Stenosis yes/no, macro AUROC (18) | 0.869 [0.862, 0.876] | 0.869 [0.862, 0.875] | 0.866 [0.860, 0.873] | 0.879 [0.871, 0.886] | 0.881 [0.874, 0.888] |
| Stenosis %, mean r (17, imaged) | 0.537 [0.527, 0.547] | 0.537 [0.526, 0.547] | 0.536 [0.526, 0.546] | 0.543 [0.531, 0.554] | 0.543 [0.532, 0.554] |
| Stenosis %, mean ICC (imaged) | 0.461 [0.452, 0.470] | 0.465 [0.455, 0.475] | 0.445 [0.435, 0.454] | 0.468 [0.457, 0.478] | 0.471 [0.460, 0.482] |
| Stenosis %, mean abs error, pp (imaged) | 11.505 [11.277, 11.720] | 11.663 [11.433, 11.873] | 11.586 [11.358, 11.796] | 10.992 [10.734, 11.253] | 11.116 [10.862, 11.381] |
| FFR+iFR pooled AUROC (released "pressure") | 0.765 [0.704, 0.818] | 0.754 [0.691, 0.807] | 0.758 [0.696, 0.809] | 0.705 [0.638, 0.768] | 0.723 [0.657, 0.786] |
| FFR <= .80 AUROC | 0.757 [0.642, 0.868] | 0.770 [0.655, 0.875] | 0.744 [0.626, 0.853] | 0.751 [0.625, 0.870] | 0.749 [0.619, 0.867] |
| FFR continuous r | 0.468 [0.303, 0.617] | 0.495 [0.340, 0.634] | 0.431 [0.254, 0.588] | -0.033 [-0.355, 0.428] | 0.045 [-0.271, 0.475] |
| FFR continuous MAE | 0.056 [0.047, 0.066] | 0.055 [0.046, 0.065] | 0.057 [0.047, 0.067] | 0.067 [0.049, 0.092] | 0.065 [0.048, 0.089] |
| FFR continuous ICC | 0.360 [0.223, 0.481] | 0.346 [0.228, 0.458] | 0.317 [0.178, 0.442] | -0.019 [-0.157, 0.313] | 0.023 [-0.104, 0.313] |
| iFR <= .89 AUROC | 0.774 [0.708, 0.834] | 0.761 [0.690, 0.819] | 0.770 [0.703, 0.826] | 0.693 [0.615, 0.765] | 0.714 [0.636, 0.784] |
| iFR continuous r | 0.502 [0.388, 0.600] | 0.458 [0.338, 0.557] | 0.502 [0.387, 0.596] | 0.419 [0.322, 0.509] | 0.470 [0.343, 0.578] |
| iFR continuous MAE | 0.040 [0.034, 0.045] | 0.042 [0.036, 0.047] | 0.040 [0.035, 0.045] | 0.055 [0.047, 0.065] | 0.055 [0.046, 0.064] |
| iFR continuous ICC | 0.418 [0.324, 0.494] | 0.365 [0.266, 0.444] | 0.409 [0.318, 0.481] | 0.256 [0.202, 0.322] | 0.275 [0.206, 0.348] |
| CTO AUPRC macro | 0.106 [0.091, 0.149] | 0.119 [0.100, 0.165] | 0.103 [0.089, 0.140] | 0.136 [0.115, 0.186] | 0.136 [0.116, 0.196] |
| CTO AUPRC micro | 0.150 [0.126, 0.182] | 0.169 [0.141, 0.203] | 0.153 [0.127, 0.185] | 0.172 [0.140, 0.214] | 0.175 [0.143, 0.217] |
| Calcification AUPRC macro | 0.134 [0.122, 0.162] | 0.148 [0.134, 0.180] | 0.134 [0.123, 0.161] | 0.121 [0.111, 0.152] | 0.123 [0.114, 0.150] |
| Calcification AUPRC micro | 0.183 [0.164, 0.205] | 0.198 [0.179, 0.222] | 0.190 [0.170, 0.212] | 0.179 [0.155, 0.207] | 0.189 [0.163, 0.219] |
| Thrombus AUPRC macro | 0.194 [0.153, 0.269] | 0.202 [0.159, 0.280] | 0.197 [0.156, 0.272] | 0.404 [0.321, 0.524] | 0.417 [0.337, 0.530] |
| Thrombus AUPRC micro | 0.133 [0.093, 0.191] | 0.142 [0.101, 0.201] | 0.134 [0.095, 0.190] | 0.327 [0.234, 0.427] | 0.334 [0.242, 0.433] |
| Occluded AUROC (epicardial) | 0.944 [0.932, 0.953] | 0.933 [0.921, 0.945] | 0.945 [0.936, 0.954] | 0.949 [0.938, 0.959] | 0.943 [0.931, 0.954] |
| Occluded AUPRC (epicardial) | 0.460 [0.418, 0.503] | 0.395 [0.356, 0.439] | 0.451 [0.410, 0.494] | 0.461 [0.412, 0.511] | 0.384 [0.338, 0.433] |

Notes:
- Continuous FFR and iFR had never been measured. Validation: FFR r .47, iFR r .50 (v19.2). Test: FFR r -.03 because of ONE test measurement with FFR = .11 (implausible; next lowest .53); without it r .26 (Spearman with it .21). iFR test r .42 (includes one iFR .32). Train and val have no value < .40; test has 2.
- Rule added for continuous FFR / iFR from now on (decided 2026-12-15 AFTER seeing this test outlier, disclosed): values outside [.40, 1.00] are excluded from the continuous metrics only; binary metrics unchanged. The released binary numbers are not affected.
- CLIP / EchoJEPA have no validation predictions (test only). Their test numbers remain the goal bars in GOAL.md; v21 is selected against v19.2 on validation.
- Validation lesion AUPRCs are lower than test (different segment prevalences); compare within split only.
