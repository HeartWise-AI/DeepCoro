# Screen S2 (validation, 4,647 studies, zero training): v19.2 weights with the v4-teacher decoder + F1 fallback + patched catheter filter

Descriptive only (prereg: screening never selects). Same epoch-2 v19 weights; only the masks and crops change.

| Metric | v19.2 | S2 (v19.2 + new masks, no training) | paired delta [95% CI] |
|---|---|---|---|
| T1_macro_auroc18 | 0.8688 | 0.8681 | -0.0007 [-0.0038, +0.0022] |
| T2_r17_imaged | 0.5372 | 0.5367 | -0.0006 [-0.0045, +0.0036] |
| T2_icc17_imaged | 0.4613 | 0.4627 | +0.0015 [-0.0019, +0.0051] |
| T2_mae17_imaged | 11.5046 | 11.5786 | +0.0739 [+0.0437, +0.1040] |
| T3_ffr_auroc | 0.7575 | 0.7597 | +0.0022 [-0.0357, +0.0413] |
| T3_ffr_r | 0.4684 | 0.4782 | +0.0098 [-0.0434, +0.0679] |
| T4_ifr_auroc | 0.7745 | 0.7605 | -0.0140 [-0.0308, +0.0016] |
| T4_ifr_r | 0.5019 | 0.4627 | -0.0391 [-0.0850, +0.0102] |
| calcif_auprc_macro | 0.1335 | 0.1338 | +0.0003 [-0.0077, +0.0087] |
| cto_auprc_macro | 0.1057 | 0.1047 | -0.0010 [-0.0151, +0.0100] |
| thrombus_auprc_macro | 0.1941 | 0.1833 | -0.0108 [-0.0252, +0.0113] |
| T6_occluded_auroc | 0.9436 | 0.9451 | +0.0015 [-0.0022, +0.0051] |
| T6_occluded_auprc | 0.46 | 0.4453 | -0.0147 [-0.0319, +0.0015] |

## Per segment (imaged r) and share of studies with no crop under S2

| segment        |   r v19.2 |   r S2 |   delta |   S2 no-crop share |
|:---------------|----------:|-------:|--------:|-------------------:|
| prox_rca       |     0.763 |  0.761 |  -0.001 |              0.146 |
| mid_rca        |     0.725 |  0.725 |  -0     |              0.157 |
| dist_rca       |     0.682 |  0.662 |  -0.02  |              0.143 |
| pda            |     0.556 |  0.539 |  -0.018 |              0.091 |
| posterolateral |     0.499 |  0.491 |  -0.008 |              0.182 |
| left_main      |     0.749 |  0.746 |  -0.003 |              0.096 |
| prox_lad       |     0.666 |  0.665 |  -0.001 |              0.094 |
| mid_lad        |     0.684 |  0.69  |   0.006 |              0.134 |
| dist_lad       |     0.467 |  0.474 |   0.008 |              0.122 |
| D1             |     0.459 |  0.462 |   0.003 |              0.143 |
| D2             |     0.26  |  0.258 |  -0.002 |              0.404 |
| prox_lcx       |     0.655 |  0.658 |   0.002 |              0.107 |
| mid_lcx        |     0.486 |  0.486 |   0     |              0.099 |
| dist_lcx       |     0.371 |  0.373 |   0.002 |              0.146 |
| om1            |     0.386 |  0.387 |   0     |              0.142 |
| om2            |     0.434 |  0.444 |   0.009 |              0.293 |
| bx             |     0.29  |  0.303 |   0.013 |              0.199 |
