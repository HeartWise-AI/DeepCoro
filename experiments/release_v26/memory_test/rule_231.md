# Lower-memory v26 (container 2.3.1 candidate): rule written 2026-12-29 16:07 ET, before the run
Same weights (sha256 8e7ffaf6...2a05). Change: encoder Linear / Conv weights in bfloat16, 16 clips per encoder block, one run at a time in the mask decoders.
Data: the 4,647 validation studies and the 1,519 post-PCI validation rows used for v26's thresholds. No test data. Reference: the released v26 outputs on the same studies.
Accepted if all hold, with v26's released thresholds unchanged:
1. Macro stenosis AUROC and mean stenosis % r (17 segments): absolute change at most .001.
2. FFR/iFR AUROC, and AUPRC of calcification, thrombus, CTO, occluded: absolute change at most .003 each.
3. Calls that change (severe shown, 100% occluded, thrombus flag, calcification flag, CTO flag): at most 0.5% of segments each, and sensitivity and specificity of each within .005.
4. Displayed stenosis changes by more than 10 points in at most 0.1% of segments.
5. Peak allocated memory with 12 runs at most 9,500 MiB on the development server.
Reported whatever the result. A fail means no release of this change as it is.
