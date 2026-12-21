# Step 6 result: PDA / mid RCA crop fix (2026-12-15 ET) -> PASS with F1, adopted

Pre-declaration: `FIX_PDA_PREDECLARATION.md` (committed 5288ad1 before any fix number). Gate rule unchanged
(step3/v4teacher_prep/PREDECLARATION.md section 4: >= 2 target segments with paired recall CI > 0, no segment with >= 10 images
losing > .02).

Cause: ARCADE val 4 / 13 / 99: the v4-teacher decoder (mixed_v2) draws 0-1 PDA pixels on two tiny PDAs (24 / 55 px at 224;
the v4 teacher finds both) and misplaces PDA on the third. mid RCA lost recall only through the v19/v16 encoder.

**Adopted: F1 = mixed_v2 decoder + soft fallback** (a segment with < 20 argmax pixels in a view uses the pixels where the summed
segment probability >= .15; no training, one decoder, no extra encoder pass).

| Check | Verdict | Target wins (CI > 0) | Segments losing > .02 | PDA | mid RCA |
|---|---|---|---|---|---|
| Gate as run 2026-12-14 (mixed_v2, reproduced) | FAIL | prox LCx, OM1, D1 | PDA | -.037 | -.001 |
| A: cached tokens, F1 vs mixed_v1 | **PASS** | prox LCx +.054, OM1 +.121, OM2 +.225, D1 +.026 | none | -.007 [-.042, +.018] | -.001 |
| B: in-model through v19.2 (v19 e2) encoder, F1 vs v19.2's own decoder | **PASS** | prox LCx +.075, OM2 +.280, D1 +.035 | none | +.008 | -.010 [-.033, +.013] |
| B without F1 (plain mixed_v2), descriptive | FAIL | prox LCx | mid RCA -.025, ramus -.096 | -.006 | -.025 |
| ARCADE test, in-model, F1 (descriptive, read once) | would pass | prox LCx, OM2, D1 | none | +.044 [+.012, +.079] | -.013 |

Also D2 +.30 (val and test, CI > 0). F2 (union with the old decoder's crops) also passed A but is not scored further (rule: the
first passing candidate is adopted). v19 e2's decoder body = mixed_v1 exactly (verified). ARCADE val was used for diagnosis and
gate, so the val pass is optimistic; the test read agrees.
Files: diag/fix_pda.py, diag/fix_gate_results.json, diag/inmodel_v19.py, diag/inmodel_v19_results_{val,test}.json.
Implication for step 8/9: NEW = v19 e2 + mixed_v2 decoder body + F1 in crop planning (code change in integrated_model crop
planning, patched catheter filter kept).
