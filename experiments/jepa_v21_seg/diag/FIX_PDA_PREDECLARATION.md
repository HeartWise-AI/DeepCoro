# Step 6 pre-declaration: fix the PDA / mid RCA crop failure (written 2026-12-14 23:48 ET, before any fix number)

Decision (Robert, 2026-12-15): fix first, the gate is kept unchanged (step3/v4teacher_prep/PREDECLARATION.md section 4).

Diagnosis already seen (before this file): ARCADE val 4 / 13 / 99. On 4 and 13 the new decoder (mixed_v2) predicts 0-1 PDA
pixels at 224 px (ground-truth PDA 55 / 24 px; v4 teacher recall 1.0); on 99 it predicts 60 px but the box misses the
ground truth. mid RCA: cached gate fine (.929 vs .930); the in-model check (through the warm-start encoder) lost -.032.

Candidates, tried in this order; the FIRST that passes both checks below is adopted (no other candidate is then scored for
adoption; later ones may be reported as descriptive only):
- F1 soft fallback (one decoder, no training): for a segment whose argmax mask has < 20 px in a view, use the pixels where
  P(segment) = sum of its class probabilities >= 0.15 (fixed now), then the same tracker / patched filter.
- F2 crop union with the old decoder: when mixed_v2 gives no box for a segment, use mixed_v1's box (both decoders read the
  same pass-1 tokens; no extra encoder pass; the model carries two small decoders).
- F3 decoder retrain mixed_v3 = mixed_v2 recipe (same cache, seed 0, 15 epochs, own selection rule) with the loss weight of
  the mid RCA, PDA and PL classes x2, evaluated with F1.
Checks (both required): (A) the unchanged gate on ARCADE val, candidate vs mixed_v1, cached tokens; (B) the same rule
in-model: images through the v19.2 encoder (the v21 warm start) with v19.2's own decoder as reference vs the candidate.
If none passes: step 9 runs without the decoder change (logged as stop for this line).
Caveat: ARCADE val is used for both the diagnosis and the gate (already used once on 2026-12-14); the pass is therefore
optimistic. ARCADE test crop coverage is reported once, descriptive only, for the adopted candidate.
