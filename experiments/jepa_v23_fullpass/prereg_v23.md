# v23 pre-registration: v22 trained to convergence on the whole training set (APPROVED 2026-12-17 ~16:15 ET, with amendment B1)

Written 2026-12-17 ~10:45 ET, before any v23 code ran and before v22 epoch 4 (the first v22 candidate) was scored.
Direction approved by Robert Avram 2026-12-17 ~10:40 ET ("Yes ok") after this proposal: train from the EchoJEPA line on
all the training data for several full passes instead of v22's ~1 pass; launch after v22 ends, on GPU 2. **Launch needs Robert's
OK on this file** (written to `v23_prep/GO`, verbatim).

## 1. Why

v22 (EchoJEPA ft ep15 encoder, all-new heads, prereg_v22) samples 4,000 study visits per epoch from a 39,034-study training set:
10 epochs = 40,000 visits, about one pass. v19.2 is the end of 13 chained warm starts (v3 -> v19), several passes in total.
v22's W&B epoch training loss was 1.92 -> 1.77 -> ~1.70 over epochs 1-3, still falling, while validation stenosis AUROC
rose .833 -> .844 -> .847 (v19.2 .866). Part of the gap is plausibly training budget, not the encoder. v23 tests that.

## 2. Data (unchanged from v21/v22; no new dataset version)

- Train: `cohorts/curated_v21` train, 39,034 rows / 22,809 patients / 201,593 videos = **26,743 unique studies** plus
  7,467 post-PCI, 3,618 lesion and 1,543 pressure rows of the same studies (corrected 2026-12-17 11:15 ET; earlier text said
  39,034 studies). This already includes **4,139
  studies from 2025** (Robert, 2026-12-15: all 2025 MHI studies into train/val by patient; temporal_test_2025_v1 retired).
  Correction to the 2026-12-17 chat proposal: there is no further pool of 2025 returning-patient studies to add; the
  returning-patient 2025 studies (529 train + 141 report-only) are already in train.
- Validation: the same 4,647 studies / 4,052 patients as every version since v16 (selection only).
- 2025 held-out row: 766 studies / 708 patients (SSL-exposed val, not used for selection), reported once after locking.
- Test: canonical test split, read once for the locked model. The 2026 temporal test is not built yet.
- Why not "50k": 52,053 MHI studies 2017-2025 have reports; after the curated readable-video rule, train/val/test splits
  and exclusions, 39,034 are trainable. Changing curation is out of scope for v23.

## 3. Recipe

| | v22 | v23 |
|---|---|---|
| Init | EchoJEPA ft ep15 encoder + fresh heads | **v22 last checkpoint (epoch 10 `epoch_09.pt`)**, all weights; new optimizer state |
| Budget | 10 x 4,000 = 40,000 visits | **9 x 13,000 = 117,000 visits (~3 passes)** |
| Encoder LR | 1e-5 top block, x0.8 per block, 12 blocks | same peak |
| Head LR | 3e-4 | same peak |
| Schedule | 500-update linear warm-up, then constant | **200-update warm-up, then cosine decay to 10% of peak by the last update** |
| Losses | labels only, no distillation | same |
| Sampling, tau, patched filter, memory | as v22 | same; seed 23 |

A "pass" here means visits equal to the training-set size; the sampler keeps v22's positive_share .7 and occluded
oversampling, so unique-study coverage per pass is below 100% (logged as train/unique_studies_seen_total).

The only changes are the budget, the start point and the decay. If v22 is stopped at its epoch-7 futility check, v23 does
not launch (the encoder is not worth more compute); this file is then closed as "not run".

Estimated time on one RTX PRO 5000 at v22's ~4.2 s/visit: 117,000 visits ~ 137 h + 9 validation passes x 2.7 h ~ 24 h,
about **6.7 days**. Launch ~Dec 19 afternoon ET -> end ~Dec 26.

## 4. Per-epoch logging

As v22: every epoch is scored on validation by `score_v21.py` (500 patient bootstraps, vs v19.2), with the figure and table
sent and the Notion page "DeepCORO-JEPA: validation after every epoch, all models" updated (v23 rows next to v22 and v21).

## 5. Selection, futility, release

- Candidates: v23 epochs 2-9 (1-based). Gate and score: exactly v21 section 3 / prereg_v22 section 3 (same 5 gate items,
  same 7-item mean-z score vs v19.2). Tie-break: earlier epoch.
- Futility: after epoch 5, stop if the best score so far is below v22's selected-epoch score AND stenosis macro AUROC is
  more than .02 below v19.2.
- If no epoch passes the gate: v23 is not releasable; v19.2 stays.
- Release: v21 section 4 rule, unchanged. Test read once, next to v19.2, v21 locked arms and v22 (if v22 was locked).
- The v23 validation number is optimistic (one more selection on the same validation set); the claim is the test read.

## 6. Code (written 2026-12-17; smoke test pending until GPU 2 is free)

- `v23_prep/src` = `v22_prep/src` + option `cosine_floor` in the existing `lr_schedule` hook (warm-up then cosine to 10%;
  checked: factor .005 at update 0, 1.0 at 200, .56 at mid-run, .10 at the last of 14,625 updates). Diff: `v23_vs_v22_src.diff`.
- `v23_prep/v23_overrides.json` = v22 overrides with epochs 9, steps_per_epoch 13,000, warmup 200, cosine_floor .1, seed 23,
  checkpoint `integrated_v22_run1/epoch_09.pt`.
- `launch_v23.sh DEVICE [SMOKE]`: refuses unless `v23_prep/GO` exists, v22 has finished (no live v22 process, `epoch_09.pt`
  present), the init checkpoint matches its recorded sha256, and the device has room.

## 7. Coverage facts (measured 2026-12-17 11:15 ET, sampled_study_order.json of each run)

- Each version v3-v21 saw ~9,500-10,200 unique studies per run. Across the v3 -> v19 chain (planned visits, 156,000), 22,080
  unique studies were visited, i.e. ~98% of the 22,604 pre-2025 training studies. v22's 10-epoch plan visits 16,471 of the
  26,743 (62%). v23 adds 117,000 visits on top.
- EchoJEPA ft ep15 (W&B 3w9j524o) splits vs DeepCoro: its train (20,023 studies) has 0 DeepCoro val/test studies; its val
  (4,297) contributes 4,104 of DeepCoro's 4,647 val studies; its test (4,219) is inside DeepCoro test (4,828).

## Amendment B1 (2026-12-17 ~16:15 ET, before v22 epoch 4 was scored; approved by Robert)

Robert, 2026-12-17 ~16:05 ET: "Maybe u restart after epoch 4 with 2 GPUs and larger [batch]". Proposal back (single GPU, because
the trainer has no multi-GPU code and no second GPU is free): stop v22 after its epoch 4 is validated and scored, start v23 from
v22 epoch 4, speed-test a larger study batch first. Robert, ~16:15 ET: "Ok" (verbatim in `v23_prep/GO`).

- **Init:** `integrated_v22_run1/epoch_03.pt` (v22 epoch 4, 16,000 visits) instead of epoch_09.pt. sha256 recorded in
  `v23_prep/init_v23.sha256` after v22 is stopped.
- **v22:** stopped by PID after `EPOCH_SCORED 4`. v22 epochs 1-4 stay on record (descriptive). Its prereg section 3 selection and
  epoch-7 futility are not applied (deviation, caused by this amendment). v23 section 5 governs selection, futility and release.
- **Batch:** a short speed test on GPU 2 compares study_batch_size 2 (v22) with 4 (graph view budget scaled to 24). Larger is kept
  only if >= 15% faster per study and fits in memory_gb + headroom. optimizer_studies stays 8, so the optimizer batch and learning
  rates do not change.
- Budget, schedule, data, seed, selection, futility and release otherwise as sections 3-5. Total from EchoJEPA: 16,000 + 117,000
  visits. Expected end ~Dec 24 ET at v22 speed.
- Two GPUs: not in this amendment. It needs multi-GPU trainer code and a free second GPU (GPU 0 holds another session's job).

### B1 speed test result and launch (2026-12-17 ET)
- Study batch 2: 4.147 s/study (studies 100-400), peak 24.6 GB. Study batch 4: 3.947 s/study (studies 500-800), peak 39.3 GB.
  Batch 4 is 4.8% faster, below the 15% bar, so v23 keeps study_batch_size 2 (identical recipe to v22).
- v23 launched 2026-12-17 19:58 ET on cuda:2: step3/integrated_v23_run1, PID 1301515, W&B mhi_ai/deepcoro-segmentation/e71ce0e3,
  init integrated_v22_run1/epoch_03.pt (sha256 6c38215e...40e8), 9 epochs x 13,000 visits, warm-up 200, cosine floor 0.1, seed 23.
  Expected ~17.7 h per epoch (15 h train + 2.7 h validation): epoch 1 scored ~Dec 18 13:45 ET, end ~Dec 24 evening ET.
- Speed-test notes: the smoke runs were stopped by PID; the batch-4 smoke was re-run directly after a monitoring mistake
  (no effect on v23).
