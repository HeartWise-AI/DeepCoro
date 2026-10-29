# Handoff: segmentation-aware coronary model (branch `seg-hillclimb`)

Date: 2026-10-29 (updated after Run 23). Repo: `/volume/DeepCoro`, branch `seg-hillclimb`; everything is committed.
Targets and constraints live in `goal.md`; read it first.

## 1. Goal and hard constraints

| Target (test split) | Goal | Best single model now | Status |
| --- | --- | --- | --- |
| Stenosis macro AUROC vs DeepCORO-CLIP | non-inferior: lower 95% CI of Δ > −0.02 | 0.877 vs 0.862, Δ +0.015 (CI +0.008 to +0.022), Run 24 single model | ✅ |
| Pearson r, distal LAD | > 0.5 | 0.37 (Run 23) | ❌ |
| Pearson r, distal LCX | > 0.5 | 0.28 (Run 22, 4-segment model); 0.23 in Run 23 | ❌ |
| Pearson r, PDA | > 0.5 | **0.54** (Run 24; 0.53, CI 0.48–0.59, in Run 23) | point estimate ✅, CI not |
| Pearson r, posterolateral | > 0.5 | 0.37 (CI 0.31–0.43, Run 23) | ❌ |
| LAD FFR/iFR AUROC, image-only | ≥ 0.75 | 0.721 (CI 0.66–0.78, Run 7) | ❌ |

PDA and posterolateral replaced distal RCA (user, 2026-10-28).

**Deployment constraint (user, 2026-10-28):** targets count only for **one model, one or two forward passes per study, no
ensembles** (no seed averaging, no stacks, no multi-member segmentation at inference). Ensembles are upper-bound
benchmarks only. The current pipeline still uses an external 3-member segmentation ensemble to make crops; it must be
folded into the model (see next steps).

Stop-hook goal (user): don't stop until thresholds are met; send photos of results and masks; log every run to W&B
and Notion.

## 2. Logging conventions

- **W&B:** entity `mhi_ai`, project `deepcoro-segmentation`, groups `step1-benchmark`, `step3-seg-aware` and
  `step5-physiology`. Log every run, with images.
- **Notion Experiments database:** data source `collection://f0e3e52b-7fa3-442c-9ef5-5f868ed0a350`, one row per run.
  - Row properties: Run, Status, Step, Date, Eval set, r dist LAD, r dist LCX, Config, Notes, W&B, Gate met.
  - Runs 1–26 plus an ICC row exist.
- **Other Notion pages:**
  - Plan: `4060855e87b6813a9b76ffdd0e36aaa6`.
  - Overview with Mermaid chart: `4070855e87b681db9e88c1a995ef7dfd`.
  - Phases hub: `4070855e87b681ac84ebde1ab5391b75`.
  - Directions hub: `4070855e87b681278659c6e77c8a499b`. It includes "Single-model, single-pass" (`4070855e87b68133bfbae6da05ddae73`), which holds the ranked plan from the literature agents.
- **Git:** `git -c user.name="Robert Avram" -c user.email="robert.avram.md@gmail.com" commit`. End messages with:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01PfCBUtvKcvohbWF76sSTVd`.
- **Secrets:** the Labelbox API key is in `~/.labelbox_key` (chmod 600). Never print it, echo it or commit it.

## 3. Architecture of the best single model (what works)

The design below is the **two-pass study-level model on tracked crops** (`experiments/step3/finetune_mil2.py`). Run 22
(`ft_mil3_a`) used it for 4 distal segments. Run 23 (`ft_all18_a`, section 4) uses the same design with 18 segment
queries and is the current best model.

1. **Segment masks.** The DeepCoro 26-class segmentation ensemble (`extract.load_members`, `../frozen/v1`) runs on the
   same 16 frames that EchoJEPA reads.
2. **Gating.** Segment pixels are gated by VasoVision `main_structure_name` (left vs right coronary) and
   `contrast_agent_class`. `crops.clean_mask` drops flicker (fewer than 3 of 16 frames) and long straight
   catheter-like components.
3. **Tracked crop (v3, `crops.py --track`).** Per-frame square boxes follow the mask centroid (smoothed), with side =
   90th percentile of the mask extent + margin. This gives about 1.6× magnification vs v2 and removes cardiac motion.
   Each crop is resized to 224. Demo: `experiments/step3/track_demo_dist_lad.gif`.
4. **Bag per (study, segment).** Each bag holds up to 12 full-view instances (cached frozen EJ-FT mask-pooled tokens from
   `tok_v1_*`, shared trunk) and up to 4 crops (8 at eval). The crops go through the EchoJEPA ViT-L, last 6 blocks
   fine-tuned, using mask-guided attention pooling.
5. **Pooling and heads.** Gated attention pools over all instances; an MLP head predicts severity (MSE) and ≥70% (BCE).
6. **Training.** Warm start from `ft_v2_b6*/best.pt` (`finetune_distal.py`); 6 epochs × 3,000 steps; select by mean
   val r; score test once.

Run 22 test results, 4 distal segments (3,321 studies, patient-bootstrap CI):

| Segment | r | CI |
| --- | --- | --- |
| Distal LAD | 0.342 | 0.28–0.40 |
| Distal LCX | 0.282 | 0.20–0.35 |
| PDA | 0.534 | 0.48–0.58 |
| Posterolateral | 0.312 | 0.25–0.38 |

The 11-model ensemble ceiling (Run 17) is LAD 0.37, LCX 0.31, PDA 0.50, PL 0.37. The single model now matches it.

ICC(A,1) on test (`icc.py`, `icc_test.csv/png`):
- **Run 22:** PDA 0.51, distal LAD 0.31, distal LCX 0.28, PL 0.22.
- **CLIP:** about 0 on all small segments, because its predictions are near-constant.
- **Main vessels:** CLIP has the best ICC (prox RCA 0.72), because the v2 heads compress the scale.

## 4. Latest result: Run 23, all-segment single model (finished 2026-10-29)

`run_ft_all18.sh` trained 4 runs `ft_all18_{a,b,c,d}`. Each is one two-pass model with 18 segment queries on crop v4
(tracked crops for all report segments, `clip_v4_*`), warm-started from `ft_mil3_*`. Validation picked a (val 0.449).

- **Macro AUROC vs CLIP** (paired, 3,240 studies, `compare_clip.py ft_all18_a_evalbin`):
  - Binary (≥70%) output, the same protocol as Run 9 and CLIP: 0.876 vs 0.862, Δ +0.013 (CI +0.006 to +0.020).
    Non-inferior, and superior.
  - Severity output used for ranking instead: 0.843 (Δ −0.019). The drop is driven by LVP (17 positives); both
    protocols were looked at.
- **Test r:**
  - RCA: prox 0.70, mid 0.66, dist 0.60.
  - PDA 0.53 (CI 0.48–0.59) and PL 0.37.
  - LAD: LM 0.72, prox 0.66, mid 0.63, dist 0.37.
  - Diagonals: D1 0.37, D2 0.24.
  - LCX: prox 0.61, mid 0.46, dist 0.23 (regressed from 0.28 in Run 22).
  - OM1 0.35, OM2 0.39, ramus 0.26, LVP 0.00.
- **ICC(A,1)** beats the Run 9 heads on 13 of 18 segments. Distal LAD 0.36 vs 0.21; LM 0.69 vs CLIP 0.21.
- **Files:** `ft_all18_a/{test_r_icc.csv, scatter_all18.png, icc_vs_baselines.png}`. Notion row: Run 23.
- **Remaining weaknesses:** distal LCX, posterolateral, D2, ramus and LVP. The left-main binary output was trained
  at ≥70% but is scored at ≥50%; add a per-segment threshold for it.

This model replaces the v2 heads and the distal model. It is the current single-model candidate for all targets
except physiology.

## 4b. Run 24: weighted continuation of Run 23 (finished, no real gain)

`run_ft_all18_ft.sh` continued `ft_all18_a` for 3 epochs at lr 5e-6, using `--group-weight` to oversample weak segments,
in 4 variants (a, b, c, d; d is unweighted). Validation picked c (mild weights, val 0.455).
- **Macro AUROC vs CLIP:** 0.877 vs 0.862, Δ +0.015 (CI +0.008 to +0.022).
- **Test r:** distal LAD 0.36, distal LCX 0.23, PDA 0.54, PL 0.34.
- **Variants:** all four are within ±0.02 of Run 23 on every distal target. Oversampling does not fix distal LCX.
- **Conclusion:** reweighting and continued training have plateaued. `ft_all18w_c` is the current best checkpoint
  (`ft_all18w_c/best.pt`; paired eval in `ft_all18w_c_evalbin/`). The next gains need better localisation or
  resolution (next steps 2–5).

## 4c. Physiology attempts after Run 7 (none beat 0.721)

- **Run 25 (`bag_features.py` + `phys_bag.py`):** an FFR/iFR head on the single 18-segment model's frozen LAD-territory
  bag vectors (LM, prox/mid/dist LAD, D1, D2). CV 0.694, test 0.691 (0.63–0.75).
- **Run 26 (`filling.py` + `phys_filling.py`):** contrast filling-time features. One segmentation member labels every
  frame of 7,691 left-coronary videos (output in `filling_v1/`).
  - Features: arrival times, peak, washout and distal/proximal fill ratio.
  - Alone: CV 0.556. Combined with Run 7: CV 0.697 vs 0.700. Test 0.730 is not supported by CV, so it is not claimed.
- **Earlier:** plain LAD crop tokens gave 0.717.
- **Not tried yet:** end-to-end fine-tuning of the two-pass model on FFR labels (about 1,800 rows, overfitting risk);
  continuous FFR regression with iFR as an auxiliary task; QFR-style geometry along the LAD centreline
  (`centreline diameter profile`, Step 4).

## 4d. Queued: 320 px tracked distal crops (crop v5)

EchoJEPA (RoPE) runs at any multiple of 16. At 320 px, a ~220 px native crop is upsampled about 1.5×, so the vessel
covers about 2× more tokens.
- **Extraction (running):** `run_clips_v5.sh` on cuda:1–3, plus `run_clips_v5_extra.sh` on cuda:0, which walks the
  training sets from the other end. Command: `crops.py --track --out-res 320`. Output: `clip_v5_*`. Logs:
  `clips5_g*.log`, `clips5x_g0*.log`. The 4 distal groups on the v3 video lists take about 1.4 s per video.
- **Training (queued):** `run_ft_mil2_v5.sh` starts automatically when extraction is done. It runs 4 jobs,
  `ft_mil5_{a..d}`, using `finetune_mil2.py --crops v5 --crop-res 320`, 6 epochs, initialised from `ft_mil3_*` (Run 22).
  Peak memory is 9 GB at bs 2 × k 4. `V5_DONE` is appended to `ft_mil5_a.log` when all four finish.
- **Comparison:** against Run 22 (4 distal segments at 224 px): 0.34/0.28/0.534/0.31. If 320 px helps, fold it into
  the 18-segment model: distal groups at 320, the rest at 224.

## 5. Results history (test; details in the Notion rows)

| Run | What | Key result |
| --- | --- | --- |
| 1 | DeepCORO-CLIP zcb8cu0l (baseline) | macro 0.862; r dist LAD −0.00, LCX 0.12, PDA 0.23, PL 0.24 |
| 2–4 | ARCADE segmentation fine-tune | distal Dice 0.61/0.62/0.77 |
| 6, 9 | v2 ridge heads on mask-pooled frozen EJ-FT tokens + geometry | macro 0.863 (non-inferior); dist LAD 0.28, PDA 0.42 |
| 7 | Physiology tokens (image-only) | LAD FFR/iFR 0.721 |
| 10 | Tokens + report stenosis (not image-only) | 0.784 |
| 11–17 | Crop fine-tunes + ensembles/stacks (benchmark only) | 11-model stack: LAD 0.37, LCX 0.31, PDA 0.50, PL 0.37 |
| 18 | Weight soup of 7 seeds | no gain (0.27/0.31/0.47/0.29) |
| 19 | Study-level MIL on crops only | 0.34/0.28/0.475/0.31 |
| 20–21 | Two-pass MIL (full views + crops), 3 then 6 epochs | 0.34/0.30/0.51/0.37 |
| 22 | Two-pass on tracked crops v3 (4 distal segments) | 0.34/0.28/0.534/0.31 |
| 23 | Same, 18 segment queries, crop v4 (one model for all segments) | macro 0.876 vs CLIP 0.862 (Δ +0.013); 0.37/0.23/0.53/0.37 |
| 24 | Run 23 continued with weak-segment oversampling (best: c) | macro 0.877 (Δ +0.015); **0.36/0.23/0.54/0.34** (plateau) |
| — | LAD crops for physiology (`phys_crops.py`) | 0.717 (no gain) |
| 25 | FFR/iFR head on the single model's LAD bag vectors | 0.691 (no gain) |
| 26 | Contrast filling-time features (+ Run 7) | CV 0.697 vs 0.700, no gain |

## 6. Key files (`experiments/step3/` unless noted)

- **Crops and segmentation:**
  - `crops.py`: masks → gated, cleaned crops. `--track` gives v3/v4 crops; `--clips-only --save-clips <groups>`.
  - `GROUPS` maps all 18 segments to SYNTAX classes; `ALLOWED` holds the view gating.
- **Training:**
  - `finetune_distal.py`: per-video crop fine-tune; warm-start source.
  - `finetune_mil.py`: crops-only MIL.
  - `finetune_mil2.py`: the main model, with `--crops v2|v3|v4`, `--groups`, `--init-groups`, `--group-weight` and
    `--smoke`. At the end it writes `test_metrics.csv` (r and AUROC per segment, with AUROC from `pred_sev`).
  - Run scripts: `run_ft_mil2_v3.sh` (Run 22), `run_ft_all18.sh` (Run 23) and `run_ft_all18_ft.sh` (running).
  - `compare_clip.py <dir> <name>`: paired macro AUROC vs CLIP. It expects `<dir>/test_predictions.parquet` with
    `{seg}_sev` and `{seg}_bin` columns indexed by StudyInstanceUID; see `ft_all18_a_evalbin/`.
- **Heads, stacks and baselines:**
  - `fit_heads.py` / `fit_heads_v2.py`: ridge heads, labels (`labels()`), `thr()`, segment→class map `SEG_CLS`.
  - `ft_stack.py`: ensemble stack (benchmark only). `soup.py`: weight soup.
- **Analysis and physiology:**
  - `icc.py`: ICC with bootstrap. `viz_track.py`: tracking GIF. `viz_crops.py`: crop panels.
  - Physiology: `fit_physiology.py`, `phys_stack.py`, `phys_combo.py`, `phys_crops.py`. Labels are in
    `../step1/lad_physiology_labels.parquet`.
- **Data:**
  - Token caches: `tok_v1_{val,test,trainx,pilot,phys,trainy}/tok/*.npz`, with keys pooled (26,1024), mass (26),
    glob and clip_idx.
  - Crop clips: `clip_v{2,3,4}_*/clips/*.npz`, with `{group}_clip` (16,224,224) uint8 and `{group}_frac` (1568).
  - Video lists: `val_videos.parquet`, `test_videos.parquet`, `train_extra_videos.parquet`, `train_y_videos.parquet`,
    `phys_trainval_videos.parquet`, `../step2/pilot_videos.parquet`.
- **Labelbox review:** `experiments/labelbox_review/`, covering missed-lesion analysis and CLIP thresholds. The AI vs
  human attribution needs the upload manifest from the user.
- **Literature (about 90 PDFs plus READMEs):** `experiments/literature/{end_to_end, temporal_segmentation, view_aware,
  dino_teacher_student, region_captioning, single_pass}/`.

## 7. Environment and gotchas

- **Environment:** `export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  OMP_NUM_THREADS=4`. Run `source ../step2/cpu_limits.sh` before sklearn jobs.
- **Startup segfaults.** About 25% of EchoJEPA training launches segfault at startup (EXIT 139), more often when
  several start together. Stagger launches by about 90 s and wrap them in a retry loop; see `run_ft_all18.sh`.
- **Killing processes.** Never `pkill -f`/`pgrep -f` with a pattern that matches your own shell; kill by PID.
- **Waiting.** Use background `until grep -q DONE log; do sleep N; done` watchers, not chained sleeps.
- **Crop markers.** `crops.py` skips videos with an existing `.npz` or `.started` marker. A crash leaves `.started`;
  delete stale markers before re-running a set.
- **Checkpoints.** `finetune_mil.py` (Run 19) saved no checkpoints. `finetune_mil2.py` saves `best.pt`: head and query
  parameters plus the last 6 blocks.
- **Disk.** `/volume` has about 4.4 TB free; crop v4 uses about 500 GB.

## 8. Next steps (ranked; details on the Notion "Single-model, single-pass" page)

1. **All-segment model is done (Runs 23–24); reweighting has plateaued.**
   - If oversampling doesn't recover distal LCX (0.28 in Run 22), try per-segment loss weights or a separate
     LCX-view gate.
   - Retrain the binary output with per-segment thresholds (LM ≥ 50%).
2. **Fold the segmentation into the model** (required by the single-model rule).
   - Add a mask head on EchoJEPA tokens, distilled from the 3-member ensemble's soft masks: agreement-weighted KL plus
     ARCADE hard labels, with distal classes upweighted.
   - Pass 1 predicts masks, pass 2 crops from them.
   - First test: how close crops from the model's own masks or attention get to the ensemble's crops.
3. **Higher crop resolution: in progress (section 4d, 320 px).** If it helps, also try 384 px and tighter boxes.
4. **Temporal segmentation (SMART-style flow-warped consistency, Notion direction page).** This fixes frame-to-frame
   mask jumps, catheter confusion and missed distal masks. 17–40% of studies have no distal crop at all.
5. **Remove catheter false positives.** A catheter still sometimes passes as distal LAD (see `crops_v3_vs_v2.png`). Add a
   catheter class (MOSXAV) or stronger component filtering.
6. **Optional auxiliary losses during training only.**
   - LocCa-style region captioning (segment name ↔ mask ↔ report sentence): expected +0–0.06.
   - Contrastive loss to frozen DeepCORO-CLIP text embeddings.
7. **Physiology (0.721 → 0.75).** The frozen segment-vector head and the filling-time features did not help (Runs
   25–26). Remaining options: end-to-end FFR fine-tuning of the two-pass model, or QFR-like centreline geometry (see 4c).
8. **Labelbox.** Ask the user for the upload manifest to separate AI from human reports; then review missed-lesion
   thresholds (`experiments/labelbox_review/clip_thresholds.csv`).

Caveat for every distal target: report noise in small-segment stenosis % (prevalence 1.5–5%) may cap achievable r.
Always report patient-bootstrap CIs, and the stenosis-present subset, alongside r.
