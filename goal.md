# Goal: segmentation-aware coronary model

Build a model that keeps the stenosis macro AUROC of the current best encoder
(EchoJEPA fine-tuned, reported ~0.85; DeepCORO-CLIP) while fixing distal vessels
and adding LAD physiology.

| Target | Current | Goal |
| --- | --- | --- |
| Stenosis macro AUROC | ~0.85 (EchoJEPA fine-tuned; not yet re-verified on a shared cohort) | Non-inferior: lower 95% CI of Δ > −0.02 |
| Distal severity Pearson r: distal LAD / distal LCX / PDA / posterolateral (replaces distal RCA, per user 2026-10-28) | -0.00 / 0.12 / 0.23 / 0.24 (DeepCORO-CLIP zcb8cu0l, test) | > 0.5 each |
| LAD FFR/iFR AUROC | 0.656 mean over FFR heads (autoresearch baseline) | ≥ 0.75 |

## Deployment constraint (per user 2026-10-28)

Every target must be met by **one model that processes the study in a single
forward pass (two at most)**: no ensembles of separately trained models, no
seed averaging, no multi-model stacks. The model may take all of a study's
videos at once and may include its own segmentation branch, but the
segmentation, crops and heads must run as one model at inference. Ensembles
and stacks (Runs 12-17) are kept only as upper-bound references for
benchmarking; they do not count towards the targets.

Single-model reference (Run 16, ft_v2_b6 seed 0, test): distal LAD 0.28,
distal LCX 0.32, PDA 0.46, posterolateral 0.31.

Context and literature: [Notion plan](https://app.notion.com/p/4060855e87b6813a9b76ffdd0e36aaa6).

## Why segmentation

Current models pool each video into one vector; "distal LAD" is only an output
head, so the model is never told where the segment is. The DeepCORO Algorithm 4
ensemble (7 models: 2 FPN, 2 DeepLabV3, 1 DeepLabV3+, 2 PAN; 26 SYNTAX classes,
`deepcoro/segments.py`) already produces per-pixel segment labels, including
distal LAD/LCX/RCA, and class 26 is a stenosis channel. The released pipeline
discards the masks after naming the lesion's segment; this project keeps them.

## Logging (every step)

- Log every run to Weights & Biases, entity `mhi_ai`, project
  `deepcoro-segmentation`, one W&B group per step (`step1-benchmark`,
  `step2-pseudolabels`, ...). Log config, metrics, per-segment tables, runtime,
  and the git commit of each repo used.
- Log images to W&B at every step and send the key ones to the user:
  - Step 1: ROC curves, per-segment AUROC/Pearson r bar charts, distal
    scatter plots (predicted vs reported severity).
  - Step 2: frame + 26-class mask overlays (with ensemble agreement map),
    centerlines and stenosis blobs, best/worst Dice examples per distal segment.
  - Step 3: decoder mask overlays, mask-guided pooling weights, distal scatter
    plots, AUROC comparison vs baseline.
  - Step 4: centerline diameter profiles with the measured lesion marked.
  - Step 5: LAD ROC curves with CIs, predicted vs measured FFR scatter.

## Step 1 — Benchmark and labels

- [ ] One patient-disjoint split shared by every model.
- [ ] Recompute macro AUROC, per-segment MAE and Pearson r for EchoJEPA and
      DeepCORO-CLIP. Report distal r on all segments and on stenosis-present
      segments (2–3% prevalence makes MAE misleading).
- [ ] Settle EchoJEPA checkpoint lineage and training-overlap check.
- [ ] Rebuild the FFR/iFR dataset: diagnostic pre-PCI videos only, continuous
      values, measured vessel position, FFR ≤ 0.80 / iFR ≤ 0.89 abnormal
      (`scripts/prepare_deepffr_dataset.py` currently keeps binary labels and
      mixes in PCI/post-PCI videos).
- **Gate:** baselines reproduced with CIs.

## Step 2 — DeepCORO masks as pseudo-labels (pilot: 1,000 studies)

Start with a 1,000-study pilot before running on the full 32k-study cohort.

- [ ] Sample 1,000 diagnostic studies from the train split of
      `/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet`,
      enriched for distal disease (about half with reported distal LAD/LCX/RCA
      stenosis), the rest representative. Include all FFR/iFR-labelled train
      studies that fit.
- [ ] Check input compatibility: 15 FPS, grayscale, pixel spacing and
      source/detector distances available (native DICOM where the export lacks them).
- [ ] Run the 7-model ensemble on frames around peak opacification of each
      diagnostic video. Save per-frame 26-class probabilities (before argmax),
      the argmax mask, and between-model agreement as confidence.
- [ ] Derive centerlines, bifurcations and stenosis-class (26) blobs.
- [ ] Hand-correct ~100 of the 1,000 studies (distal-enriched) as the
      reference set; keep them out of all training.
- [ ] Measure Dice and distal centerline recall per segment against the
      reference; record runtime per study to size the full run.
- **Gate:** distal-segment Dice ≥ 0.7 against the reference. If it fails,
  fine-tune the ensemble on the corrected labels before scaling. If it
  passes, scale to the full cohort and expand the hand-corrected set to ~300.

## Step 3 — Segmentation-aware EchoJEPA (main model)

- [ ] Dense decoder on multi-layer spatial tokens before pooling; train on
      pseudo-labels (CE + Dice + clDice) jointly with existing stenosis heads.
- [ ] Mask-guided pooling: each segment's feature averaged over its predicted
      mask, then combined across views.
- [ ] Distal: higher resolution or vessel crops, oversample distal stenosis,
      add a CCC loss alongside MAE.
- [ ] Controlled alternatives only: DeepCORO-CLIP, V-JEPA 2.1, AngioNet.
- **Gate:** macro AUROC non-inferior and distal r > 0.5 (distal LAD, distal LCX, PDA, posterolateral), from a single model in one or two passes per study (no ensembles).

## Step 4 — Measurements from masks (parallel with Step 3)

- [ ] Per segment: minimum lumen diameter, % diameter stenosis, lesion length,
      reference diameter, downstream vessel length (mm via DICOM calibration).
- [ ] LAD contrast filling time across frames (TIMI-frame-count-like).
- [ ] Feed into Step 3 heads and Step 5.

## Step 5 — LAD FFR/iFR head

- [ ] Inputs: LAD mask-pooled features (prox/mid/distal) + Step 4 measurements.
- [ ] Start from the Step 3 encoder; continuous FFR regression + classification
      at 0.80; iFR as auxiliary task. ~388 mid-LAD and ~240 prox-LAD studies.
- [ ] 5-fold patient-grouped CV with bootstrap CIs (single test split has
      ~70 LAD studies, ±0.12 AUROC).
- [ ] Compare against the 0.656 direct baseline and a measurements-only model.
- **Gate:** LAD AUROC ≥ 0.75, image-only, single model (no ensembles).

## Out of scope for now

Multiview 3D reconstruction and pressure modelling (phase 2): only ~4.4% of
exported videos carry source–detector distances needed for calibration.

## Risks

- Distal LCX has 6 studies with distal FFR; distal physiology cannot be validated.
- Pearson r > 0.5 on distal LCX at 1.9% prevalence may be unreachable; also
  report it on the stenosis-present subset.
- `/volume/DeepCORO_CLIP/data/deepffr_training.csv` (referenced by
  `autoresearch/experiment_ffr.yaml`) is missing; FFR label counts above come
  from the autoresearch notes and the Notion audit, not re-counted.
