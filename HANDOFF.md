# Handoff: segmentation-aware coronary model (branch `seg-hillclimb`)

## START HERE (updated 2026-11-15, ~1:00 PM ET, for any agent picking this up)

**Read in this order:**
1. `goal.md`: targets, constraints, the 2026-11-15 status table and the **v16-v18 roadmap**.
2. This section.
3. Section 0a for the dated log (newest entries first within each day).

**Times:** Robert wants all times in ET. Logs and filenames can stay UTC.

**2026-12-11 (Robert, ~9:35 AM ET: "clean up the outdated experiments, keep only the successful branches as per Notion,
then upload TIMI dataset to Labelbox and start training"):**
- **Cleanup:** 136 experiment dirs (~1.7 TB; red/yellow tree nodes not deployed, not a baseline, not a warm start or
  cache input of a kept/running run, not touched in 72 h) MOVED (not deleted) to `experiments/_archive_20261211/`
  (README, MANIFEST.csv, classification.csv, dependencies.csv, `restore.sh`). Nothing git-tracked moved; no process
  had files open there. `vjepa21_bakeoff` and `hemo_film_head_v1` were moved back (TIMI stage-0 inputs). Permanent
  deletion only with Robert's OK. Kept-but-large candidates for a later decision: October crop/token caches
  (clip_v1-v4_*, tok_v1_*, crop_v1_*, ~750 GB, green nodes, unused by current runs), v18/v18b, v14_prep caches.
  Git branches untouched (remote codex/dependabot/olivier_refactor belong to others).
- **Labelbox TIMI flow v1 uploaded:** dataset cmxj39aaw00bi076038f55yan (663/663 rows), ontology
  cmxj3kb9j065807sobjq4cbx6, project "DeepCORO TIMI flow v1 (2026-12)" cmxj3kbkz06oz07vjakxedyd2
  (https://app.labelbox.com/projects/cmxj3kbkz06oz07vjakxedyd2); batches overlap-100-r2 (2 readers) + main-563-r1 (1 reader) created and 7 readers given project LABELER role (11:10 AM ET; 52 rows that Labelbox failed to process were deleted and re-uploaded) by
  `step3/timi_flow_v1/labelbox/upload_to_labelbox.py` (IDs in `project_ids.json`, log `logs/upload_20261211*.log`).
  Key in `~/.labelbox_key` (new key from Robert 2026-12-11; never print it).
- **TIMI stage 0 DONE 2026-12-11 11:59 PM ET → prereg decision GO_STAGE1** (`experiments/step3/timi_flow_v1/stage0/results.md`, results.json; W&B `timi_s0_v16e2_20261211`).
  - T0 TIMI 0 vs 3 (val, 907 pos / 15,498 neg): v16 probe AUROC .947 [.940, .954] vs v16 max severity .885 [.875, .894], paired +.062 [.054, .071]; v16 max P(CTO) .924. Acute .953, CTO .946.
  - Four models (matched train sample): v16 probe .943, CLIP .937 (paired v16−CLIP +.006 [−.001, .013] → tied), EchoJEPA .917 (v16 +.026 [.018, .033]), v4 severity .856, v6 severity .873.
  - T12 TIMI 1-2 vs 3: probe .869 [.821, .911] vs severity .824 (n pos 36, underpowered, descriptive). Ordinal kappa .407.
  - Next: Stage 1 (TIMI head fine-tune) needs Robert's OK (prereg). Slow flow waits for Labelbox reads. tmux timi_s0 finished; previous status line below kept for history.
- **Labelbox TIMI v2 per video LIVE 2026-12-13 about 11:45 AM ET** (Robert, Dec 13: pre-fill TIMI 3 by default, TIMI 2/1 from the report, grafts not assessable, image quality by the reader; one video per data row). Files: `experiments/step3/timi_flow_v1/labelbox_v2/`; private data in `/media/data1/datasets/DeepCoro/labelbox_timi_flow_v2/`.
  - Labelbox IDs: project `cmxm2l1c81i3j07yxdym1663f`, dataset `cmxm1lcp1007s0770mteactd9` (keys dtf2_), ontology `cmxm2l11n00fq07zaco130dz1`. Batches: overlap-r1 (100 rows x 2 readers), main-r1 (842 rows x 1 reader). The 7 readers are added. MAL pre-fill: 4,710 / 4,710 annotations, 0 errors.
  - 942 single-run rows from the same 663 studies: the earliest run of each side with reported low flow, or of each side present when no vessel is abnormal. 462 rows have a pre-filled TIMI 0-2.
  - Judgment calls (revert flags in select_rows.py): reported TIMI 0 is pre-filled as 0 (PREFILL_TIMI0); lesions graded "Occlusion" with a blank TIMI count as 0 (OCCLUSION_AS_TIMI0); side branches count for their parent vessel. **Approved by Robert 2026-12-13 about 4:50 PM ET.**
  - v1 project cmxj3kbkz06oz07vjakxedyd2: both batches deleted 2026-12-13 about 4:55 PM ET (Robert OK). Its only label (Robert, study dtf1_82bb71703740) was exported first to `/media/data1/datasets/DeepCoro/labelbox_timi_flow_v1_export/` and carried into v2 row dtf2_d596d84f3074 as pre-fill (TIMI already matched; image quality "good" added, `labelbox_v2/expert_prefill/import_v1_expert_label.py`). Rule (Robert): prior expert labels pre-fill future projects.
  - Labelbox key: not rotated (Robert: expires automatically).
  - Waiting: 0 v2 reader labels as of 3:13 PM ET Dec 13; next: export, overlap agreement, prereg slow-flow training.
- **TIMI Stage 1 DONE 2026-12-13 (arms complete 6:20 AM ET, scored 11:06 AM ET): prereg decision STOP fine-tune route** (`experiments/step3/timi_flow_v1/stage1/results.md`; W&B eb0a68aa / a58adc76).
  - TIMI 0 vs 3 (val 907 / 15,498): head .929 [.921, .937]; v16 severity .885 (head +.044 [.037, .050]); Stage 0 frozen probe .947 (head −.018 [−.024, −.013]) → fine-tuning loses to the frozen probe.
  - Harm gates all PASS vs control (r17 +.001, distal-4 +.002, LAD FFR −.001, iFR −.001). TIMI 1-2 vs 3 .876 (n 36, descriptive; vs probe +.007 [−.034, .051]). Kappa .450; TIMI 1-2 never predicted.
  - Next: the frozen Stage 0 probe stays the TIMI 0 read-out; slow flow waits for Labelbox v2 per-video reads (Robert 2026-12-13). Decision tree node T1S (red).
- **TIMI Stage 1 RUNNING: TIMI arm started 2026-12-12 1:37 AM ET (PID 441453, GPU 0; first log at 1:41 AM, 25 studies, timi_loss .39); chain queued 12:52 AM ET** in tmux `timi_s1` (`experiments/step3/timi_flow_v1/stage1/run_chain.sh`, log `stage1/logs/chain.log`). Go-ahead: Robert's /goal "start training" plus Stage 0 GO.
  - Arms run one after the other on physical GPU 0: `step3/integrated_timi_s1_run1` (timi_weight .5, W&B eb0a68aa), then `step3/integrated_timi_ctl_run1` (control, weight 0, W&B a58adc76).
  - Recipe: v16 e2 warm start, 1 epoch x 4,000 visits, memory_gb 16; 200 TIMI 1-2 visits. Each arm waits for at least 17,500 MiB free on GPU 0; at launch GPU 0 had 15.9 GB free (3V run plus nb3 seg_train), so the chain is waiting.
  - **GPU order (Robert, about 2:30 AM ET Dec 12, via the FFR session): "FFR control first".** At 2:55 AM ET the `timi_s1` chain was replaced by tmux `timi_guard` (`stage1/gpu_order_guard.sh`). The guard keeps s1 running and recovers it while `integrated_3v_run1` trains. When 3V run1 completes, it pauses s1 by stopping its process group. It waits for 3V CTL "on GPU 0: OK", then execs run_chain.sh, which resumes s1 and then runs the control.
  - About 11.5 h per arm. Prereg `stage1/prereg.md`: primary TIMI 0 vs 3 val AUROC vs v16 severity and the Stage 0 probe; harm gates vs control. Score with `cd timi_flow_v1/stage1 && python3 score.py` after S1_DONE.
  - Code: new TimiHead and timi_* keys in step3 integrated_*.py (off by default; equivalence checked). Originals backed up in `stage1/backup_pre_timi_20261212/`. The FFR session was told that our arms may delay its 3V control arm.
- (history) TIMI stage 0 RUNNING since 11:22 AM ET in tmux `timi_s0`
  - W&B (added 1:27 PM ET 2026-12-11): run `timi_s0_v16e2_20261211` in mhi_ai/deepcoro-segmentation, fed by tmux `timi_wandb` (`stage0/wandb_logger.py`, log `stage0/logs/wandb_logger.log`). It mirrors extraction progress every 5 min and, at the end, puts results.json/results.md in the run summary. It does not touch the chain.
  (`step3/timi_flow_v1/stage0/start_now_shared.sh` -> `run_chain_shared.sh`: same as run_chain.sh but 12 GiB cap, shares
  GPU 0 with the 3V run; TORCH_THREADS=2 because 16 threads segfault in trunc_normal_ at model build). v16 extraction
  11,448 studies at ~3.7 s/study -> ~11 PM ET, then probes + one val score (CPU). On failure it falls back to
  wait_and_run.sh (20 GiB once GPU 0 is free, resumes shards). prereg.md written before any features; labels train
  758/3,628/193/75,111 and val 149/758/36/15,498 (TIMI0 acute/CTO/1-2/3). Slow flow (TIMI 1-2) waits for the Labelbox reads.
- **11:20 AM ET: another Claude session permanently deleted `_archive_20261211/` and 4 FFR runs incl. the RUNNING CTL17**
  (`experiments/deleted_20261211.md`). Per the DeepCoro-FFR session (message 11:40 AM ET): Robert ~11:15 AM ET "delete the
  versions of models that are not useful and that are polluting the volume", then picked "Archive + 4 FFR runs" in its
  AskUserQuestion; CTL17 had already been stopped ~11:05 AM ET on Robert's "Yes do multi vessel please" (M6_DONE written).

**State right now**
- **v20 (2026-11-20 ~11:25 PM ET, Robert approved 11:15 PM ET; `experiments/step3/v20_prep/`, notes `implementation_notes.md`):**
  v19 e2 warm start + distillation to mean(v16 e2, v17 e2, v19 e2). Automated end to end, validation only until the lock:
  - tmux `v20cache` (cuda:0): teacher cache, val then train (`run_cache.sh`, logs `v20_prep/run_cache.log`, `cache_{val,train}_shard{0,1}.log`;
    resumable: rerun `NS=2 bash v20_prep/run_cache.sh`); after val, `teacher_check.py` -> `teacher_check.json` (must reproduce the screen:
    imaged r .550, L .173, pressure .775). ETA val ~5:40 AM ET 11-21, train ~7 PM ET 11-21.
  - tmux `v20` (`after_cache_v20.sh`, log `after_cache_v20.log`): stops if the teacher check fails; else full `cohorts/curated_v20` build ->
    `launch_v20.sh cuda:0` (refuses without GO, passing teacher check, default equivalence, smoke, full build, plan sha, warm-start sha)
    -> run `integrated_v20_distill3_run1` (3 x 4,000, seed 20, ~13 h) -> follows `training.log`.
  - tmux `v20sup` (`supervise_v20.sh`, log `supervise_v20.log`), `v20watch` (`epoch_watch_v20.sh`, log `epoch_watch_v20.log`: score vs
    v19 e2 + post-PCI val read on cuda:0 + gate fill), `v20after` (`after_epochs_v20.sh`, log `after_epochs_v20.log`: selection ->
    V20_NO_TEST or protocol, lock, display threshold 0.50 (v19.2, reused), single test read, `release_rule_v20.json`).
  - Done 11-20: smoke PASS (20 real trainer steps, finite, 12.6 GiB), default equivalence PASS (backup `v20_prep/backup_20261121`),
    scorer / selection / release-rule self-tests PASS. Nothing committed.
- **Deployed:** DeepCORO-JEPA **v15** = PACS-AI container **2.0.0**, live on MHI since 2026-11-15 ~12:05 PM ET.
  - Local build, image id `sha256:6c063f12...`, source `a2a548f4`, draft PR pacs-ai-backend #458.
  - Rollback: container 1.4.1 (v13) kept stopped.
  - Hugging Face: `heartwise/DeepCORO_JEPA` tag `v15.1` = `ab6d12f7`; weights sha256 `23b8255b...c54c`.
- **Release dossier:** `/media/data1/models/DeepCORO_JEPA/v15/` (= `DeepCoro_Integrated` on the PACS-AI server).
  - Decision, training, data, performance (train / val / test), thresholds, display mapping v15-cal1 (T0 9.5, knots
    21.5 / 34.5 / 49.5), explainability, validation exports, parity, post-deploy.
  - `check_dossier.py` passes.
- **2026-11-16 ~3:00 PM ET Robert: "Yes please release v16 now and update the model"; "I will fix fireworks billing for v17".**
  **v16 RELEASED ~3:10 PM ET** (skill model-publishing): weights `/media/data1/models/DeepCORO_JEPA/v16/model.safetensors`
  sha256 `0dbe3213...6f965` (epoch_02.pt 06031200...); HF `heartwise/DeepCORO_JEPA` branch v16, tag **v16.1** = `ac941871`
  (main unchanged; fresh download reproduces exactly); W&B release run `uw3i6lkv` (artifact deepcoro-jepa:v1, alias 2.1.0);
  dossier checker OVERALL PASS (thresholds re-derived on validation: FFR .5249, iFR .6745, calcif .3165, thrombus spec_99 .0422
  but deployed override 0.40 kept, CTO .1643, dominance .0418; display mapping v16-cal1 11.0 / 23 / 38 / 49); parity
  .0005 / 5e-6 / 0 flips; cu128 accuracy equal. Notion Models page updated (v16 section + properties). NOT done: Docker build
  (no Docker here); Slack to Jacques (Slack connector gone after the reboot; text given to Robert); container 2.1.0 handed
  to the pacs-ai session twice (v16 artefacts + report change: prox/mid LAD region when FFR/iFR abnormal), it confirms the
  live switch with Robert; `v16/deployment/post_deploy.md` PENDING. Uncommitted new files: `v16_prep/derive_thresholds.py`,
  `v16_prep/thresholds_v1/`, `deploy/deepcoro_jepa/v16/`, `v16_prep/resume_test_chain.sh`.
- **FFR localisation screen 2026-11-16 ~3:10 PM ET** (Robert: "I want to localize the FFR positive area"; validation only, no
  training; `step3/v17_prep/ffr_localize_v1/`, summary.json). v16 e2 pressure head reads 6 segment vectors (LM, prox / mid /
  dist LAD, D1, D2). Integrated gradients on 137 abnormal val measurements: top segment = report culprit 23% (chance 17%);
  most often D2 (43), which cannot lower LAD pressure (D2 has no crop in 92% of studies, so its vector is context) -> **the
  pressure head does not localise**. Simple rule "LM / prox / mid LAD segment with the highest predicted stenosis" matches the
  report's most severe main-LAD segment in 62% (IG 42%, chance 33%; 135 studies with >= 50%). Options proposed to Robert:
  (1) display rule now; (2) additive per-segment pressure-drop head (interpretable by design, needs training + prereg);
  (3) Grad-CAM inside the chosen segment's crop for the picture.
- **v17 label audit DONE 2026-11-16 2:53 PM ET** (`v17_prep/label_audit_v1/score.json`, `judge.csv`): 200 train reports, 0 failed;
  1,800 weak-segment pairs, disagreement 6.2% overall, 26.1% where either reading is positive (429 pairs); judge on 112
  disagreements: B (LLM) 103, neither 5, unclear 3, A 1 -> scripted label_error_rate .252. **Caveat:** the judge sees only
  Conclusion + Recommendation text; 37 "B" verdicts are label > 0 with the segment not mentioned in that text, which is NOT a
  label error (structured field entered by the operator). Conservative estimate = label 0 while the text describes a lesion
  and the judge agrees: **65 / 429 = 15.2%** (D1 19, OM1 13, D2 11, OM2 10, PDA 6, PL 5, dist LAD 1; median 30%, 22 >= 50%)
  -> v17 precondition (>= 10%) met on the conservative reading; mostly missing mild branch lesions. Same LLM family extracts
  and judges (possible agreement bias). v17 = label repair; needs pre-registration + Robert's approval before training.
- **v17 label audit resumed 2026-11-16 ~3:20 PM ET** (Robert fixed Fireworks billing). The 102 reports that failed during the
  suspension had been stored as null rows (counted as done); removed them (partial results kept in
  `v17_prep/label_audit_v1/partial_20261115/`), rerunning extract -> score -> judge -> score in tmux `v17audit`
  (log `label_audit_v1/resume_20261116.log`).
- **v17 pre-registration DRAFT** (2026-11-16 ~3:45 PM ET, not approved): `step3/v17_prep/v17_prereg_DRAFT.md`: warm start
  v16 e2; A label repair (text values where label 0, weight .5), B peak_s3 frames, C post-PCI relabel (one-sided convention
  zeros), optional D additive pressure-loss head; gate vs v16 e2; release vs v16. Needs Robert's choices + approval.
- **v17 TRAINING since 2026-11-17 4:07 AM ET** (cuda:0, `step3/integrated_v17_labelrepair_run1`; config verified: peak_s3,
  stenosis_label_weight, postpci_onesided, anchor 3, distill .5 / 1.0, encoder lr 2.5e-6, seed 17, curated_v17; plan sha
  650573000925 matches). Checks: teacher check PASS (severity .995, lesions 1.000 train-mode; pressure 1.000 eval-mode), smoke
  PASS (peak 13.2 GiB). **Step-500 screen PASSED 4:26 AM ET** (peak 13.6 GiB, 0 non-finite; ~2.5 h / epoch, epoch 0
  validation score ~8:15 AM ET). tmux `v17sup` = `v17_prep/supervise_v17.sh` (restart on crash; NOT after a server reboot, tmux dies),
  `v17watch` = `v17_prep/epoch_watch.sh` -> `v17_score.py E` (gate vs v16 e2; adds imaged-segment r and the selection score)
  + `postpci_val.sh` (peak_s3, vs v16 e2) on a GPU other than 0. Scorer self-test (V17_SRC=v16 e2) reproduces v16 e2 exactly
  (r .5092, L .16324, P .7543); imaged-segment r baseline (val): v16 e2 .537 (9 > .5), v13 e0 .535 (8), v15 e1 .527 (8); unchanged after
  switching to the shared mask `v17_prep/imaged_mask.py` (dominance_v1 for PDA / PL; the first version read a missing column).
  **v17 test chain prepared, NOT run** (helper agent ~5 AM ET): `v17_prep/{lock_guard,run_test_chain,resume_test_chain,postpci_test,
  write_selection_evidence,imaged_mask}`, `integrated_v17_curated_test_eval_v1/`, `lesions_v1/v17_lesion_eval_v1/`,
  `r_icc_all_versions_v17/` (all + imaged segments); peak_s3 throughout; lock commands as v16 (protocol v17_v17_curated).
- **2026-11-17 ~2:45 PM ET Robert asked:** (1) fine-tuning code for DeepCORO-JEPA FFR, (2) on Hugging Face, (3) code + checkpoints +
  example config to Jimmy on Slack (user jimmyz1, U0BHD6FA4J0), (4) email to Vincent (= Vincent Bourgeault, ICM, Cardioreport
  extractions) to extract BP for all our studies. (1)+(2) DONE ~3:05 PM ET: `deploy/finetune_ffr/` -> HF heartwise/DeepCORO_JEPA branch v16 tag **v16.1-ft1**
  (commit c2a597dc; v16.1 and main untouched; weights = v16.1); smoke on 8 MHI val studies: parity vs inference.py 2.9e-5,
  export reproduces; cache 2 s/study 9 GiB, end2end 3.4 s/study 10.9 GiB; no full fine-tune run, DICOM path untested.
  (3) DONE: Slack DM to Jimmy (jimmyz1) with HF tag, commands, inputs, caveats (links, not weight files). (4): Gmail DRAFT r-4816845931905368228 (replaces r-5171...; Robert ~2:55 PM ET: all studies 2017-2026) in thread "Rapport angiogram 2025"
  (to Vincent, cc Jacques), French, asks SYSTAO / DIASTAO / MEANAO / HEARTRATE basal + Pa / Pd / HR at FFR/iFR; list
  `step3/v18_prep/bp_request/deepcoro_bp_request_studies_2017_2026.csv` (60,874 UIDs: 52,053 Cardioreport 2017-2025 + 8,821 XA 2026
  universe from the 2026-11-03 email zip; 1,914 FFR/iFR priority; 4,230 already have BP). Attachment may not stick to drafts: csv also sent to Robert in chat to attach.
- **BP / HR as pressure-head inputs (Robert 2026-11-17 ~2:30 PM ET: "use arterial systolic and diastolic blood pressure as
  additional inputs"; Notion "DeepCORO - RHC Hemodynamics": SYSTAO / DIASTAO / MEANAO / HEARTRATE / ETAT in
  `/media/data1/datasets/DeepCoro/hemodynamics/2b_CathReport_HEMO_MHI_MERGED_2017-2023.csv`).** Literature agent: vFFR / caFFR need
  measured aortic pressure, QFR uses a default, image-only DL uses none; no study shows BP added to an image model; FFR largely
  pressure-independent, iFR heart-rate-sensitive; expected +0-.02 (FFR), +.02-.04 (iFR). Plan: data audit (agent running ->
  `v18_prep/bp_audit/`), then a validation head screen on locked v17 (+BP 0-1 capped 180, +HR, missing flag), then v17b
  (fine-tune with BP) only if the screen helps and Robert approves; report as image+vitals, separate from image-only.
  **Data audit (2:21 PM ET, `v18_prep/bp_audit/`): BLOCKED by coverage.** SYSTAO / DIASTAO / HEARTRATE exist only in the HEMO
  report csv (2017-2023; mostly 'Bilan Hemo' exams); LAD pressure measurements with BP: 81 / 2,047 (train FFR 13/396, iFR
  47/1,074; val 2/77, 9/225; test 3/76, 7/199); no 2024-25; not in DICOM. Basal values, independent of the FFR Pa (Pa / Pd not
  stored). Head screen NOT run (would learn the missing flag). Needed: a data pull of aortic pressure + HR for every cath
  (pressure-wire console / HEMO system), Robert to decide.
- **VENTRIC-AI v16 deliverable DONE 11:47 AM ET Nov 19** (`/media/data1/datasets/VentricAI/Rerun_v16_full_pre_post_20261119/
  ventricai_v16_pre_post.parquet`, 21,512 x 418, pre 21,277 / post 7,145, 0 errors, exact to release; posted #ventric-ai + Notion).
  V11 to be refit on it (Rerun_v11 values drifted). Issue closed on our side.
- **v19 e0 (validation, 11:02 AM ET Nov 19):** occluded vs all <99% (epicardial) AUROC .925 [.913, .936] vs v16 P(CTO) .933 (-.008
  [-.017, +.001]); CTO AUPRC .114/.154 vs v16 .122/.169; imaged r .531 vs .537; L .156 vs .163; pressure .772 vs .754; gate passes
  except post-PCI PENDING. Epochs 1-2 to come.
- **v19 VALIDATION (Nov 19):** occluded vs all <99% epicardial AUROC e0 .925 / e1 .940 / e2 .944 vs v16 P(CTO) .933 (e2 +.010
  [+.003, +.018]); vs severe .779 / .818 / .857; imaged r .531 / .529 / .537 (v16 .537); pressure .772 / .762 / .765 (v16 .754);
  L .156 / .147 / .150 (v16 .163); CTO AUPRC e2 .111/.150 vs v16 .122/.169 (lower). All gates pass. Selection crashed 8:33 PM ET
  (float vs dict in write_selection_evidence_v19.py; fixed 11 PM ET, backup in backup_20261118/) -> V19_TEST_READ, epoch 2 selected
  (tie with e1 within .005 -> higher imaged r). after_epochs_v19 restarted ~11 PM ET: locked, display threshold .2274 (validation),
  test chain running on cuda:0.
- **V-JEPA 2.1 ViT-L 384 px angiography pretraining LAUNCHED 11:19 PM ET Nov 20** (`step3/vjepa21_angio384/README.md`, prereg.md,
  status.sh): EchoJEPA branch feat/ra-vjepa21-angio384 (commit 09d8c04, not pushed) in worktree /volume/repos/EchoJEPA-vjepa21-angio384;
  412,165 train-split videos (2017-2024; DeepCoro val/test + review patients excluded); batch 32, lr 5.47e-6, 90k steps, ~3.4 s/step
  -> ETA ~Tue Nov 24 2-3 PM ET; tmux vj21a384 / vj21a384sup / vj21a384watch (distal-4 probe at each 11-h snapshot); ckpts
  /media/data1/models/VJEPA2_1/angio384_run1/. Notes: 2025 part of the pool missing (paths moved to videos/2025_todelete/), 4.6% clips
  unreadable (replaced), predictor in/out layers re-initialised (Meta's targets ViT-G).
- **V-JEPA 2.1 run 2 LAUNCHED 9:13 PM ET Nov 21** (cuda:1+3; branch commit 9677c44 not pushed; ckpts /media/data1/models/VJEPA2_1/
  angio384_run2/; tmux vj21a384 / vj21a384sup / vj21a384watch; log `vjepa21_angio384/logs/train_run2.log`): context-loss ramp 15k-30k,
  EMA .9999->1.0, cosine anchor to frozen Meta encoder (w 1.0 -> .1), encoder frozen 2k steps, lr warm-up 4k, collapse metrics every
  100 steps. Prereg Amendment 1 (Robert): no stop on probe r before 35%; hard stop only on clear collapse (cos > .98 and rank < 12 two
  windows, or snapshot video eff. rank < 12); at e32 continue only if distal-4 r point estimate > .137. Probes e2 ~10:50 PM, e5 ~1:40
  AM, e10 ~6:30 AM Nov 22, e32 ~3 AM Nov 23; finish ~Wed Nov 25 morning.
- **v20 TEST READ DONE 9:50 AM ET Nov 22: RELEASE_RULE_NOT_MET -> not released; v19.2 stays the released model.**
  (`step3/v20_prep/release_rule_v20.json`) imaged r .5428 vs v19 .5428 (paired .000 [-.004, +.004]); lesion mean-6 .224 vs .223 (+.001
  [-.009, +.011]); occluded AUPRC .476 vs .461 (+.015 [-.001, +.031]); pressure .713 vs .705 (+.008 [-.007, +.024]); CTO AUPRC .144/.172
  (macro above the .139 bar, micro below .201); calcification .119/.178; ICC -.005 (paired CI below 0); post-PCI .822 vs .819.
  Distillation toward mean(v16, v17, v19) did not transfer. V-JEPA 2.1 student probe at e2 = raw 2.1 (expected: encoder frozen to 2k).
- **Nov 23: V-JEPA 2.1 35% stop + orphan bug.** e32 (2:20 AM ET) teacher/student distal-4 r .136/.136 vs raw .137 -> auto-stop; parent
  killed but workers kept training at anchor 1.0 to step 48k; Amendment 3 resume failed 15x (EADDRINUSE); fixed 3:31 PM ET (workers killed,
  supervise.sh/watch.sh kill workers by cwd), resumed from epoch 48 with anchor 0.2; deviation recorded in prereg. e36/e45 = anchor-1.0.
- **Nov 23 (Robert):** (1) Labelbox reader study v1 being built (400 test studies, distal/branch-enriched; readers Georges Azar
  georgesazar1@umontreal.ca, Omar Majwal omarmajwal@umontreal.ca, Raid Faraj farajraid95@gmail.com; `step3/reader_study_v1/`). (2) Fair
  supervised V-JEPA 2.1 fine-tune vs matched EchoJEPA-SSL control launched by helper on cuda:0 (`step3/vjepa21_supervised_ft/`). (3) **2025
  angiograms ARE on the NAS:** 6,426 studies / 5,562 patients (5,177 studies from patients not in 2017-2024), report labels in
  /media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2025-2025_{STUDY,VIDEO}_LEVEL.parquet (stenosis, calcif, thrombus, CTO,
  collateral, TIMI, FFR/iFR), 126,109 videos; DICOMs /media/data1/ravram/DeepCORO/2025 (8,430 patient dirs), AVIs videos/2025 (7,200 dirs) +
  videos/2025_todelete (144,428 flat AVIs, the pool the 2.1 SSL list pointed to); prox/mid LAD FFR 34, iFR 327 (341 studies). Candidate
  new locked test set (gap-analysis option C).
- **Reader study: Istok Menkovic (istokmenkovic@umontreal.ca) and Elias Bentakhou (eliasbentakhou@umontreal.ca) invited as project labelers (Robert, Nov 24).** Raid already a project member; Georges and Omar invites pending. Rows still set to 3 reads each (consensus).
- **2025 temporal test: reference reads 01 (v16) + 02 (v19.2) SCORED 7:44 AM ET Nov 24** (`cohorts/temporal_test_2025_v1/reads/results.md`;
  12 studies first failed CUDA OOM under the 10 GiB cap while sharing GPU 0 -> completed with retry_oom.py, same code/weights, logged in run.json).
  v16 / v19.2 (old test): macro AUROC .866 (.881) / .863 (.879); imaged r .537 (.543) / .532 (.543), 8 segments > .5; ICC .464 / .454;
  pressure prox/mid .705 (.723) / .691 (.705), n 209; calcif .116/.175 / .113/.166; thrombus .150/.121 / .141/.099 (old .417/.334: big drop,
  check 2025 thrombus label definition); CTO .113/.125 / .098/.107; occluded AUPRC v19.2 .520 vs v16 P(CTO) .421, +.099 [+.066, +.131]
  (replicates); display .50 sens .407 spec .997 PPV .680.
- **Reader study update (Nov 24 ~7:40 AM ET, Robert):** required = 18 segment grades + image quality + NEW "LAD FFR in your opinion"
  (normal > .80 / abnormal <= .80); dominance and the rest optional. Consensus 5 reads per row: batches re-created (no labels existed)
  pilot-60-r5 7536a490-e802-11f1-8b13-4f3e43a55ce5, main-340-r5 775f7800-e802-11f1-9eb1-2b887d25b269. Email sent from Robert's Gmail to
  Georges, Omar (umontreal + gmail), Raid, Istok, Gabriel, Elias: annotate all 400, for the new model, pilot first.
- **Reader study: Gabriel Asslo (asslogabriel@gmail.com) invited as project labeler (Robert, Nov 24).**
- **Read policy approved (Robert, Nov 24): at most 12 reads per calendar year** on the 2025 temporal set (READ_POLICY.md updated; backup .bak_20261124).
- **2025 temporal test set BUILT + LOCKED (6:45 PM ET Nov 23)** `cohorts/temporal_test_2025_v1/` (LOCK.json sha-of-hashes ef0e0d77...a99,
  READ_POLICY.md proposal, READ_LOG.csv, reads/): 4,110 studies / 3,809 patients / 20,689 videos (5,176 new-patient studies, 1,066 without
  curated readable video); prox/mid LAD pressure 209 in 196 studies (21 FFR / 188 iFR, 94 abnormal); calcif 1,552 seg, thrombus 149, CTO 480,
  occluded 1,255. Caveat: all bag videos were in the EchoJEPA SSL pretraining manifest (unlabeled pixels seen; labels/patients new).
  Classes from VasoVision 2025; status by study+side rule (92.9% match). Reads 01 (v16) and 02 (v19.2) running on cuda:0 (~10 GB, low prio,
  PGID 3143569); results.md ~5 AM ET Nov 24 (reads/finalize.log SCORED).
- **Labelbox reader study v1 LIVE (Nov 23 evening):** project "DeepCORO reader study v1 (2026-11)" cmwtvidam04a8070gg04afu0l
  (https://app.labelbox.com/projects/cmwtvidam04a8070gg04afu0l), dataset cmwtv9ush00000808kswq2da1, ontology cmwtuejsy00iu07zcenvn7em9.
  400 test studies (60 occlusion, 40 critical, 40 normal, 220 distal/branch, 40 proximal); 2,574 runs joined per study (512 px, run cards);
  18 segments x grade (0 ... 100 occluded, downstream, not seen, absent) + calcif/thrombus/in-stent/CTO type; dominance, quality. Pilot 60 +
  main 340, all rows x 3 readers (consensus). De-id: 575 flagged runs reviewed, 0 with text. Invites sent (labeler only): georgesazar1@umontreal.ca,
  omarmajwal@umontreal.ca, farajraid95@gmail.com (pending). Reader time ~5 h each pilot, ~33 h each full. Files `step3/reader_study_v1/`,
  private manifest /media/data1/datasets/DeepCoro/labelbox_reader_study_v1/. Open: someone to open one row in the UI; parser on first labels;
  main batch is live (hold until pilot reviewed?).
- **Supervised V-JEPA 2.1 fine-tune LAUNCHED 5:54 PM ET Nov 23** (`step3/vjepa21_supervised_ft/`, prereg.md, status.sh, stop.sh by PGID):
  exact EJ-FT recipe (jdelfrate/EchoJEPA stenosis_multihead_finetune.yaml; 20/24 blocks, lr 6.4e-6, 20,023 train studies) but 2 passes
  (11,336 it, seed 0) instead of 15 epochs; arm a V-JEPA 2.1 (224 px) then arm b EchoJEPA-SSL control, cuda:0, ~17.5 h each; comparison
  ~7 AM ET Wed Nov 25 (final checkpoints, frozen bake-off probes, validation). tmux vj21sft_a / vj21sft_b / vj21sft_watch.
- **Robert ~5:15 PM ET Nov 23: approved the 2025 temporal test set** (build from new-patient 2025 studies with the same curated rule;
  lock with a strict read budget; reference read v16 + v19.2 first). Helper building `cohorts/temporal_test_2025_v1/` (LOCK.json,
  READ_POLICY.md proposal, READ_LOG.csv) and queuing the reference read on any GPU with >= 20 GB free (never cuda:2).
- **Gap analysis (Fable 5.2 high, Nov 23):** `step3/gap_analysis_20261123/report.md`. Key: imaged r flat since v6 (~.54), recipe ceiling ~.55;
  r > .5 on all 17 not reachable with current labels/512 px (4 segments .27-.40); label ceiling unknown -> multi-reader pilot; pressure
  .75 not certifiable on 270 test measurements (val overstates test ~.06 even for report stenosis); lesion bars partly noise / not
  like-for-like; ~35-40 models read on the same test set -> new locked 2025-2026 test set; V-JEPA SSL run tests the wrong lever (fair
  supervised 2.1 fine-tune instead); process fixes (process-group kills, supervisor-exit alert, env pinning, live-hash deploy check,
  fixed-reference "kept" budget: imaged ICC drifted .493 -> .463). Six decisions listed for Robert.
- **PACS-AI 2.2.0 LIVE and post-deploy check PASSED (pacs-ai session, Nov 22 evening):** live model-info 2.2.0, revision 6e192ebd (v19.2),
  weights 8af2e27a...7eed, source dde5109; thresholds served: occluded .50 (12 epicardial), CTO .1343, thrombus .40, stent .0891, v19-cal1;
  one live study end to end PASS (24-study parity not re-run live: API takes DICOMs; container-code parity 11-21 = 5 occluded / 4 studies).
  Recorded in v19/deployment/post_deploy.md. v15 vs v19.2 on 4 abnormal studies: same runs; side check now marks RCA/PDA/PL "not assessed"
  on a left-only study where v15 reported prox RCA 81%; one mid RCA 73% -> "100% (occluded) - CTO"; one mid LAD CTO shown 100% from the %
  (P(occluded) .35 < .50, no occluded label); FFR/iFR abnormal in all 4 in both. Not compared with cath reports.
- **Occlusion label audit DONE (Nov 22 ~6:40 PM ET, `step3/occlusion_label_audit_v1/results.md`, validation, LLM on report text, 240
  cases, <$2):** FN (n 120): label wrong/mislocated 0.8% [0, 2.5] -> misses are model errors. FP (n 80): 57.5% wrong-segment (45; 43 with
  the neighbouring segment labelled >= 99%: 21 downstream non-filling, 18 upstream stump), 24% "critical stenosis" (median 95%), 1 true
  occlusion, 9 pure false alarms. PPV .659 -> relabeled .663; downstream masked .721; vessel level PPV .831 / sens .421. LCx worst (PPV .46,
  sens .17); PDA/PL sens 0. Recommendations: no relabel pass; mark downstream-of-occlusion segments not assessable; 1-segment tolerance
  in training; vessel-level metric; explicit >= 95 critical class; flag summary-only reports.
- **Robert ~6:45 PM ET Nov 22:** let V-JEPA 2.1 run 2 reach 35%; if the e32 rule fails, lower the anchor 1.0 -> 0.2 and resume (Amendment 3,
  pre-registered; `vjepa21_angio384/amend3.sh`, tmux vj21amend3 waits for the 35%-rule stop, edits the config, resumes, watcher with
  DECISION_EPOCH=-1; collapse stops never overridden). "Wait for V-JEPA 2.1, do nothing else" on GPU 0. Occlusion LABEL AUDIT approved:
  helper running `step3/occlusion_label_audit_v1/` (validation, report text via Fireworks, CPU). 2.2.0 deployed per Robert; pacs-ai session
  asked for the post-deploy check + v15 vs v19.2 report comparison.
- **V-JEPA 2.1 run 2 student probes (Nov 22 ~10:25 AM ET):** distal-4 r e2_s .137, e5_s .134, e10_s .137 (raw .137); teacher e10 .137;
  no collapse (video eff. rank 30.1 vs raw 28.4, cos .934). Stable but not moving from raw 2.1 (anchor w 1.0 + lr 5.5e-6). Per Robert's
  rule continue to the 35% decision (e32, ~Mon Nov 23 3 AM ET).
- **V-JEPA 2.1 run 2 Amendment 2 (Robert ~7:45 AM ET Nov 22):** teacher probes at e2/e5/e10 = raw 2.1 (.137, diff .000; teacher moved
  0.19%, student 0.62%, run-1 1.4%). Student (`encoder`) now probed too (tag r2e<N>_s, screen.py V21_KEY=encoder); 35% decision on the
  better of teacher/student. Backups `vjepa21_angio384/backup_amend2/`; watcher restarted.
- **v20 validation:** e0/e1/e2 imaged r .534/.535/.536, L .150/.152/.152 (v19 .537/.150; teacher mean .550/.173): distillation did not
  take hold; selected e1 (tie on r -> higher L), locked 6:23 AM ET Nov 22, test chain running on cuda:0 (~10 AM ET).
- **v20:** launched 2:49 PM ET Nov 21 (teacher check passed); e0 passes the gate vs v19 (validation); test read ~noon Nov 22.
- **V-JEPA 2.1 run 1 COLLAPSED (probe 10:15 AM ET Nov 21) -> stopped ~10:50 AM ET (Robert: stop + restart fixed).** Step-10k subset probe:
  distal-4 r -.023 / 17-seg .048 vs raw 2.1 .137 / .224, EJ-FT .254 / .403; cached features: mean cos between videos .994 (raw .929),
  eff. rank videos 8.3 (raw 28.4). Likely cause: context-loss ramp 500-2,000 (upstream 15k-30k) + re-initialised predictor heads.
  Orphaned workers killed; GPUs 1/3 free; v20 cache (cuda:0) untouched. Run-1 ckpts to be renamed angio384_run1_collapsed. Helper
  restarting run 2 (upstream lambda ramp, EMA .9999->1, anchor to frozen original 2.1, longer predictor warm-up, collapse metrics in
  log, probes at 2k/5k/10k with an auto-stop rule; Amendment 1 to prereg).
- **V-JEPA 2.1 probes every 10% (Robert 2026-11-21 ~9:25 AM ET):** `vjepa21_angio384/snapshot10.sh` (tmux vj21snap) copies latest.pth.tar
  to e<N>.pth.tar at completed epochs 18, 27, ..., 81 (e10 copied by hand 9:27 AM ET); watcher restarted with MIN_FREE_MB=6500 so the
  subset distal-4 probe (~35-40 min) runs on GPU 1/3 next to training (tiny test: 120 studies in 1.4 min, training unaffected).
  Results: `vjepa21_angio384/screen_results/`, log `logs/watcher.log`.
- **v20 chain:** teacher cache ~20 h (not 6-8) -> teacher check ~5:40 AM ET Nov 21 -> training launch ~7:15 PM ET Nov 21 -> end ~8 AM ET
  Nov 22 -> test read ~noon ET Nov 22. Deviations in `step3/v20_prep/implementation_notes.md`.
- **PACS-AI 2.2.0 image PUBLISHED (Nov 20 11:19 PM ET), NOT deployed:** heartwisehub/deepcoro-jepa:2.2.0
  @sha256:fdc6a670...8ae1; pacs-ai-backend master dde5109 (PR #510 admin-merged on Robert's instruction in the pacs-ai session;
  Jacques post-merge review pending); Actions run 44864673371; recorded in v19 release.json "image". 2.1.0 (v15) still live on MHI:
  deploy = Robert or Jacques runs deploy-model.sh on the MHI server (keep 2.1.0 stopped for rollback), then post-deploy check +
  today's v15 vs v19.2 report comparison. cardio-agent #661 (coronaryViews) still draft -> side check off until merged.
- **PACS-AI 2.2.0 draft PRs (Nov 20 ~11 PM ET):** pacs-ai-backend #510 (v19.2, occluded display > .50 epicardial + CTO/acute tag,
  CTO flag .1343, possible stent .0891, prox/mid LAD region, side check), cardio-agent #661 (coronaryViews). Parity on 24 studies:
  probs <= 5e-6, 5 occluded in 4 studies all CTO, 2 thrombus flips from the 0.40 override (by design); tests 172 pass. Not built
  (no Docker on host), not merged, not deployed: Robert approves in the pacs-ai session.
- **PACS-AI 2.2.0 (Nov 21):** not built yet (pacs-ai session, branch feat/jepa-2.2.0-v19, worktree /volume/pab-jepa-2.2.0, ~3-4 h of
  code/tests + build + parity + PR). It will ask Robert directly for force-merge/deploy and show the v15 vs v19.2 report comparison
  there (relayed approvals are information only). Stent annotation threshold re-derived on v19 e2 (`step3/v19_prep/stent_guard_v19/`,
  method reproduces v16 .0687 exactly): **0.0891** (95% spec, sens .436, PPV .486, AUROC .851); sent to pacs-ai.
- **v20 teacher screen (validation, 10:44 PM ET Nov 20, `step3/v20_prep/teacher_screen/`):** mean(v16, v17, v19) imaged r .550 (+.013
  [+.010, +.016] vs v19), 10 segs > .5, L .173 (+.023 vs v19), calcif/CTO micro .203/.182, pressure .775 (n.s.), post-PCI .831;
  occluded: keep v19's head (.460 > averages .43). **v20 APPROVED ~11:15 PM ET** (teachers v16+v17+v19; pressure distil w .5; release
  = imaged r OR lesions improve on test, rest kept). Prereg `step3/v20_prep/v20_prereg.md`, GO written, Notion 41f0855e...e340.
  Helper building teacher cache (tmux v20cache, cuda:0) -> teacher check -> smoke -> launch v20 / v20sup / v20watch / v20after.
- **v19.2 released (2026-11-21 early ET):** same weights, occluded display threshold 0.50 (PI choice on validation, 2026-11-20 22:31 ET);
  HF tag v19.2 = 6e192ebd (v19.1 / main untouched); test at 0.50: sens .340 [.296, .384], spec .997, PPV .626 [.565, .686]; dossier
  OVERALL PASS. pacs-ai session given GO for container 2.2.0 (v19.2 + LAD region + stent annotate + unseen-side guard; branch/PR for
  Jacques); post-deploy check = 5 occluded segments in 4 parity studies, all CTO.
- **Robert 2026-11-21:** (1) v20 teacher screen yes -> running (`step3/v20_prep/teacher_screen/`, validation only, CPU); (2) v20 = v19 +
  distillation to the winning model average if the screen wins (prereg draft to follow on Notion); (3) V-JEPA 2.1 ViT-L continued
  pretraining at 384 px on unlabeled angiograms -> helper setting up on EchoJEPA local branch feat/ra-vjepa21-angio384 (no push),
  prereg `step3/vjepa21_angio384/prereg.md`, tmux vj21a384 on cuda:1/3, ckpts /media/data1/models/VJEPA2_1/angio384_run1/;
  success = frozen bake-off probes (distal-4 r vs EJ-FT .261). GPU plan: cuda:0 reserved for v20, cuda:2 off-limits.
- **PACS-AI never got v16 (pacs-ai session, 2026-11-20 ~3:25 PM ET):** pacs-ai-backend master model-examples/DeepCORO-JEPA says
  container 2.1.0 = v15 (heartwise/DeepCORO_JEPA@ab6d12f, tag v15.1); no v16 PR/branch; v16 post_deploy.md PENDING. Earlier pacs-ai
  requests (2.1.0 report changes, 706686 export, Orthanc 468261) were never done. **Robert 2026-11-21: deploy v19 as 2.2.0 with
  occluded display threshold 0.50** (validation PPV .66, sens .35, spec .997). Helper making v19.2 (same weights, threshold .50,
  HF tag v19.2, parity, handoff update); then send handoff to pacs-ai session.
- **v19 RELEASED 2026-11-20 ~9:30 AM ET:** dossier `/media/data1/models/DeepCoro_Integrated/v19/` OVERALL PASS; weights sha 8af2e27a...7eed;
  HF heartwise/DeepCORO_JEPA branch v19 tag v19.1 (b10a7957; tag object 478991cc; main and v16.1 unchanged: v16.1 tag object 2cbe2987
  -> commit ac941871, same weights); code_v19 parity 24 test studies max 5e-6; Notion Models page updated; Slack DM Jacques
  p1795183479913249; Docker untested. PACS-AI 2.2.0 handoff `step3/v19_prep/pacs_ai_handoff.md` ON HOLD: occluded display PPV .18 at
  .227 (validation: 58% of flags < 70%); options .35 (PPV .41, sens .55) / .50 (PPV .66, sens .35, recommended) / .65 / "possible
  occlusion" wording -> Robert to choose. v16 stays live + frozen for VENTRIC-AI. Before/after figure in v19/explainability/
  before_after_v16_v19/.
- **v19 RELEASE APPROVED by Robert (chat "2", 2026-11-20 ~7 AM ET):** PI override of the pre-registered rule, occluded AUPRC as the
  endpoint (`step3/v19_prep/release_decision_v19.md`). Release helper running: dossier `/media/data1/models/DeepCoro_Integrated/v19/`,
  code_v19 (occluded columns + "100% (occluded)" display, threshold .22737), HF branch v19 / tag v19.1 (main untouched), Notion
  Models page, Slack DM to Jacques; PACS-AI 2.2.0 handoff note `v19_prep/pacs_ai_handoff.md` for the pacs-ai session.
- **v19 TEST READ DONE 2:24 AM ET Nov 20: RELEASE_RULE_NOT_MET** (`step3/v19_prep/release_rule_v19.json`). A: occluded AUROC .949
  [.938, .958] vs v16 P(CTO) .943 [.933, .954], paired +.005 [-.003, +.014] (CI not above) -> fail. B: CTO AUPRC .136/.172 vs v16
  .136/.175 (diff -.001 / -.003, CIs overlap) -> fail on the point reading. C kept: imaged r .543 vs .543, ICC .468 vs .471, macro
  .879 vs .880, lesions mean-6 .223 vs .229, pressure .705 vs .723 (-.018 [-.038, +.002]), post-PCI .819 vs .835 / hard .792 vs .793.
  Display: 74.9% of occluded shown "100% (occluded)" at 95.4% spec (v16 reads >= 99% in 4.8%). Post-hoc secondary (Robert:
  rare outcome -> AUPRC): occluded vs all <99% AUPRC .461 [.413, .513] vs v16 P(CTO) .384, +.077 [+.038, +.116]; vs severe .640 vs
  .523, +.117 [+.084, +.150]. Not released by the pre-registered rule; decision for Robert.
- **v19 occluded AUPRC (Robert asked 2026-11-20 ~12 AM ET: rare outcome, use AUPRC; post-hoc, validation, patient bootstrap 1000,
  script scratchpad occ_auprc.py reusing v19_score.py):** epicardial occluded vs all <99% (prevalence 1.4%, 635 pos): v19 e2 .460
  [.417, .505] vs v16 P(CTO) .395 [.357, .436], diff +.065 [+.029, +.100]; v16 % read .304. vs severe: .642 vs .543, +.098 [+.067,
  +.129]. e1: +.007 [-.024, +.038]. Branches (exploratory): .059 vs .049, n.s. Add occluded AUPRC to the v19 test report (secondary,
  not part of the pre-registered rule).
- **v19 APPROVED + LAUNCHED (Robert in chat, 2026-11-19 ~6:50 AM ET):** warm start v16 e2; display "100% (occluded)" + CTO/acute
  tag; train all segments, select on epicardial; % loss only < 99%. Prereg `step3/v19_prep/v19_prereg.md` (GO file written).
  Run `integrated_v19_occluded_v16e2_run1`, cuda:0, W&B 78768630, 3 x 4,000. Helper building v19sup / v19watch (started) and
  `after_epochs_v19.sh`: STARTED 7:10 AM ET (tmux v19after; selection -> V19_TEST_READ or V19_NO_TEST; then lock, validation display
  threshold, single test read, `release_rule_v19.json`). Pinned readings: post-PCI gate = auroc_all and auroc_hard CI overlap vs v16
  e2 (`fill_postpci_gate_v19.py`); CTO AUPRC "not lower" = point estimates macro and micro >= v16 (CI reading also recorded). VentricAI: helper running full v16 pre+post outputs (FFR/iFR, dominance, calls, flags) in
  `/media/data1/datasets/VentricAI/Rerun_v16_full_pre_post_20261119/` on cuda:1/3 (VentricAI session had not picked it up).
- **v18 RESULT (validation, 10:16 AM ET Nov 18): V18B_NEEDED.** Imaged r e0 .5322 (gate fail: pressure .776), e1 .5306
  [.5209, .5402] (passes; selected), e2 .5314 (gate fail: pressure .782 < v17 e2 .794 - .01); v17 e2 .5319. Selected e1 not
  above v17 -> no lock, no test read. Visibility AUROC .9995; L e1 .159; pressure e1 .791; distal-4 r e2 .390.
  **v18b launched 10:20 AM ET per Robert's Q1** (`GO_v18b`; negative_mask_weight 0; same warm start = locked v17 e2, seed 17):
  run `step3/integrated_v18b_sidegate_run1`, cuda:0, W&B 900eba9a; tmux v18b (launch), v18bsup (`supervise_v18b.sh`),
  v18bwatch (`epoch_watch_v18b.sh` -> `v18b_val_score_epoch*.json`, log `epoch_watch_v18b.log`). `v18_score.py` now takes env
  V18_RUN / V18_TAG (backup `v18_prep/backup_20261118/`). Selection for v18b: same section 4 gate; v18b competes because v18
  did not pass the improvement rule. **v18b automation started 10:36 AM ET: tmux v18bafter (`v18_prep/after_epochs_v18b.sh`, log
  `after_epochs_v18b.log`)**: selection on validation (`V18_TAG=v18b write_selection_evidence.py` -> `selection_evidence_v18b.json`;
  note `v18b_selection_note.md`); test read only if a passing epoch has imaged r > v17 e2 .5319, else V18B_NO_TEST stop. Clones:
  `*_v18b.*` in v18_prep, `integrated_v18b_curated_test_eval_v1/`, `lesions_v1/v18b_lesion_eval_v1/`, `r_icc_all_versions_v18b/`.
  Self-test on v18's numbers -> V18B_NO_TEST; with r .54 -> V18B_TEST_READ. Orig write_selection_evidence backed up.
  **v18b e0 (validation, 4:03 PM ET):** imaged r .5326 [.5232, .5418] (v17 e2 .5319, v18 e0 .5322), all-17 r .448, ICC .389,
  distal-4 .374, L .163, pressure .7831 -> gate FAILS on pressure by .0005 (needs >= .7836); visibility .9995. Epochs 1-2 decide.
  **v18b e1 (validation, ~9 PM ET Nov 18):** imaged r .5300 [.5197, .5395], L .158, pressure .7906 -> gate PASSES, but r is not
  above v17 e2 .5319, so it does not qualify for the test read on its own. Epoch 2 (training, ~10 AM ET Nov 19) decides.
  **v18b RESULT (12:46 AM ET Nov 19): V18B_NO_TEST.** e2 imaged r .5334, L .161, pressure .7831 -> gate fails (pressure). Selected e1
  .5300 <= v17 .5319 -> no lock, no test read. v18 and v18b both fail the improvement rule; side gating / visibility work (AUROC
  .9995) but stenosis r, lesions, pressure flat vs v17. Decision for Robert: v19 warm start = v16 e2 (deployed).
  **VentricAI v16 rerun DONE 9:20 PM ET Nov 18** (`/media/data1/datasets/VentricAI/Rerun_v11_deepcoro_v16`, pre-PCI only, 21,277
  studies): V11 refits with v16 AIS_sten70_prob_sum vs v8: all test deltas within +-.002 (n.s.). Post-PCI bags, FFR/iFR,
  dominance, calls and AIS_ffr/ifr flags NOT yet added (VentricAI session request pending).
- **Occlusion under-read (Robert 2026-11-18 ~10 AM ET, two live PACS-AI cases: LCx occluded, LAD occluded; "the model sees
  the thrombus but misses the occlusion"; case exports being saved to the NAS by the pacs-ai session, no new inference there).**
  Systematic on v16 validation: 1,139 segments labelled >= 99%: median read 45% (CTO, n 424), 50% (thrombotic, n 108), 42% (other
  100%, n 607); read >= 70% only 27-37%; < 50% in 51-57%; median P(CTO) .03-.08. Diagnostic running (`step3/occlusion_diag_v1/`,
  tmux `occdiag`, cuda:1): own-mask mass, own crops and attention for 150 occluded vs 150 severe (70-95%) main-vessel segments.
  **Result 9:21 AM ET (`occlusion_diag_v1/diag.csv`, v16 e2 eval, validation): mechanism confirmed.** Occluded vs severe medians:
  own-mask mass (max over views) 2.0 vs 7.4 (AUROC .72 inverted), own crops 1 vs 2 (no own crop 26% vs 15%), attention on own
  crops .26 vs .65. Occluded with no own crop read 39% vs 66% with crops; lowest mask tertile 38% vs 67%. Distal RCA 100% read 9.5%.
  P(CTO) separates occluded vs severe AUROC .80; logistic P(CTO) + mask deficit 5-fold AUROC .854 (screen, n 300).
  Research (4 agents) in `experiments/literature/occlusion_template/01-04_*.md`: template idea is new on X-ray; plan = normative
  per-segment reference by dominance/side/view from 0% segments, deficit + stump + late/opposite filling, tree propagation,
  explicit occluded head (hurdle/focal), display "100% (occluded)". Sampling risk: peak_s2 may drop late collateral filling.
  **Robert 2026-11-18 ~9:40 AM ET: next experiments target CTO detection + missing/occluded vessels while preserving all other
  performance (non-inferiority on r, lesions, pressure, post-PCI).** Step 1 started: `step3/occlusion_template_v1/` (helper agent;
  prereg first; frozen v16 features on 5,000 train + all val; template fit on train 0% segments; screen on validation vs P(CTO);
  peak_s2 vs uniform16 check; one GPU of 1/3). Then v19 = occluded head (pre-registered) if the screen wins.
  **Template screen RESULT 2:15 PM ET (`step3/occlusion_template_v1/results.md`; frozen v16 e2, 4,529 train / 4,232 val, CABG
  excluded 9%, epicardial; validation only).** Occluded vs severe (637 vs 3,430): P(CTO) .776 [.747, .801]; template-augmented
  logistic .906 [.893, .917] (+.130 [+.110, +.153], pre-registered success); GBM .920. Per vessel LAD .908 vs .765, LCx .847 vs .719,
  RCA .941 vs .861, PDA/PL .775 vs .472; per dominance R .916 / L .866 / mixed .884. At 90% spec flags 66% vs P(CTO) 49%.
  BUT post-hoc: v16 heads alone (P(CTO), P(thrombus), %, binary) .897 -> template adds only +.009 [+.005, +.014]; template alone
  .802; trained vs severe only, it loses on occluded vs all <99% (.904 vs P(CTO) .932) and on CTO labels. uniform16 = peak_s2 (no
  separation change). Stump flag 17% vs 6%. -> template = near-null as a feature set; next: occluded detector on v16 heads trained
  vs all segments (heads-only .945 vs .932), then v19 hurdle occluded head with non-inferiority guard.
  **v19 DRAFT pre-registration (3 PM ET, NOT approved):** `step3/v19_prep/v19_prereg_DRAFT.md`, Notion review page
  41c0855e87b68178a928f586afba73ef (occluded hurdle output + % loss only < 99% + P(CTO) <= P(occluded) + oversampling;
  4 questions for Robert). Nothing launched.
  **v19 code prepared 3:09 PM ET (default off; installed in live step3):** flags occluded_head, occluded_weight (1.0),
  occluded_focal_gamma (2), severity_loss_below_99_only, cto_le_occluded_weight, occluded_oversample; files and backups in
  `v19_prep/backup_20261118/` (+ installed_SHA256SUMS). `default_equivalence.json` ALL_BIT_IDENTICAL (908 keys, v16 e2 and v18b e0
  forwards); `v19_smoke.log` SMOKE_DONE (12.7 GiB, all finite, >= 99% labels get no % gradient). `launch_v19.sh DEVICE v16e2|v18b`
  refuses without v19_prep/GO. `v19_score.py` reproduces the screen (P(CTO) .933 vs all, .778 vs severe). Not done: v19 watcher /
  after-epochs automation, "100% (occluded)" display. v18b's running source snapshot unchanged.
  Robert ~9:45 AM ET: template strictly dominance-specific; proof of concept on epicardial vessels first (LM, LAD, LCx, RCA,
  PDA/PL per dominance; side branches exploratory only); grafts / CABG studies excluded. Sent to the helper before its prereg.
- **V-JEPA 2.1 frozen bake-off DONE 2026-11-18 ~9:05 AM ET (`step3/vjepa21_bakeoff/results.md`, prereg first; validation only;
  ~3 GPU-h on cuda:1/3): DECISION per goal.md rule: DON'T SWITCH.** Distal-4 r (frozen attention probe): EJ-FT (our stenosis-
  fine-tuned EchoJEPA, the DeepCORO-JEPA ancestor) .261 [.238, .282]; V-JEPA 2.1 ViT-L 384 .175 [.161, .190] (-.085 [-.103,
  -.067]); 2.1 at 224 .172; our SSL-only EchoJEPA angio ckpt .116. 17-seg r .414 / .273 / .267 / .214. Distal mask Dice (linear
  probe): 2.1-384 better (ARCADE .214 vs .093, MHI .098 vs .033), equal at 224 -> gain from the 384 token grid. Non-preregistered
  note: SSL vs SSL, 2.1 beats our SSL EchoJEPA by +.059 [+.045, +.074]; EJ-FT's lead comes from supervised stenosis fine-tuning.
  Weights `/media/data1/models/VJEPA2_1/vjepa2_1_vitl_dist_vitG_384.pt` (sha 7ea9b7cb..., facebookresearch/vjepa2 MIT repo).
  Feature cache 116 GB in `vjepa21_bakeoff/cache/` (deletable).
- **V-JEPA 2.1 (Robert 2026-11-18 ~7:30 AM ET: "I like that ... do that next").** We use EchoJEPA ViT-L (V-JEPA 2-based, lab
  echo + angio pre-training), not 2.1. Agreed plan: (1) frozen bake-off EchoJEPA-L vs Meta V-JEPA 2.1 ViT-L, validation only,
  switch rule from goal.md (2.1 distal-4 r > EchoJEPA + .03) -> helper agent started ~7:35 AM ET (`step3/vjepa21_bakeoff/`,
  prereg first, weights to `/media/data1/models/VJEPA2_1/`, GPU 1 / 3 only); (2) if it wins or is close: continued 2.1-style
  pre-training from our angio checkpoint on ~500k unlabeled angiograms (EchoJEPA session; `/volume/EchoJEPA/app/vjepa_2_1`), not
  from scratch; (3) v19 = integrated model on the new encoder, pre-registered.
- **v18 epoch 1 (val, 5:05 AM ET): gate PASSED** (pressure .791 >= .784): imaged r .531 [.521, .540] (v17 e2 .532), L .159,
  visibility AUROC .9995. Note for the v18b rule: imaged r is still not above v17 e2 (.5306 vs .5319); epoch 2 decides.
  Post-PCI e0 (val, gating on): treated AUROC .809 (v17 e2 ref), treated >= 50% after PCI 6.7%.
- **v18 epoch 0 (val, 12:14 AM ET Nov 18): gate FAILED on pressure** (`v18_prep/v18_val_score_epoch0.json`): imaged r .532
  [.523, .541] (v17 e2 .532, v16 e2 .537), L .161 (v17 .167), **pressure .776 < v17 e2 .794 - .01**, visibility AUROC .9995
  (>= .99). All-segment r .447 (v17 .504) is expected: unseen-side cells (11.7% of validation cells) now get the 'not imaged'
  output instead of a guess; imaged-segment r is the pre-registered measure. Epochs 1-2 to come.
- **v17 TEST DONE 2026-11-17 7:58 PM ET (epoch 2, read once): release rule formally MET, but no meaningful gain over v16;
  **Robert ~8:30 PM ET: keep v16 deployed; v17 archived as a research checkpoint (v18's warm start), no release.** Paired v17 - v16: r +.003 [-.003, .010] (all), +.003 [-.003, .011] (imaged);
  ICC -.003 [-.008, .003]; branch-6 r +.002 [-.009, .015]; macro 17 +.002 [-.002, .006]; pressure prox/mid -.016 [-.045, .013]
  (v17 .707 [.642, .776], FFR .754, iFR .693); lesions mean-6 .2265 vs .2291, -.003 [-.019, .015] (calcif .129 / .193: macro
  above the .125 bar for the first time, micro below .203; thrombus .409 / .316 vs bar .410 / .305; CTO .138 / .174 vs
  .139 / .201); post-PCI treated AUROC .823 vs v16 .835, -.011 [-.019, -.004] (worse), treated >= 50% after PCI 6.9% vs 7.7%
  (-.009 [-.022, .006]). Rule (v17_prereg section 5): pressure CI overlaps (yes), r CI overlaps + branch-6 point above (yes,
  .4295 vs .4271), lesions CI overlap (yes), post-PCI >= 50% rate not worse (yes). The validation pressure gain (+.040) did
  not replicate (as with v15). **v18 launched automatically 7:58 PM ET** on cuda:0 (`integrated_v18_sidegate_run1`, side
  gating + CTO collateral + visibility .5 + negative mask .1, peak_s3, seed 17; supervisor tmux `v18sup`). **Step-500 screen
  PASSED 8:16 PM ET** (peak 13.95 GiB, 0 non-finite; ~30 studies/min). Scorer `v18_prep/v18_score.py` (gate: imaged r CI overlaps
  or above v17 e2, L CI overlaps v17 e2, pressure >= v17 e2 - .01, visibility AUROC >= .99; selection = max imaged r) + watcher
  `v18_prep/epoch_watch.sh` (tmux `v18watch`). **v18 test chain prepared (helper agent ~10:20 PM ET):** found that
  sides did NOT reach inference in the frozen predict / postpci / eval_post_rows entrypoints (gating would be silently off);
  minimal default-off fix (backups `v18_prep/backup_20261118/`, CPU proof `entrypoint_side_equivalence.json` ALL_CHECKS_PASSED;
  v12-v17 unchanged). Scripts: `v18_prep/{run_test_chain,resume_test_chain,after_epochs,write_selection_evidence,
  fit_visibility_threshold,postpci_test,lock_guard}`, `integrated_v18_curated_test_eval_v1/` (+ unseen_side release metric),
  `lesions_v1/v18_lesion_eval_v1/`, `r_icc_all_versions_v18/`. Automation tmux `v18after` started ~10:25 PM ET: after 3 scored
  epochs -> selection -> V18B_NEEDED stop if the v18b condition holds, else protocol + lock + single test read.
- **v17 TEST, preliminary (6:25 PM ET; benchmark + r/ICC + pressure; lesions / post-PCI / paired pending):** macro .881 (v16 .881),
  r 17 .523 (v16 .520), ICC .440 (.443); imaged r .547 (v16 .543, v13 .547), imaged ICC .468, imaged segments > .5: 9 (v16 10);
  branches dLCx +.038, Bx +.034, D1 / D2 +.01, OM +.007; dLAD -.036, PDA -.021. **Pressure prox/mid .707 [.642, .776] (v16 .723,
  v12 .721): the validation gain (+.040) did NOT replicate on test**; FFR .754 (best), iFR .693. Release rule so far: pressure CI
  overlaps v16, r CI overlaps, branch-6 mean +.003 -> pending lesions / post-PCI.
- **v17 epoch 2 (val, 4:35 PM ET): gate passed; SELECTED and LOCKED 4:41 PM ET** (`v17_prep/selection_evidence.json`): r .504,
  imaged r .532, ICC .421, L .167, **pressure .794**; selection score e0 1.385 / e1 1.650 / **e2 1.695** (rule: mean of
  (r - .509)/.01 and (P - .754)/.01). Single test read running on cuda:0 since 4:41 PM ET (`v17_prep/test_chain.log`); then v18
  launches automatically (`after_epochs.log`).
- **v17 epoch 1 (val, scored ~12:40 PM ET): GATE PASSED, current leader.** r .508 [.498, .518], imaged r .536 (8 > .5), ICC .428,
  L .170, **pressure .788**; selection score 1.65 (e0 1.385). Post-PCI val (vs v16 e2): treated read >= 50% after PCI e0 6.2%,
  e1 7.1% (v16 e2 7.9%); treated AUROC .822 / .824 (paired vs v16 e2 -.008 / -.006). **Automation (tmux `v17after`,
  `v17_prep/after_epochs.sh`, log `after_epochs.log`):** wait for epoch 2 score + run complete -> selection evidence -> protocol
  -> lock -> single test read (`run_test_chain.sh`) -> GO -> `launch_v18.sh` (v18 Amendment 1).
- **v18 code READY (helper agent, ~8:45 AM ET Nov 17; not trained):** side gating (A), CTO collateral path (B), visibility head
  (C), negative mask loss (D), all default-off; backups `v18_prep/backup_20261117/`; default path reproduces v17 bit for bit
  (426 / 426 outputs; GPU gradients within run-to-run noise). Side audit 1.1% disagreement (2 / 189; stop rule 5%) -> PASS.
  Smoke (cuda:3, from v16 e2): wrong-side attention exactly 0, CTO path gradient, D reaches decoder adapters, peak 12.3 GiB.
  `v18_prep/launch_v18.sh` refuses without the v17 lock + `v18_prep/GO`. **Robert ~9:05 AM ET (v18 Amendment 1): weights visibility .5 / D .1, encoder path OK, start automatically after the
  v17 test read.** Were open: loss weights
  visibility .5 / D .1 (not numerically pre-registered); D's gradient also reaches the 6 trained encoder blocks (prereg said
  decoder adapters only; adapters-only needs a second decoder pass); wrong-side mask probability is already .1-.8% at v16, so
  D may change little. Deploy needs: model code port + per-run side input from PACS-AI + visibility outputs / thresholds.
- **v17 epoch 0 (val, scored 8:40 AM ET; `v17_prep/v17_val_score_epoch0.json`): GATE PASSED.** r .508 [.498, .518] (v16 e2 .509),
  imaged r .535 (v16 e2 .537; 8 vs 9 segments > .5), ICC .423 (v16 .433), L .168 [.154, .197] (v16 .163), **pressure .784**
  (FFR .795, iFR .781; v16 e2 .754, v13 .742) -> best validation pressure so far; selection score 1.385. Imaged per-segment
  vs v16: OM2 +.017, Bx +.022, dLAD +.008; mid LCx -.026, dist LCx -.018, OM1 -.018, D1 -.011. Note: validation labels are
  the original (unrepaired) labels, so arm A gains on branches cannot show here. Scorer bug fixed before this score:
  my edit had dropped icc(); restored and epoch 0 scored by hand (the watcher continued with post-PCI and epochs 1-2).
- **v18 pre-registration APPROVED by Robert 2026-11-17 ~7:49 AM ET** (Notion answers: D yes, then a variant without D if it
  does not improve; CTO collateral path yes; low visibility shown as "not well seen" in grey; no other exceptions) ->
  `step3/v18_prep/v18_prereg.md`; runs after v17 is locked and tested. Was the DRAFT: `step3/v18_prep/v18_prereg_DRAFT.md`; Notion review page
  with answer boxes Q1-Q5 for Robert: https://app.notion.com/p/41b0855e87b6811a8617f8484a69c750 (read answers there) = side-gated
  attention in `_pool_study` (wrong-side instances masked), CTO collateral path ungated, per-segment visibility output
  (Robert's "negative values"), optional negative mask supervision on the decoder; selection on imaged segments.
- **v17 chain 11:40 PM ET:** extraction complete 20,501 / 20,501 (0 failures; the resumed run logged to resume.log, so the
  completion line was copied to run.log by hand at 11:36). Full cohort: 7,370 repairs (D1 2,241, OM1 1,582, D2 1,356, OM2
  975, PL 581, PDA 475, dLAD 94, dLCx 46, Bx 20); side counts as Amendment 3. **Final 50-repair check PASSED: 3 / 50 wrong
  (6%)**, all value-without-number cases (`v17_prep/repair_check/verdict.json`). Teacher cache (peak_s3) running on cuda:0/1/3,
  7,512 rows (`v17_prep/cache_shard{0,1,2}.log`), then teacher check, smoke, launch (tmux `v17chain`, `after_extract.log`).
- **v17 Amendment 3 (Robert ~9:45 PM ET): side-aware supervision** in `cohorts/curated_v17/build.py`; in train rows, a side
  with no run in the bag gets no stenosis / anchor / calcif / thrombus / procedure supervision (and no LAD pressure without a
  left run); CTO kept; PDA / PL by dominance. Train rows: both sides 25,756, left only 5,686, right only 2,927, unknown 114.
  Goal accounting (goal.md): per-segment r goal on imaged segments from v17 on. Selection of 3 / 41 series was correct
  (same-day repeat, Robert). v18 to draft: side-gated attention + per-segment visibility output.
- **2.1.0 is LIVE (seen by Robert ~9:20 PM ET in the viewer).** Issue: a run with only 3 of 41 series, all Left Coronary,
  reported MID RCA 65% (crop on catheter-tip contrast, video 2 frame 1). The model outputs all 17 segments regardless of
  which side is imaged. Sent to the pacs-ai session (proposal; confirm with Robert): fix series selection (both sides,
  up to 12), and mark segments of a side with no run as "not assessed".
- **v17 Amendment 2 (Robert ~9:50 PM ET, in v17_prereg.md):** bifurcation wording -> side branch gets the parent grade (final;
  supersedes his earlier "no repair"); skip non-stenosis evidence (spasm/nitro, iFR/FFR, embolism, dissection, stent, perte...);
  left posterolateral = posterolateral. Final check rule fixed in `v17_prep/score_repair_check.py`. teacher_check.py now uses
  the v16 Amendment 1 rule (pressure eval-mode). **Automatic chain** tmux `v17chain` = `v17_prep/after_extract.sh` (log
  `after_extract.log`): wait FULL_EXTRACT_DONE -> build -> new 50-repair sheet + LLM judge -> verdict.json (stop if > 20% wrong)
  -> plan_preview -> peak_s3 teacher cache (up to 3 GPUs, never GPU 2) -> rebuild -> teacher check -> smoke -> launch_v17.sh.
- **9:00 PM ET extraction resumed** (Robert raised the limit; tmux `v17extract` = `label_v17_full/wait_and_resume.sh` ->
  run_full.sh; 0 failures; ETA ~12:30 AM ET). **Repair check (section 3c) on the 8,105 extracted so far** (2,863 repairs; 50
  stratified, `v17_prep/repair_check/`): LLM judge 43 right, 6 wrong (12% < 20% stop line), 1 unclear; errors include 90%
  repairs on segments not supported (PL not mentioned; dist LAD spasm resolved with nitro) and D2 70% that belongs to OM2.
  Waiting for Robert's spot-check (`repair_check_50_llm_judged.csv`, reviewer_verdict column); proposed fix: drop repairs
  >= 70% unless the evidence quote names the segment.
- **2026-11-16 ~8:55 PM ET Fireworks suspended AGAIN (HTTP 412, monthly spending limit) during the v17 extraction:** 8,105 /
  20,501 train reports extracted (kept in `v17_prep/label_v17_full/extract.jsonl`, null rows removed; resumable: rerun
  `label_v17_full/run_full.sh`). tmux `v17extract` stopped. Needs Robert to raise the Fireworks limit / pay.
- **v17 APPROVED 2026-11-16 ~4:00 PM ET** (Robert: arms A + B + C, full reasoning) -> `step3/v17_prep/v17_prereg.md`.
  Running: label extraction over 20,501 train reports (tmux `v17extract`, `v17_prep/label_v17_full/run_full.sh`, 32 workers,
  ~70 reports/min, ETA ~9 PM ET; retries null rows up to 3 passes). Next: build repaired labels (arm A), 50-pair hand-check
  (stop if > 20% wrong), post-PCI relabel (arm C), peak_s3 teacher cache (arm B), smoke, launch.
- **v17 code + cohort READY (helper agent, ~4:30 PM ET):** default-off weight / one-sided options in integrated_losses,
  batching, data, train, launch (backups + SHA256SUMS `v17_prep/backup_20261116/`; defaults reproduce v12-v16 bit for bit,
  38 / 38, `default_equivalence.json`); `cohorts/curated_v17/build.py` (arm A repairs weak segments label 0 -> LLM value,
  weight .5, train only; arm C one-sided flags on 10,515 '::post' segments, values from curated_v15 treated_segments_v15);
  `v17_prep/{repair_check.py, launch_v17.sh (refuses until extraction / teachers / checks / smoke pass), cache_teachers.py,
  teacher_check.py, plan_preview.py, v17_smoke.py}`. Dry run on 599 extracted: 190 repairs (D1 52, OM1 39, D2 33, OM2 29),
  median 30, 91 >= 50%; smoke PASS (peak 13.1 GiB). **Robert ~4:40 PM ET (Amendment 1 in v17_prereg.md): anchor OFF on repaired segments (build.py sets {g}_anchor NaN); mild value stays 30.** Was open: (1) v16 anchor (weight 3) to
  teachers trained on old labels counteracts repairs -> propose anchor off on repaired segments (amendment); (2) 52% of
  repairs = 30 ("peu sévère"), structured scale uses 20 for "< 30%" -> propose map to 20.
- **2026-11-16 ~3:50 PM ET Robert chose:** v17 arms A + B + C (no D); test reasoning-off before the extraction spend; 2.1.0
  stent guard, then on the validation numbers "annotate, don't hide" (threshold .0687, `v16_prep/stent_guard_v1/`; spec sent to
  the pacs-ai session; culprit rule NOT included). Reasoning test on the 200 audit reports: none = 467 output tokens/report but
  extra lesions only 18.5% true (rejected); low = 3,028 tokens, 98.7% agreement, extras 67% true; full = 4,856 (best).
  Recommendation in the v17 draft: full reasoning (about 166M output tokens).
- **Post-PCI over-read report (Robert 2026-11-16 ~3:35 PM ET, PACS-AI result 706686, v15 / 2.0.0):** prox + mid LAD ~50% on
  post-PCI runs that look excellent. Known behaviour: v15 trained with post-PCI rows (20% of visits, relabelled targets) but
  test treated segments still read 23.5% on average after PCI, >= 50% in 9.5% (v16 23.1%, 7.7%); hard post-PCI AUROC ~.5 (cannot
  tell real residual from a good result). Asked the pacs-ai session for the request's input list / predictions / DICOMs to
  rerun v15 and v16 per video and per subset (mixed pre+post bag suspected). Possible guard: expose the procedure head's stent
  probability and mark stented segments "post-PCI, not graded" in the report.
- **Frame-sampling screen (validation only, no training, no test), started 2026-11-16 ~2:55 PM ET** after Robert asked
  about better / peak-contrast frames (peak_s2 = dye-peak window is already used since v4; the helper sent to Jimmy uses the
  same indices). v16 e2 on the 276 val studies with LAD FFR/iFR; peak_s2 vs peak_s3 vs peak_s4 (same peak, wider window,
  16 frames, 2 passes). `step3/v17_prep/frame_screen_v1/` (tmux `framescreen`, cuda:0); new default-off samplers in
  `integrated_data.clip_indices`. Any win would go into the next training run, not change v16's test inputs.
  **Result 3:30 PM ET** (`frame_screen_v1/summary.json`; 295 prox/mid measurements, 137 abnormal): peak_s2 .7543 (reproduces
  the e2 gate value exactly), **peak_s3 .7759** (FFR .795, iFR .777; vs s2 +.022 [-.002, .044]), peak_s4 .7740 (+.020 [-.010,
  .046]); stenosis r on the same 276 studies .471 / .466 / .466. Inference-only on a model trained with s2: suggestive, CI
  touches 0 -> candidate input change for v17 (train with peak_s3; check stenosis r on full validation first). No test read.
- **v16 TEST READ DONE 2026-11-16 2:36 PM ET (epoch 2, read once): RELEASE RULE MET (v16_prereg.md section 6). Deployment
  = Robert's decision (not done).** Test 3,194 studies / 2,941 patients, curated bags as v15.
  | Model | macro AUROC 18 | 17-seg r [95% CI] | ICC 17 [CI] | prox/mid LAD pressure [CI] (270) |
  |---|---|---|---|---|
  | CLIP | .850 | .333 | .190 | n/a |
  | EchoJEPA | .851 | .449 | .300 | n/a |
  | v4 / v6 | .887 / .889 | .474 / .513 | .404 / .426 | n/a |
  | v12 | .884 | .519 [.507, .530] | .465 [.453, .476] | .721 [.654, .785] |
  | v13 | .885 | .521 [.510, .533] | .461 [.449, .473] | .689 [.624, .756] |
  | v15 (deployed) | .877 | .508 [.495, .519] | .438 [.426, .449] | .674 [.605, .737] |
  | **v16 e2** | **.881** [.874, .889] | **.520** [.508, .532] | .443 [.432, .454] | **.723** [.655, .788] (FFR .749, iFR .715) |
  Paired (`v16_prep/paired_test/`): pressure v16 - v15 **+.049 [.019, .081]**, - v13 +.034 [.004, .066], - v12 +.002 [-.034, .034];
  r v16 - v15 +.012 [.008, .016], - v13 -.002 [-.008, .004]; ICC v16 - v15 +.006 [.002, .009], **- v13 -.018 [-.023, -.013]**;
  macro17 v16 - v15 +.003 [.000, .006], - v13 -.003 [-.006, .001]. Distal-4 r .41 / .32 / .55 / .47; 9 / 17 segments > .5.
  Lesions AUPRC macro / micro (bar = EJ B .125/.203, .410/.305, .139/.201): calcification .123 / .189 (no); **thrombus .417 / .334
  (both above the bar, first time)**; CTO .136 / .175 (no); mean of 6 .229 vs v15 .222, +.007 [-.003, .017].
  Post-PCI treated AUROC .835 vs v15 .840, -.005 [-.011, .000]; untreated change 6.2 vs 6.6 points (better).
  Release rule: pressure paired CI vs v15 > 0 (yes) and CI overlaps v12 (yes); stenosis r and macro CIs overlap v15 (yes, higher);
  lesions mean-6 CI overlaps v15 (yes). Goal targets still unmet: pressure .723 < .75; r > .5 on 9 / 17 segments; calcification
  and CTO bars. Files: `integrated_v16_curated_test_eval_v1/`, `r_icc_all_versions_v16/`, `lesions_v1/v16_lesion_eval_v1/score_test`,
  `v16_prep/v16e02_test_postpci_score.txt`.
- **2026-11-16 ~11:38 AM ET server reboot** killed all tmux sessions mid-chain (predictions, benchmark, r/ICC were already
  complete; lesion extraction stopped at 2,400 / 3,321, parts kept). Resumed 12:23 PM ET with `v16_prep/resume_test_chain.sh
  cuda:3` (tmux `v16test`; remaining steps only: lesion extract resume -> post-PCI test -> finish.sh -> paired tests).
  Epoch 2 post-PCI validation read had finished before the reboot (`v16e02_val_postpci_score.txt`).
- **Running / state (2026-11-16 9:05 AM ET): v16 EPOCH 2 LOCKED; single TEST read running** (tmux `v16test`, cuda:3,
  `step3/v16_prep/run_test_chain.sh`, log `v16_prep/test_chain.log`). Training finished ~7:10 AM ET (peak 14.7 GiB, no
  non-finite loss). Selection (`v16_prep/selection_evidence.json`, `write_selection_evidence.py`): all 3 epochs pass the gate;
  max pressure e2 .754 vs e0 .753 tie (< .005) -> higher r e2 .509 vs .506 -> **epoch 2** (sha 060312003600...). Protocol
  `step3/integrated_final_eval_protocol_v16_v16_curated` (16 GiB / 6 h budget as v15); lock
  `step3/integrated_v16_curated_test_eval_v1/validation_selection.json`. Earlier state:
- **v16 TRAINING since 8:27 PM ET Nov 15** (cuda:0, `step3/integrated_v16_distill_run1`,
  W&B mhi_ai/deepcoro-segmentation run e1e26b02, supervisor pid 166701 -> `v16_prep/supervise.log`). v16, APPROVED by Robert ~4:40 PM ET (teacher = mean of v12 + v13 + v15; anchor weight 3).
  All in `experiments/step3/v16_prep/`:
  - Teacher cache DONE ~7:50 PM ET (`teacher_cache/shard_{0,1,2}.parquet`); cohort `cohorts/curated_v16` built: 7,558 / 7,558
    planned rows have teacher outputs, 0 missing, 0 failed.
  - Chain bug fixed ~7:59 PM ET: `after_cache.sh` waited on `pgrep -f v16_prep/cache_teachers.py`, which also matched the tmux
    server's command line, so it never advanced; now `pgrep -f "^python v16_prep/cache_teachers.py"`; chain restarted.
  - **Screen (a) FAILED, 8:05 PM ET, v16 NOT launched** (`teacher_check.json`): training-mode v15 e1 vs cache on 200 rows:
    severity r .994, lesion logits 1.000, **pressure logits .9492 (threshold > .95)**. The pressure head has Dropout(0.2)
    (`integrated_model.py:286`). Diagnostic DONE 8:24 PM ET (`teacher_check_diag.py` -> `teacher_check_diag.json`):
    eval-mode v15 e1 vs cache r 1.000, max abs diff 0 (cache exact); train-mode vs cache .949 / .950 (two dropout seeds);
    train-mode vs train-mode .903 (dropout noise floor); mean of 2 train passes vs cache .973; FFR .934, iFR .955.
    => the failure is dropout noise in the pressure head, not a cache or train/eval bias. The check as written cannot pass
    for pressure. Robert ~8:30 PM ET: "Amend and launch" -> Amendment 1 in `v16_prereg.md` (pressure judged eval-mode vs cache,
    1.000). `resume_after_check.sh` (tmux `v16chain`): smoke PASSED (all terms finite, peak 12.8 GiB), LAUNCHED 8:27 PM ET.
    Config verified: anchor 3.0, pressure_distill .5, lesion_distill 1.0, encoder_lr 2.5e-6, 3 epochs, seed 16, curated_v16.
    **Step-500 screen PASSED 8:47 PM ET**: peak 13.7 GiB (cap 20), 0 non-finite losses (loss_recent 3.04 at study 500).
    Speed ~500 visits / 19 min -> ~2.5 h per epoch plus validation; epoch 0 validation expected ~11:30 PM ET.
    **Epoch 0 (val, 4,647 studies; `v16_prep/v16_val_score_epoch0.json`), GATE PASSED 12:40 AM ET Nov 16:**
    | Model (val) | 17-seg r [95% CI] | ICC | distal-4 r | L [95% CI] | prox/mid P (295) |
    |---|---|---|---|---|---|
    | v16 e0 | .506 [.496, .517] | .426 | .434 | .162 [.147, .190] | **.753** |
    | v13 e0 | .506 [.495, .516] | .447 | .439 | .134 [.124, .159] | .742 |
    | v15 e1 (deployed) | .500 [.489, .510] | .428 | .434 | .158 [.145, .187] | .744 |
    | v12 e1 | .508 [.498, .518] | .453 | .434 | n/a | .734 |
    | v16 e1 (4:50 AM ET) | .507 [.496, .517] | .432 | .435 | .161 [.146, .189] | .746 |
    | v16 e2 (9:00 AM ET) | .509 [.499, .519] | .433 | .437 | .163 [.148, .192] | .754 |
    Epoch 1 also passes the gate (P .746 >= .744); provisional leader e0 (P .753 vs .746, gap .007 > .005 tie margin).
    Gate e0: r CI overlaps v13 e0 (yes), L CI overlaps v15 e1 (yes), P >= v15 e1 (.753 >= .744, yes). Not a selection yet
    (epochs 1, 2 to come; rule = max P among passing, ties < .005 -> higher r).
    Fix 12:40 AM ET: `epoch_watch.sh` picked cuda:0 (the training GPU; its threshold was < 30 GB used on 48 GB cards) for the
    post-PCI read; stopped, rerun on cuda:1 (tmux `v16pp0`); picker now excludes GPU 0 and requires < 2 GB used; watcher
    restarted for epochs 1-2 (`EPOCHS='1 2'`). Training was not affected (epoch 1 running).
    **Test chain prepared, NOT run** (~5:00 AM ET Nov 16): `step3/v16_prep/run_test_chain.sh DEV` (+ `lock_guard.py`,
    `integrated_v16_curated_test_eval_v1/`, `lesions_v1/v16_lesion_eval_v1/`, `r_icc_all_versions_v16/`, `v16_prep/postpci_test.sh`,
    `v16_prep/paired_test/`). Every script refuses without the lock. Lock steps after epoch 2 scores: (1) write
    `v16_prep/selection_evidence.json` (selection_rule = run_config authorized_variant.selection_rule verbatim, selected_epoch,
    per-epoch scores) as v15; (2) `infer_integrated_frozen_bags.py prepare --run integrated_v16_distill_run1 --bags
    curated_test_bags_v1/bags.json --bags-kind curated --out integrated_final_eval_protocol_v16_v16_curated`; (3) `lock-selection
    --protocol .../protocol.json --out integrated_v16_curated_test_eval_v1/validation_selection.json --rule-evidence ...`;
    (4) `tmux new -s v16test 'V16_EPOCH=NN bash step3/v16_prep/run_test_chain.sh cuda:3'`.
    Post-PCI e0 (val, reported only; `v16_prep/v16e00_val_postpci_score.txt`, paired vs v15 e1): AUROC all .832
    [.818, .845], d -.006 [-.011, -.001]; hard .817, d -.006 [-.018, .007]; untreated |delta| 5.8 (d -.37, better).
  - `v16chain` = `after_cache.sh` (log `after_cache.log`) stopped at TEACHER_CHECK_FAILED. Remaining steps if resumed:
    `v16_smoke.py`, `launch_v16.sh DEV` into `step3/integrated_v16_distill_run1`, `supervise_v16.sh` (IO-gated auto-resume).
  - `v16watch` = `epoch_watch.sh` (log `epoch_watch.log`): after each epoch's validation, `v16_score.py E` (gate + per-model CIs ->
    `v16_val_score_epochE.json`) and `postpci_val.sh`. Selection rule and test/release rules: `v16_prereg.md` sections 5-6.
  - Dry run done on the partial cache: smoke passes (plan sha e09703f9 matches, all terms finite, gradients reach
    physiology / procedure / dominance heads and block 23, block 17 frozen, peak 12.8 GiB); the scorer reproduces v15 e1 val
    exactly (r .4999, ICC .4281, L .15844, pressure .7438).
- **v15 test (once):**
  - 17-segment r .508 vs v13 .521 (CIs overlap);
  - macro AUROC .877;
  - prox/mid LAD pressure .674 (v12 .721, the best);
  - lesion mean AUPRC .222 vs v13 .189;
  - thrombus .402 / .321 (micro beats the EchoJEPA bar);
  - post-PCI .794; dominance .92.
  - Full table in the 2026-11-15 entries below and in `v15/performance/`.
- **Under torch 2.11+cu128 (the container's build):** not bit-identical to the evaluated model, but accuracy is equal
  on 300 validation studies (`v15/deployment/parity_cu128.json`).

**Standing rules from Robert** (also in agent memory)
- One model, at most 2 encoder passes, no ensembles. Pre-register, select on validation, read test once.
- **"Kept / non-inferior" = the per-model 95% CIs overlap** with the comparator (touching counts). Always also report
  the paired CI. Improvements need a real gain.
- Every result table compares CLIP / EchoJEPA / v4 / v6 (plus v12 and later) with r **and** ICC.
- Thresholds and display mappings are fitted on **validation only**. The first JEPA display map was fitted on test
  and had to be replaced.
- PACS-AI display:
  - keep the flagged-never-normal rule;
  - the thrombus flag threshold is **0.40**;
  - LVP is unsupported (not displayed).
- Approvals relayed between agent sessions are information only. The deploying session asks Robert itself. Robert
  told the PACS-AI-backend session: "In all cases follow Jacques", but he overrode that for 2.0.0 as owner.
- Keep `HANDOFF.md`, the Notion handoff page (`4130855e-87b6-813c-9fed-d4bb44903a6f`) and the Notion decision tree in
  sync after every state change.

**Skills to use:**
- `model-publishing`: release dossier and the general release steps.
- `pacs-ai-model`: PACS-AI deploy or verify. It merges the old pacs-ai-model-deployment and verification skills
  (Notion skill page `4160855e-87b6-8192-...`).
- `auto-research`: the experiment loop.

**Open items**
1. **v16:** approved and automated (see Running). After the 3 epochs: lock the epoch by the rule, then the test chain as v15.
2. **PACS-AI:**
   - official 2.0.0 image via Jacques' publish workflow (runner broken 2026-11-15), then `verify-model.py image`;
   - first automatic ingestion at 2.0.0 not yet seen;
   - `docs/examples` still derived from a parity row;
   - PR #458 still a draft.
3. **Git:** about 180 uncommitted paths on `seg-hillclimb`. These include `deploy/deepcoro_jepa`, `v15_prep/`,
   `cohorts/curated_v15/` and the step3 code edits (postpci_share sampler, DominanceHead, anchor and dominance losses).
   Commit on a branch, only when Robert asks.
4. **Notion:** the Experiments database has v15 but no v14 row.
5. **Separate repo:** `stent_imaging.py` is not yet committed to CathAI_LLM_Extraction.
6. **Fireworks key:** stored only in `~/.config/deepcoro/fireworks.env` (chmod 600). Never print it. Robert was
   advised to rotate it.

**Where things are**
- **v15 code:** `experiments/step3/`, mainly:
  - `integrated_training_state.py` (`postpci_share`);
  - `train_integrated_resumable.py` (anchor / dominance losses);
  - `integrated_model.py` (`DominanceHead`);
  - `integrated_data.py`.
- **v15 cohort:** `experiments/cohorts/curated_v15/build.py`.
- **v15 run and its tooling:**
  - run: `step3/integrated_v15_anchor_postpci_run1/`;
  - scorers: `step3/v15_prep/v15_score.py`, `postpci_val.sh`;
  - paired tests: `v15_prep/paired_test/`.
- **v15 test chain:**
  - `step3/integrated_v15_curated_test_eval_v1/`
  - `r_icc_all_versions_v15/`
  - `lesions_v1/v15_lesion_eval_v1/`
- **NAS stalls:** if another project saturates `/media/data1`, use `v15_prep/resume_when_io_ok.sh` and
  `supervise_v15.sh` (auto-resume pattern).
- **Calibration inputs for PACS-AI display work (validation only):**
  `/media/data1/models/DeepCORO_JEPA/v13/calibration_inputs_2026-11-1{4,5}/` and `v15/exports/`.

---
Updated: 2026-11-12, 17:00 UTC (section 0a = latest state, section 8 = next steps). Repo: `/volume/DeepCoro`, branch `seg-hillclimb`.
The continuation changes are in the worktree, not yet committed.
Targets and constraints live in `goal.md`; read it first.

**The full goal is not achieved. Section 9.0 (2026-11-02 session) is the newest state; the rest of section 9 is the
07:05 verified handoff it builds on.** Main v2 reporting was repaired and its held-out test evaluation completed:
macro AUROC .8584, statistically noninferior (and superior) to both raw baselines, but distal r .260/.233/.405/.287.
Strict CV was parser-repaired and completed (OOF pressure .532, but its fold models are degraded: stenosis macro .548). A label test–retest analysis puts the distal r ceiling near
.86–.91, so label noise does not explain the gap. A v3 integrated run (4 own-mask crops/group, 320 px, 6 trained
blocks) is training on cuda:2. `experiments/continuation_state.json` contains current handles and next steps.
Sections 3–8 and 10 preserve historical results/plans; their old running/queued statements are not current status.

## 0a. Latest (2026-11-06): v9 tested (ties v8); v10 post-PCI run training

- **Decision tree** of all runs (mermaid; green go / yellow same / red stopped / blue running): Notion page 4100855e-87b6-810c-ab28-e9bec3726511, source `experiments/decision_tree/decision_tree.mmd`. Update after every run.

- **v9** (v8 continued, positives segment-balanced over 9 weak segments): locked epoch 0 by distal-4 val rule (.446 vs .434).
  Test macro AUROC .8923 [.8855,.8986]; v9-v8 +.0010 [-.0013,.0031] (not significant); v9-CLIP +.042; v9-EchoJEPA +.041.
  Mean r .51 (9/18 > .5, same as v8); mean ICC(2,1) .45 vs v8 .44 (7/18 > .5 vs 8/18). Gains on lvp/om1/dist_lcx/D1, small
  losses on dist_rca/pda/mid_lcx ICC. Outputs: `experiments/step3/integrated_v9_curated_test_eval_v1/`, r/ICC for CLIP, EchoJEPA,
  v3, v4, v6, v8, v9 in `experiments/step3/r_icc_all_versions_v1/` (newer table with v10-v13 and the rescaled columns:
  `experiments/step3/r_icc_all_versions_v2/`).
- **Post-PCI baselines (val)**: v8 and v9 both read treated segments at ~26-28% after PCI (report mostly 0%); treated residual
  r .14, failed-PCI AUROC .69, TIMI<3 AUROC .60. Files: `experiments/step3/v10_prep/v{8,9}_val_*score*`.
- **v10** (`experiments/step3/integrated_v10_postpci_stenthead_run1`, W&B 87932ae6, cuda:1, PID 2323309): warm start from v9
  locked, 20% post-PCI rows (`cohorts/curated_postpci_v10`; treated target = report residual GRADE, 0 if success with none
  written, pre value if failed), procedure head (stent, final TIMI<3 with recorded+1 shift, PCI failed). Selection rule
  pre-registered in `experiments/step3/v10_prep/overrides.json`: gate on val all-18 r and distal-4 r >= v9 - .01, then best
  step6 post-PCI val AUROC. Evaluate each epoch with `postpci_baseline.py`/`score_baseline.py` and `eval_post_rows.py`.

- 2026-11-08: v10 done. Gate: ep0 all-18 .491 / d4 .432 FAIL; ep1 .493 / .440 PASS -> epoch 1 locked (protocol `integrated_final_eval_protocol_v10_v10_curated`). Test chain `integrated_v10_curated_test_eval_v1/run_chain.sh` (cuda:1) and post-PCI val scoring `v10_prep/postpci_chain.sh` (cuda:2) running.
- 2026-11-08 TEST v10 (ep1): macro AUROC .886 [.879,.892]; v10−v9 −.006 [−.010,−.003] (non-inferior, lower); vs CLIP +.036, EJ +.035. Mean r .504 (8/18; pda fell to .53) vs v9 .512 (9/18); ICC .431 vs .453 (LM .71→.63, prox LCX .62→.55). Post-PCI val: treated AUROC .811 vs .745 (+.065 [.040,.092]); stented read 16% vs 26%, ≥50% 3.4% vs 13.1%; residual MAE 17.5 vs 27.2, r .27 vs .14; failed-PCI AUROC .76 vs .69; TIMI<3 .69 vs .60; stent AUROC .86. Under-reads tight lesions pre-PCI (treated pre 43.8 vs 48.6). Decision: yellow trade-off; v9 stays the stenosis model, v10 = post-PCI/tracking candidate. Results `step3/integrated_v10_curated_test_eval_v1/canonical_comparison`, r/ICC `step3/r_icc_all_versions_v1`, post-PCI `step3/v10_prep/v10e01_*`.
- 2026-11-08 Lesion head on frozen v9 (`lesions_v1/v9_lesion_head_v1`, Notion R107): linear per-(segment, lesion) head on v9 study_features, train 9,000, val-selected, test once. AUPRC macro/micro calcif .111/.111 (bar .125/.203), thrombus .287/.107 (bar .410/.305), CTO .124/.151 (bar .139/.201): all FAIL. AUROC competitive (calcif .839/.871, thrombus .948/.893, CTO .892/.928). Next: lesion BCE trained end-to-end in the integrated model.
- 2026-11-08 v11 launched (R108): v9 + end-to-end lesion head (calcif/thrombus/CTO BCE w=1), `step3/integrated_v11_lesionhead_run1`, PID 720176 cuda:1, W&B d96e4d31, cohort `cohorts/curated_lesion_v11`, overrides `step3/v11_prep/overrides.json` (pre-registered selection inside). ETA ~2026-11-10 00:00 UTC. Test lesion outputs need an extraction like `lesions_v1/v9_lesion_head_v1/extract.py` (canonical infer script writes severity only).
- 2026-11-09 v12 launched (R109, user request): v9 + LAD FFR/iFR trained jointly with stenosis. `step3/integrated_v12_pressure_joint_run1`, PID 983222 cuda:0, W&B 7983f98e, cohort `cohorts/curated_pressure_v12` (1,341 pressure train studies as 15% of visits), overrides `step3/v12_prep/overrides.json` (pre-registered selection: r gate, then val pooled pressure AUROC). ETA ~2026-11-10 20:00 UTC.
- 2026-11-09 15:50 UTC v12 epoch 0 val: stenosis gate FAILS narrowly (all-18 r .487 vs .488; distal-4 .431 vs .436); pooled pressure AUROC (abnormal logit) .726 [.670,.781], value .693, FFR .693, iFR .737, r .592; best val pressure so far. Pooled-score definition fixed in `step3/v12_prep/selection_score_note.md` before epoch 1. Epoch 1 ETA ~05:00 UTC 2026-11-10.
- 2026-11-09 v11 epoch 0 val: gate passes (all-18 .498, distal-4 .443); lesion val AUPRC calcif .118/.171, thrombus .105/.057, CTO .093/.163 vs EJ B same val .124/.200, .237/.174, .095/.192. Test bars now calcif .126/.203 (EJ A rerun macro .126), thrombus .410/.305, CTO .139/.201.
- 2026-11-09 MACE (v10, DeepCoro PCI CSV, `step6_tracking/mace_v10/`): see Notion row; v10 residual stenosis OR 1.30/SD, failed-PCI 1.30; pre-PCI burden 1.63 (CLIP 1.49, report 1.67).
- 2026-11-10 v11 done: both epochs pass the gate; epoch 1 locked on mean val lesion macro AUPRC (.115 vs .105); val ep1 calcif .127/.183, thrombus .127/.079, CTO .089/.156. New `infer_integrated_frozen_bags.py lock-selection --rule-evidence` records a run's own pre-registered rule (`step3/v11_prep/selection_evidence.json`). Test chain `step3/integrated_v11_curated_test_eval_v1` (cuda:1); lesion probs/features `lesions_v1/v11_lesion_eval_v1` (cuda:0, cuda:3).
- 2026-11-10 v12 done: val ep0/ep1 all-18 .487/.490, distal-4 .431/.434 (missed .436), pooled pressure .7260/.7264. USER relaxed gate by .01 -> epoch 1 locked (`step3/v12_prep/selection_evidence.json`). Test chain `step3/integrated_v12_curated_test_eval_v1` queued after v11 on cuda:1.
- 2026-11-10 v11 TEST: stenosis macro .890 [.883,.897] (v11-v9 -.002 NI, v11-v10 +.004), r .507 (9/18), ICC .459 (best). Lesions AUPRC macro/micro: calcif .118/.188 (bar .126/.203), thrombus .264/.180 (bar .410/.305), CTO .115/.150 (bar .139/.201): all FAIL; AUROC best/near-best (calcif .870/.907). Scores `lesions_v1/v11_lesion_eval_v1/score_test`. Next: AUPRC-selected refit of the lesion layer on frozen v11 features (val + train_A/B extraction running cuda:0/cuda:3).
- 2026-11-10 v12 TEST: pressure pooled AUROC .721 [.662,.786] (274 meas/256 studies) — target .75 NOT met; FFR .688, iFR .728, no-LAD-PCI .751 (secondary). Stenosis .884 (v12-v9 -.008 NI), r .500 (9/18), ICC .447. Joint training gives one model at the historical .72 level, no gain.
- 2026-11-10 R110 v11 lesion-layer refit (EJ B recipe, val (macro+micro)/2 AUPRC selection incl. native): TEST calcif .114/.183, thrombus .345/.261 (AUROC .951/.921, beats CLIP .331/.224 and EJ A .343/.237), CTO .124/.166. Bars (EJ B) still not met: calcif .126/.203, thrombus .410/.305, CTO .139/.201. `lesions_v1/v11_lesion_eval_v1/score_test_refit`.
- 2026-11-10 v13 launched (R111): unified model from v11 ep1 + pressure head (w .5) + lesion weight 2 + extra pool of 3,082 thrombus/CTO-positive ('::lesion') and 1,374 pressure ('::pressure') studies at 35% of visits. `step3/integrated_v13_unified_run1`, PID 2227987, cuda:1, W&B 400d0a77, cohort `cohorts/curated_unified_v13`, overrides `step3/v13_prep/overrides.json` (gate v9-.02; then S = P/.726 + L/.127). Sampler now also accepts '::lesion' extra rows. ETA ~16:00 UTC 2026-11-11.
- 2026-11-10 DEPLOYMENT (v12): package `deploy/deepcoro_integrated/` (inference.py, export_weights.py, vendored model + EchoJEPA ViT code); HF private `heartwise/DeepCORO_Integrated` tag v12 = commit 927beaf (model.safetensors sha cc9d84a3…); NAS `/media/data1/models/DeepCoro_Integrated/`; PACS-AI draft PR HeartWise-AI/pacs-ai-backend#415 (`model-examples/DeepCORO-Integrated`, clone at /volume/repos/pacs-ai-backend); Notion Models row 4140855e-87b6-813c-a601-fa7d70fb3c36. DICOM->MJPG AVI conversion is bit-identical to training AVIs; 13% of test videos were MP4 in training -> small DICOM-path differences. Full DICOM-path test rerun: `deploy/deepcoro_integrated/verification/` (3 shards, cuda:3). Docker not available on this server (build untested). Swap to v13 = new HF revision + provenance/version bump.
- 2026-11-11 PACS-AI fix PR HeartWise-AI/pacs-ai-backend#416 (branch fix/deepcoro-clip-containers): DeepCoro_CLIP generic 1.1.0 runs a pinned VasoVision run filter (keeps diagnostic L/R contrast runs without stent; validation 954 runs/60 test studies: drops 96% of non-diagnostic, keeps 76% of curated; files on NAS verification_2026-11-10/vasovision_run_filter); cardio_syntax 1.0.1 pins weights (rxt2fz27 ep17 @1ffb38c, sha 7c30f757), SeriesTime order, config normalisation, max 10 uploads; both restore torch 2.4.0+cu121 (dependabot #407 broke it). procedure_view_classifier still has the broken torch pin.
- 2026-11-11 PR #416 update: cardio_syntax now serves v6 (v6_20260929-203527 ep19, sha 856f5d65; committed models/config.json with v6 mean/std 110.50/37.81, 8 MIL heads, post-norm; strict load verified). It previously served rxt2fz27 (superseded v1) via HF HEAD config.json. User decision: use the latest (v6).
- 2026-11-11 v13 epoch 0 val (`step3/v13_prep/score_val.py`): gate PASS (all-18 r .492, distal-4 .439; macro AUROC .872, 8/18 r > .5); pooled pressure P .7316 (FFR .696 n 77, iFR .748 n 225; v12 ep1 .7264); lesion val AUPRC macro/micro calcif .128/.179, thrombus .158/.092, CTO .092/.155 (L .134 vs v11 ep1 .126; EJ B same val .124/.200, .237/.174, .095/.192); S 2.063. Epoch 1 training.
- 2026-11-11 Literature (9 Fable agents; `experiments/literature/sota_20261111/` and `crossdomain_20261111/`) + Slack/Notion check + local diagnostics (`step3/next_steps_diag_20261111/`): section 8 rewritten. Key local numbers (val): severity rescale lifts mean ICC .435 -> .491; reported max LAD stenosis predicts abnormal FFR/iFR at .84 vs the head .73 and the model's own LAD stenosis .68; own vs reported max LAD r .47 in wired patients (.77 overall). Rescale pre-registered for the v13 test read-out (`step3/v13_prep/calibration_prereg.md`).
- 2026-11-11 **R112 head-only screening (DONE 13:59 UTC: nothing goes into v14; results below)**: instance cache of v13 ep0 (`step3/v14_prep/cache_tokens.py`,
  `step3/v14_prep/cache_v13ep0/{val,train}`; PID 2722434 on cuda:0, log `cache.log`; val 4,647 then 8,906 train
  studies, ~1,200 studies/h on the shared GPU, so ~11 h). Per study: per-view segment vectors, every crop pooled
  for all 18 segments (`c_pooled18`), a 5x5 crop token grid, and the model outputs; rebuilding predictions from
  the cache matches the model (max 0.3 stenosis points). Pre-registered in `step3/v14_prep/r112_prereg.md`:
  Part A crop fallback (a segment with < 4 own crops borrows neighbour crops re-pooled with its own query; A2 vs
  control A2c, pass = +.010 all-18 r or +.05 D2 r), Part B lesion heads (B0r refit, B1 instance head, B2 + donor
  crops, B3 + context path for CTO, B4 + cell level; pass = +.010 L over B0r). Validation only, no test.
  **Zero-training arms (06:57 UTC, val 4,647, cache complete, 0 failed):** A0 from the cache reproduces v13 ep0
  (all-18 r .492). A1 fill-to-4 with frozen heads: all-18 r .495 (+.003 [.000, .007]), D2 .233 -> .270
  (+.037 [.018, .059]), OM2 .407 -> .449, low-coverage-7 .376 -> .386, macro AUROC .872 -> .876, ICC .435 -> .436;
  lvp falls .248 -> .216. Descriptive only; the decision is A2 vs A2c after the train cache (~14:00 UTC).
  Scripts: `v14_prep/r112_lib.py` (compact tensors, donor map, pooling), `r112_part_a.py {zero,train}`,
  `r112_part_b.py`; outputs in `v14_prep/r112_out/`.
  D2's soft mask mass is ~0.5 tokens when it has no crop, so a lower mask threshold cannot give D2 a crop.
  **Part A result (trained arms, val 4,647, train 8,906; `r112_out/part_a_train.json`):** donor crops A2 vs matched
  control A2c: all-18 r .4461 vs .4384 = +.0077 [.0028, .0129]; D2 r .195 vs .157 = +.037 [.016, .059]; macro AUROC
  .866 vs .860; worst segment lvp -.031. Real but below the pre-registered bar (+.010 all-18 or +.05 D2) and breaks
  the no-harm clause (-.02) -> **fallback NOT adopted for v14**. Head-only retraining alone costs .05 r (untouched
  model .4917 vs retrained control .4384), so head-only refits of the stenosis pooling are not a route forward.
  **Part B result (`r112_out/part_b.json`):** validation lesion score L (mean over calcification, thrombus and CTO of
  the average of macro and micro AUPRC, as in `v13_prep/score_val.py`) [95% CI]: B0 native v13 head .134 [.123, .158]; B0r refit control .136; B1 instance head .131; B2 + donor
  crops .135; B3 + CTO context path .134; B4 + cell level .135. Differences vs B0r: -.006 to -.001, all CIs include
  zero -> **no arm passes (+.010 with CI above zero); carried arm = B0r; nothing into v14**. EJ B on the same
  validation set: L .170 (calcif .124/.200, thrombus .237/.174, CTO .095/.192; with post-PCI videos, .143 on diagnostic-only videos, see R114 F) — the integrated model's frozen
  features do not carry thrombus as well as the EJ B probe features, so a new head on the same features cannot close
  the gap; it needs different features or labels (8.3 rows 3 and later).
- 2026-11-11 **v13 epoch 1 val and selection:** epoch 1 all-18 r .4786, distal-4 r .4215, macro AUROC .862, 8/18;
  gate FAIL (distal-4 below .426) although S 2.1255 > epoch 0's 2.0634 (pressure .7446, L .1397). Rule applied as
  written -> **epoch 0 locked** (`step3/v13_prep/selection_evidence.json`;
  `step3/integrated_v13_curated_test_eval_v1/validation_selection.json`, sha prefix d0b455796eb8).
  Test chain `integrated_v13_curated_test_eval_v1/run_chain.sh` (cuda:1) and lesion extraction
  `lesions_v1/v13_lesion_eval_v1/extract.py` (cuda:0) both finished 16:50 UTC (about 3 h each on shared GPUs).
- 2026-11-11 **Resolution audit (row 6 of section 8.3, no training): CLOSED. The archive holds no images larger than 512 x 512, so "native-resolution crops" cannot be built.** Files: `step3/next_steps_diag_20261111/resolution_audit/` (`avi_dims.py`, `native_geometry.py`, `*.json`).
  - **Stored videos** (600 random validation studies, 3,291 videos): 512 x 512 in 3,290; one is 1024 x 1024. Frame rate 15 per second in 50%, 10 in 31%, 7 in 16%; median 70 frames.
  - **Original DICOM files**: the per-video table has a matrix size for 2,796 of the 24,199 validation videos, all 512 x 512; a header read of 400 of the others gives 512 x 512 in 399 and 1016 x 1016 in one. The hospital archive stores the 512 version; the detector's full matrix is not kept.
  - **Scale**: detector pixel .306 mm (median), magnification 1.48, so **.205 mm per pixel at the patient plane** (5th-95th percentile .188-.241); field of view about 105 mm. A 2 mm lumen is about 10 pixels wide; the step from 50% to 70% narrowing in a 3 mm vessel is .6 mm, about **3 pixels** (2 pixels in a 2 mm vessel).
  - **What it means**: pass 2 already cuts its 320 px crops from the 512 px video, so it reads every pixel there is. The first pass at 224 px sees .47 mm per pixel (a 2 mm lumen is 4 pixels), which is why the crops matter. No resolution lever is left on this data; row 6 is closed without a training run.
- 2026-11-11 **R113 pressure head screen (encoder frozen, validation only, pre-registered `v14_prep/r113_prereg.md`):
  FAIL. No head design reaches the +.05 bar; the best gains +.017. The pressure head is not the lever.**
  - Set-up: v13 epoch-0 cache, 1,470 train measurements (1,374 studies), 302 validation measurements (283 studies).
    Stage 1 = 5-fold patient-grouped cross-validation on train only to freeze each arm's settings; stage 2 = refit on
    all train rows, 5 seeds (each a single head, never averaged), one validation read. Code `v14_prep/r113.py`,
    results `v14_prep/r113_out/{cv_P*.json,val.json,val_predictions.parquet,r113_pressure_head_screen.png}`,
    W&B nhcw5y09. No test read.
  - Validation pooled AUROC (abnormal LAD FFR <= .80 / iFR <= .89), 5-seed mean +- SD, difference to the control:

    | Arm | Train CV | Validation | vs control | Seed-0 paired 95% CI |
    |---|---|---|---|---|
    | P0 v13 head as trained (control) | - | .732 [.671, .786] | - | - |
    | P1 the model's own LAD stenosis outputs only | .705 | .704 | -.027 | [-.073, .015] |
    | P2 same head design, refitted on the cache | .754 | .746 +- .004 | +.015 | [-.014, .062] |
    | P3 stenosis offset + residual head, separate FFR / iFR | .749 | .747 +- .009 | +.016 | [-.015, .059] |
    | P4 P3 + within-modality ranking loss | .753 | .748 +- .008 | +.017 | [-.018, .058] |
    | P5 P4 reading view and crop tokens (attention pool) | .728 | .727 +- .009 | -.005 | [-.051, .045] |
    | P6 P4 + assumed labels (0% = normal, >= 90% = abnormal) | .752 | .740 +- .009 | +.009 | [-.022, .056] |

    Bar to pass: .782. All arms are "fail" under the registered rule (< +.02). FFR alone rises (.70 -> .79-.80 in
    P2-P4, n 77) while iFR falls slightly (.748 -> .73-.74, n 225); neither is tested separately.
  - What it says: (1) every reasonable head lands at .74-.75 on these features, so the design choices of row 2
    (offset, separate heads, ranking loss, token pooling, assumed labels) are worth nothing measurable on their own;
    (2) the head of the joint run was slightly under-trained (+.015 from refitting alone, not significant);
    (3) the features, not the head, limit the result: in the pressure-measured validation studies the model's own
    prox / mid LAD severity agrees with the report at r .38 / .43 (other studies .64 / .65) and reads low (median of
    the larger prox / mid value 34% vs 50% in the report). 88% of those measurements sit in report 40-70% lesions.
    Most of that gap is the narrow range, not a weaker model in measured patients (see the range check below):
    inside report 40-70% the agreement is about .36-.41 in both groups.
  - Caution on the "report stenosis" reference: the report's prox / mid LAD stenosis gives AUROC .854 on these rows
    (.837 inside the 40-70% band). That is higher than visual reading achieves in the literature (about .65-.75), so
    the operator very likely wrote the percentage knowing the pressure result. It is not an image-only ceiling and
    must not be used as the target for what the model could reach.
  - Same-study LAD PCI (27% of measurements; pressure timing unverified): 84% of those measurements are abnormal
    against 32% without PCI, so the PCI flag alone would score about .70 pooled. Validation AUROC without LAD PCI
    (n 222): control .765, P2 .778, P4 .762; with LAD PCI (n 80, 13 normal): .654, .706, .708. The pooled number is
    held down by the PCI group, where a normal value may have been measured after the stent. This is a label
    question (section 8.4), not something a head can fix.
  - Stenosis outputs are unchanged by this screen (frozen): v13 test macro AUROC .885, r .503 (9/18), ICC .446; CLIP
    .850 / .313 / .179, EchoJEPA .851 / .438 / .284, v4 .887 / .453 / .382, v6 .889 / .494 / .405.
  - **Range check (18:05 UTC, validation, no fit; `v14_prep/r113_range_check.py`, `r113_out/range_check.json`)**: the
    low agreement in pressure-measured studies is mostly a range effect, not a weaker model there. Own vs report
    max prox / mid LAD: measured r .40, all other studies .78, but other studies resampled to the same report
    values give .53 [.43, .60]. Inside report 40-70% the per-segment r is the same in both groups (prox LAD .36
    measured vs .41 not measured; mid LAD .36 vs .34), and the model reads about 34-39% where the report says 50%
    in both. Intermediate LAD lesions (40-70% in prox or mid LAD) are already 30% of the train studies (6,779 of
    22,604; 1,243 of them pressure-measured). So the model is not short of intermediate LAD examples; grading
    inside that range is weak everywhere (r about .35-.40), which points at the report labels in that range.
  - Decision: no head swap, no test read. **The end-to-end part of row 2 (more weight on 40-70% LAD lesions) is
    not run either**: those lesions are not under-sampled and the weakness is not specific to measured patients,
    so 1-2 GPU-days would be spent on an expected gain well under the +.05 bar. Row 2 is closed. The pressure
    target now depends on label questions (section 8.4: timing of the measurement relative to PCI; whether the
    report percentage was written knowing the pressure result) or on new information (rows 3, 7).
- 2026-11-11 **v13 TEST (locked epoch 0; 3,194 studies / 2,941 patients; read once): no target newly met, v13 does
  not replace v12 as the deployed model.**
  - Stenosis (`integrated_v13_curated_test_eval_v1/canonical_comparison/summary.json`, W&B i3r8ht87): macro AUROC
    **.8853 [.8775, .8925]** vs CLIP .8504, EchoJEPA .8512 (v13 - CLIP +.035 [.028, .042], v13 - EchoJEPA +.034
    [.027, .041]: superior to both). v13 - v12 +.001 [-.003, .005]; v13 - v11 -.005 [-.008, -.002]; v13 - v9 -.007
    [-.011, -.003] (inside the .02 margin).
  - r / ICC / MAE (`step3/r_icc_all_versions_v2/`, figure `r_icc_all_versions.png`, W&B 3irljjse): mean r **.503,
    9/18 > .5**, ICC(2,1) .446 (7/18), MAE 10.8. Others: CLIP .313 (6/18) / .179; EchoJEPA .438 (7/18) / .284; v4
    .453 / .382; v6 .494 / .405; v8 .506 (9) / .438; v9 .512 (9) / .453; v10 .504 (8) / .431; v11 .507 (9) / .459;
    v12 .500 (9) / .447. Segments still under .5: posterolateral .48, om2 .47, D1 .45, dist_lad .42, om1 .37,
    dist_lcx .31, bx .30, D2 .26, lvp .20.
  - Pre-registered rescale (`v13_prep/calibration_prereg.md`; per-segment linear map fitted on validation
    predictions of the locked epoch, clipped to 0-100): ICC rises as predicted, r unchanged, MAE **falls** (the
    pre-registration expected it to worsen). v13 ICC .446 -> **.494** (9/18 > .5), MAE 10.8 -> 10.2; v9 .453 -> .503;
    v11 .459 -> .498; v12 .447 -> .491. Mean r moves by -.004 (clipping). Deviation: CLIP and EchoJEPA are not
    rescaled (no stored validation predictions of the baselines). Constants: `rescale_constants.json`. Raw stays
    primary for r and AUROC.
  - Pressure (`integrated_v13_curated_test_eval_v1/pressure/score_pressure_test.py`, 274 measurements / 256 studies
    / 253 patients, 126 abnormal): pooled AUROC **.692 [.632, .752]** (FFR .715, iFR .684, no LAD PCI .733, LAD PCI
    .597) vs v12 .721 [.662, .786] reproduced exactly; v12 - v13 +.029 [-.014, .075]. Target .75 not met. The
    validation edge of v13 (.732 vs .726) did not carry over: differences of this size on ~300 validation
    measurements are noise, so a pressure change needs about +.05 on validation before it is worth a test read.
  - Lesions (v13's own lesion output, `lesions_v1/v13_lesion_eval_v1/score_test/summary.json`, W&B yj6n13t6), AUPRC
    macro / micro: calcification **.118 / .182** (CLIP .116 / .180, EJ A .125 / .203, EJ B .123 / .203, v11 .118 /
    .188); thrombus **.304 / .224** (CLIP .331 / .224, EJ A .343 / .237, EJ B .410 / .305, v11 .264 / .180); CTO
    **.133 / .171** (CLIP .125 / .170, EJ A .112 / .165, EJ B .139 / .202, v11 .115 / .150). v13 - v11 CTO macro
    +.018 [.002, .038] (the only significant gain), thrombus macro +.041 [-.016, .099]. All six bars (best baseline)
    still unmet on point estimates, but every paired difference of v13 vs CLIP, EJ A and EJ B has a 95% CI that
    includes zero (largest gap: thrombus vs EJ B, macro -.106 [-.224, .003], micro -.081 [-.174, .012]; the test
    set has only 5 segments with >= 10 thrombus positives). v13 - v11 CTO micro +.021 [.004, .042]. AUROC is
    high for all (v13 calcification .873, thrombus .947, CTO .880). No refit row for v13: R112 showed refits on the
    v13 cache do not beat its own head.
  - Decision (2026-11-11; changed 2026-11-12 15:33 UTC on Robert's request: v13 is also released, see the entry
    "v13 released for PACS-AI"): keep **v12** as the deployed model (HF tag v12, PACS-AI PR #415 unchanged); v13 is kept as the
    starting point candidate for v14 only because of the CTO gain. Next (superseded 18:05 UTC: row 2 was screened in R113 and closed, see the R113 bullet): row 2 of section 8.3 (physiology v14),
    pre-registration before any fit. Current run: v14 (row 9), pre-registered, training since 2026-11-12 00:30 UTC on cuda:1.
- 2026-11-11 **R114: why EJ B beats v13 on lesions (validation only, no training of any model, pre-registered
  `step3/v14_prep/r114_prereg.md` with addenda A-F; W&B 6ivsm6w5 for the main part; figure
  `step3/v14_prep/r114_out/r114_lesion_signal.png`).** EJ B = frozen EJ-FT encoder + one linear layer. All arms use the
  same linear probe recipe on 4,631 validation studies (181 with thrombus). L = mean over calcification, thrombus, CTO
  of (macro AUPRC + micro AUPRC) / 2. "Study AUROC" = AUROC for "finding anywhere in the study" (score = max segment logit).
  - Starting point (`next_steps_diag_20261111/lesion_gap/ejb_vs_v13_val.json`): EJ B's advantage is in detecting that
    a study has the finding, not in placing it on the right segment.
  - Main part + addenda A / B (which features carry the signal), L and thrombus study AUROC: EJ B released .170 / .875;
    EJ-FT pooled vector, same train set as v13 (E) .166 / .870; EJ-FT plain mean tokens (E_vm) .145 / .868; v13 plain
    mean pass-1 tokens (V_vm) .125 / .831; v13 mean tokens + segment features .127 / .818; v13 segment features (V1)
    .126 / .807; masked view tokens (V2) .125 / .814; segment features side by side (V3) .123 / .795; v13 head as
    trained .135 / .794. So the study-level detection gap is not the head design, not the training-set size, not EJ-FT's learned poolers
    and not mask pooling: it is already there in the plain mean of the encoder tokens. For AUPRC the poolers do add:
    L .145 (plain mean) -> .166 (EJ-FT's attentive poolers, trained end to end with the 72 binary outputs), mostly
    calcification (.097 / .158 -> .114 / .186) and CTO (.081 / .162 -> .096 / .194).
  - Weight check: blocks 0-17 of the v13 epoch-0 encoder and the EJ-FT encoder are bit-identical; blocks 18-23 differ
    by about 3% of their norm.
  - Addenda C / D, 2 x 2 of encoder weights x inputs (`r114c_extract.py`, `r114d_extract.py`, `r114_2x2.py` ->
    `r114_out/r114_2x2.json`). EJ-FT's inputs = its own video list (about 1.1 more videos per study than the curated
    bag), 16 frames spread over the whole run, short side 256, centre crop 224. v13's inputs = curated bag, 16 frames
    at stride 2 around the dye peak, whole frame resized to 224.

    | thrombus study AUROC (thrombus macro AUPRC; L) | EJ-FT inputs | v13 inputs |
    |---|---|---|
    | EJ-FT weights | .868 (.220; .145) | .835 (.149; .118) |
    | v13 weights | .836 (.216; .142) | .831 (.166; .125) |

    Study AUROC: weights +.033 [.004, .061] on EJ-FT inputs but +.005 [-.023, .035] on v13 inputs; inputs +.033
    [.008, .058] with EJ-FT weights but +.005 [-.024, .036] with v13 weights. Only the combination has the AUROC.
    **AUPRC (what the targets use) follows the inputs for both encoders:** L inputs effect +.027 [.013, .041] with
    EJ-FT weights and +.018 [.000, .036] with v13 weights; weights effect on L +.003 / -.006 (intervals include zero).
    Subgroups (descriptive): the AUROC gap sits in the 2,827 studies whose two video lists differ (138 positive: .869
    vs .822 / .819 / .818); with identical lists (1,804 studies, 43 positive) the four cells are .849 / .844 / .867 / .840.
  - Consequences so far: (1) a lesion head redesign on v13's current inputs cannot close the gap (confirms R112 B);
    (2) distilling EJ-FT features computed on v13's dye-peak inputs would not help either (EJ-FT on v13 inputs is no
    better than v13); (3) the lever is what the lesion path sees: whole-run frames and / or the videos the curation
    drops. Caveat: on the test set both pipelines read the same locked bags and EJ B still won, which points at how
    the video is read rather than the list.
  - **Addendum E (DONE 22:29 UTC; `r114e_extract.py`, `r114e_score.py`, `r114e_extra_videos.py`, `r114_out/r114e.json`,
    results section in `r114_prereg.md`)**: both encoders on the curated bag read the EJ-FT way (arms `E_enc_CW_in`,
    `V_enc_CW_in`), to separate "video list" from "how the video is read".

    | Weights | EJ-FT list, whole run | curated list, whole run (new) | curated list, dye peak (v13 inputs) |
    |---|---|---|---|
    | EJ-FT: thrombus study AUROC / L | .868 / .145 | .853 / .130 | .835 / .118 |
    | v13: thrombus study AUROC / L | .836 / .142 | .839 / .124 | .831 / .125 |

    Pre-registered reading: .853 lies between .845 and .858 -> **both** (AUROC, EJ-FT weights: read +.018 [-.000, .040],
    list +.014 [-.005, .033]). On L: **video list +.016 [.005, .027] (EJ-FT weights) and +.018 [.007, .030] (v13
    weights)**; how the video is read +.011 [.000, .021] with EJ-FT weights and -.000 [-.012, .012] with v13 weights;
    weights at the common inputs +.005 [-.004, .014].
  - **What the extra videos are: post-PCI videos.** Of the 5,436 validation videos only EJ-FT sees, 5,422 (99.7%) have
    status POST_PCI (14 are diagnostic videos beyond the 12-video cap). 74.6% of thrombus-positive studies have at
    least one, vs 58.2% of negative studies (calcification 62.7% vs 58.1%, CTO 58.3% vs 58.9%). The curation rule of
    2026-11-02 removes them on purpose. So the only input change that raises L with v13's encoder is information from
    after the intervention. **It is not used in v14 unless the PI decides post-PCI videos are an allowed input.**
  - **Consequences (final).** (1) On diagnostic videos read the same way, EJ-FT's plain features are not better than
    v13's (L .130 vs .124, difference +.005 [-.004, .014]); most of the validation gap to EJ B (.170) was post-PCI
    videos (+.016) plus EJ-FT's attentive poolers trained end to end (+.021 on its own inputs). The validation L of
    EJ A / EJ B quoted so far therefore overstates what they do on diagnostic-only inputs; the test bars are unaffected
    (test used the curated bags for every model, and EJ B still wins there: thrombus macro .410 vs .304). (2) Whole-run
    frame sampling helps only an encoder trained on it (+.011 L, borderline) and would have to replace the dye-peak
    sampling of pass 1, which the stenosis heads rely on; not adopted. (3) Head redesign on frozen v13 features (R112 B)
    and distillation of EJ-FT features on v13 inputs are both closed. (4) The one untested lever inside the input rule
    is a **study-level attentive lesion pooler over the un-masked pass-1 tokens, trained end to end with the encoder**
    (what EJ-FT has and v13 lacks). That is the lesion part of v14 (section 8.3 row 9).
  - **Addendum F (DONE 22:59 UTC; `r114f_prepare.py`, `r114f_score.py`, `r114f_plot.py`, `r114_out/r114f.json`, figure
    `r114_out/r114f_validation_reference.png`; pre-registered in `r114_prereg.md` before extraction).** Frozen EJ-FT on
    the validation studies under the test protocol: diagnostic videos only (first 10 of v13's curated bag), 4,631
    studies, 0 load failures, no fit. L and thrombus study AUROC: EJ B own list (with post-PCI) .170 / .875; **EJ B
    diagnostic only .143 / .848**; EJ A own list .150 / .859; **EJ A diagnostic only .126 / .838**; v13 native .135 /
    .794. Removing post-PCI videos costs EJ B -.028 L [-.039, -.019]. EJ B diagnostic-only minus v13: L +.008
    [-.008, .026] (pre-registered reading: **validation does not reproduce an overall lesion advantage; weaker support
    for the pooler**); thrombus study AUROC +.054 [.025, .089]; thrombus micro +.046 [.005, .087]; thrombus macro +.028
    [-.025, .083]; calcification macro -.018 [-.036, -.001]; CTO macro -.018 [-.045, .005]. EJ A diagnostic-only is
    below v13 on L (-.009 [-.024, .007]). **Validation references from now on: EJ B .143, EJ A .126 (not .170 / .150).**
    What is left of EJ-FT's lead on diagnostic videos is thrombus, mostly at the study level; v13 is at least as good
    on calcification and CTO macro. Same direction as the test set, where thrombus is the largest gap.
- 2026-11-11 **v14 pre-registered and coded; RUNNING since 2026-11-12 00:30:46 UTC on cuda:1 (see the launch paragraph at the end of this bullet).** `v14_prep/v14_prereg.md`
  (22:38 UTC, before any training; post-F note appended), `v14_prep/v14_overrides.json`, `v14_prep/launch_v14.sh DEVICE`.
  One change against v13: `StudyLesionPooler` (`integrated_model.py`; `lesion_pooler`, `lesion_study_weight` training
  keys; loader in `integrated_multilayer.py`): per finding 4 learned queries cross-attend over all pass-1 tokens ->
  zero-initialised per-segment logit offset added to the lesion logits + one "any segment" logit with its own loss.
  Warm start v13 epoch 0, 3 x 4,000 steps, same two passes, diagnostic videos only. Rule: gate r (.478 / .426), maximise
  S = P/.732 + L/.134, test read only if validation L >= v13 + .010 with a bootstrap interval above zero. GPU check
  (`v14_prep/v14_smoke.py`, 3 views): outputs at init equal v13 exactly, gradients reach the pooler and encoder
  blocks 18-23, block 17 stays frozen, checkpoint round trip restores the pooler, 7.1 GiB at this small size.
  Backups of the four edited source files: session scratchpad `v14_backup/`.
  GPU note 2026-11-11 23:43 UTC: the other projects' jobs dip to about 12 GB per GPU for under a minute between phases and then return to 21-24 GB, so a single free-memory reading is not enough; launch only after a GPU has had >= 30 GB free for 15 minutes in a row (not launched at the 23:42 dip; the wait was stopped on 2026-11-12 because the memory change below made it unnecessary).
  **Memory change and launch (2026-11-12).** No GPU ever had 26 GiB free, so the training memory was cut instead, without
  changing the computation: `decoder_checkpointing` (mask decoder activations are recomputed in the backward pass instead of
  held; `integrated_multilayer.py`) and `block_checkpoint_chunk 16` (each trained encoder block is checkpointed per 16 clips;
  `enable_chunked_block_checkpointing` in `integrated_model.py`; still one encoder call per pass), cap `memory_gb` 28 -> 20.
  Check (`v14_prep/v14_ckpt_check.py`, profile `v14_memprof.py`): identical loss, gradient cosine .999999 (= repeat-to-repeat
  noise), peak 12.2 GiB instead of 25.4. Recorded in `v14_prereg.md` before any training step; both keys default to off
  in `launch_integrated_resumable.py`, so older runs are unchanged.
  **Run**: `step3/integrated_v14_lesionpooler_run1/`, process 721560, W&B `b7efca0c`, beside another project's job on GPU 1
  (theirs 22.6 GB, ours about 15-17 GB). First 125 studies: peak 13.7 GiB, about 5.2 s per study -> about 5.8 h per epoch,
  three epochs done around 18:00 UTC on 2026-11-12 if nothing interrupts, then validation of each epoch. The logged loss (about 2.0)
  is higher than v13's (about 0.5) only because of the new study-level term (about 1.5 at its initial value; worked out in
  the launch record of `v14_prereg.md`).
  **Start-up trap**: two starts through `launch_v14.sh` / `--recover --launch` died within seconds without a log line (not
  root-caused). The detached trainer survives when the starting Python process stays alive for the first minute: call
  `launch_integrated_resumable.launch(config_path, config, True)` from Python and wait about 50 s before exiting (this is how
  process 721560 was started). The run resumes from its last committed state; receipts of the failed and diagnostic starts
  are in the run directory (`previous_processes.jsonl`, `failure_20261112_0027_diagnostic_interrupt.json`).
  **After each epoch** (`epoch_00.pt`, `epoch_01.pt`, `epoch_02.pt`): score validation with `v13_prep/score_val.py`, recompute
  S = P/.732 + L/.134, apply the rule above (test read only if validation L >= .144 with a paired bootstrap interval above zero).
- 2026-11-12 **Study-one check and R117: stenting videos and the thrombus label (validation only, no model trained, not
  pre-registered; descriptive).** Prompted by the PI: the thrombus-positive example study shows no visible thrombus on its
  diagnostic views; the suggestion is to let the lesion findings also read videos with stent material.
  - **Video status in the archive** (coronary videos with dye): diagnostic 219,386; **PCI** (during stenting: wire, balloon or
    stent in view) 267,686; **POST_PCI** (after stenting) 83,462. PCI videos are in **no** model's input (not ours, not
    EJ-FT's); POST_PCI videos are in EJ-FT's validation lists only (R114).
  - **Study one, all videos** (`experiments/decision_tree/v13_vs_v14/study_one_all_views.py` -> `study_one_all_views.png`;
    v13 epoch 0, inference only). The study has 14 videos: 8 curated diagnostic, 1 catheter shot, 1 right-coronary video during
    stenting, 1 right-coronary and 1 left-coronary video after stenting, 1 LV shot, 1 unreadable. Report label: thrombus,
    mid RCA. Thrombus probability for mid RCA: **.0064 with the 8 diagnostic views, .0075 with all 13 readable videos**
    (72nd -> 74th percentile of validation studies; true positives sit at the 97th in the median). With all videos the model
    does take its mid-RCA crops from the stenting and after-stenting videos, still two encoder passes. **Showing these videos
    at inference alone changes nothing; the model was never trained on them.**
  - **Who has such videos** (validation, 4,647 studies): a PCI video in 97.2% of thrombus-positive studies vs 66.3% of
    negative ones (POST_PCI 95.0% vs 67.1%); calcification 74.6% vs 66.1%; CTO 69.8% vs 67.3%. Train: thrombus 95.9% vs 70.0%.
  - **R117 count shortcut** (`step3/v14_prep/r117_video_count_shortcut.py`, `r117_out/r117_video_count_shortcut.json`).
    Per finding and segment, logistic regression fitted on train and scored on validation, on [v13 lesion logit] with or
    without three numbers that need no image: log count of PCI videos, log count of POST_PCI videos, any of each.
    (This script's L for v13 as trained is .139, the official scorer gives .134; only differences inside the script are used.)
    | Inputs | L | thrombus macro / micro AUPRC | thrombus study AUROC |
    |---|---|---|---|
    | v13 logit, recalibrated | .143 | .158 / .133 | .849 |
    | video counts only | .023 | .019 / .017 | **.788** |
    | v13 logit + video counts | .151 | .176 / .148 | **.874** |
    L gain from the counts **+.008 [.002, .016]** (bootstrap by study, 1,000, seed 0). Calcification and CTO barely move
    (study AUROC of the counts alone .560 and .509).
  - **Reading.** (1) "An intervention with several runs took place" already identifies thrombus studies with AUROC .79
    without looking at any image, and adding that to v13 reaches the study AUROC EJ B has on its own lists with post-PCI
    videos (.875, R114 F). So a model fed stenting videos will gain on thrombus partly through this shortcut, not by seeing
    thrombus. (2) The shortcut does not tell **which segment**: counts alone give L .023. (3) The report's thrombus label is
    often based on what the operator saw during the intervention (aspiration, wire crossing), which is why diagnostic views
    of positive studies can look clean; that caps what a diagnostic-only model can reach. (4) Stenting videos do not exist
    yet when a diagnostic angiogram is read, so a model that needs them answers a different clinical question.
  - **Open decision (PI).** Whether PCI / POST_PCI videos are an allowed input for the lesion findings. If yes, the next
    step is a validation-only image screen (v13 encoder features on curated + PCI + POST_PCI videos, compared with the
    "logit + counts" row above so that image content is separated from the shortcut), then a v15 in which only the lesion
    path reads those videos while stenosis and pressure keep the diagnostic views. Nothing of this is started; v14 is unchanged.
- 2026-11-12 **Record keeping.** W&B: every run of the integrated model is now named and tagged with its version (`v2` ...
  `v14`) plus one of `train`, `test`, `screen`, `lesions`, `figures` (training runs "vN train: <run dir>", prediction runs
  "vN test predictions"); name and tag new runs this way at creation. The three explanatory figures (`v13_vs_v14.png`,
  `two_examples.png`, `study_one_all_views.png`) are in the Files of the v13 (`400d0a77`) and v14 (`b7efca0c`) training
  runs and in run `8fnn5uwl`. Notion Experiments: new Status value **archived**, set on the 16 rows of v2-v11 (Run IDs 62,
  83, 92-94, 99-108, 111); v12 (deployed), v13, v14 and the analysis rows keep their status. Figures are on the v13 and v14
  rows and on the Models page (which lists only the published v12).
- 2026-11-12 08:31 UTC **v14 epoch 0, validation (4,647 studies; `step3/v14_prep/v14_score.py 0` -> `v14_val_score_epoch0.json`;
  the script reproduces v13 epoch 0 exactly when run on v13 against itself).**
  | Validation | v13 epoch 0 | v14 epoch 0 | rule |
  |---|---|---|---|
  | all-18 mean r | .492 | .486 | gate >= .478: pass |
  | distal-4 mean r (dist LAD, dist LCX, PDA, posterolateral) | .439 | **.4246** | gate >= .426: **fail by .0014** |
  | mean ICC(2,1), 18 segments | .435 | .436 | not in the rule |
  | stenosis macro AUROC | .872 | .870 | not in the rule |
  | P, pooled LAD pressure AUROC (302 measurements) | .732 | .748 (FFR .751, iFR .770) | |
  | L, lesion score | .134 | **.144**, difference +.010 [.001, .020] | >= .144 and interval above zero: yes |
  | calcification macro / micro AUPRC | .128 / .179 | .132 / .181 | |
  | thrombus macro / micro AUPRC | .158 / .092 | .171 / .113 | |
  | CTO macro / micro AUPRC | .092 / .155 | .103 / .166 | |
  | thrombus study AUROC, max segment output | .793 | .783 (new study output alone: .723) | secondary |
  | S = P/.732 + L/.134 | 2.000 | 2.098 | only among epochs that pass the gate |
  **Reading by the pre-registered rule: epoch 0 fails the gate (distal-4 r), so it is not a candidate and no test read
  follows from it.** The lesion condition itself is met (L +.010, interval above zero, every one of the six AUPRC values
  up, none individually significant), so the pooler does what was expected at the lower end of the expectation, but at the
  price of the same drift in stenosis r that v13 epoch 1 showed (largest drops: prox LCX -.025, dist LAD -.017, dist LCX
  -.017, om1 -.015). The new "any segment" study output is weak (thrombus .723) and the max-segment study AUROC did not
  rise, so the gain is at segment level, not the study-level gain the design aimed at. Reference on the same validation
  studies with diagnostic videos only (R114 F): EJ B L .143, EJ A .126; CLIP has no validation lesion read. Test values
  for the stenosis line are unchanged (CLIP .850 / r .313 / ICC .179; EchoJEPA .851 / .438 / .284; v4 .887 / .453 / .382;
  v6 .889 / .494 / .405; v12 .884 / .500 / .447; v13 .885 / .503 / .446).
  Epochs 1 and 2 continue in the same trainer (process 721560; epoch 1 started 08:31 UTC; validation takes about 2.6 h per
  epoch); each is scored the same way. If no epoch passes the gate, v14 is not tested (rule 2).
- 2026-11-12 14:10 UTC **v14 epoch 1, validation (same 4,647 studies; `v14_score.py 1` -> `v14_val_score_epoch1.json`,
  r and ICC in `v14_val_r_icc_epoch1.json`; W&B `wxxwpip3`). No test data read.**
  | Validation | v13 epoch 0 | v14 epoch 0 | v14 epoch 1 | rule |
  |---|---|---|---|---|
  | all-18 mean r | .492 | .486 | .479 | gate >= .478: pass (by .001) |
  | distal-4 mean r | .439 | .4246 | **.404** | gate >= .426: **fail by .022** |
  | segments with r > .5 | 8 | 8 | 7 | not in the rule |
  | mean ICC(2,1), 18 segments | .435 | .436 | .426 | not in the rule |
  | stenosis macro AUROC | .872 | .870 | .868 | not in the rule |
  | P, pooled LAD pressure AUROC (302 measurements) | .732 | .748 | **.758** (FFR .767, iFR .761) | |
  | L, lesion score | .134 | .144 | **.147**, difference +.013 [.004, .022] | >= .144 and interval above zero: yes |
  | calcification macro / micro AUPRC | .128 / .179 | .132 / .181 | .129 / .164 (micro -.015 [-.024, -.006]) | |
  | thrombus macro / micro AUPRC | .158 / .092 | .171 / .113 | **.191 / .126** (+.033 [.008, .064] / +.034 [.014, .060]) | |
  | CTO macro / micro AUPRC | .092 / .155 | .103 / .166 | .104 / .168 | |
  | thrombus study AUROC, max segment output | .793 | .783 | .813 (new study output alone: .776) | secondary |
  | S = P/.732 + L/.134 | 2.000 | 2.098 | 2.133 | only among epochs that pass the gate |
  **Reading by the pre-registered rule: epoch 1 fails the gate more clearly than epoch 0, so neither epoch is a candidate
  and no test read follows.** The pattern is a trade: thrombus (now individually significant) and pressure keep
  improving on validation while stenosis r keeps drifting down, mostly in distal and branch segments (r vs v13 epoch 0:
  dist LCX -.068, OM2 -.037, PDA -.036, posterolateral -.031; best gain OM1 +.011). Calcification micro AUPRC fell.
  The validation pressure gain is not evidence for test: v13's +.006 on validation became -.029 on test.
  Epoch 2 is training in the same process (721560); its validation is expected around 20:30 UTC. If it also fails the
  gate, v14 is recorded as a negative result under rule 2 (no test read) and v12 stays deployed. What the two epochs
  already show for a v15: the study lesion pooler helps thrombus, but the stenosis heads need protecting while it trains
  (for example a frozen copy of the v13 stenosis outputs as an anchor loss, or a lower encoder learning rate), which
  would be a new pre-registration, not a change to v14.
- 2026-11-13 19:10 UTC **v14 epoch 2 validation; gate amended by Robert; epoch 2 locked; TEST READ RUNNING.**
  | Validation (4,647) | v13 ep0 | v14 ep0 | v14 ep1 | v14 ep2 | rule |
  |---|---|---|---|---|---|
  | all-18 mean r | .492 | .486 | .479 | .482 | >= .478 |
  | distal-4 mean r | .439 | .4246 | .404 | .4249 | >= .426 as written; >= .416 amended |
  | mean ICC(2,1) | .435 | .436 | .426 | .436 | |
  | macro AUROC | .872 | .870 | .868 | .864 | |
  | P pooled, all LAD positions (302) | .732 | .748 | .758 | .745 | |
  | P pooled, prox/mid LAD only (295) | .742 | .758 | .768 | .755 | new primary |
  | L | .134 | .144 | .147 | **.150** (+.016 [.005, .027]) | >= .144, CI > 0 |
  | thrombus macro / micro AUPRC | .158 / .092 | .171 / .113 | .191 / .126 | .187 / .122 (+.029 / +.030, CIs > 0) | |
  | thrombus study AUROC (max seg / study output) | .793 | .783 / .723 | .813 / .776 | .827 / .828 | secondary |
  | S | 2.000 | 2.098 | 2.133 | 2.135 | |
  As written, all three epochs fail the distal gate (ep2 by .0011). **Robert, 2026-11-13: "maybe we allow 1% drop if rest
  improves"** -> distal-4 gate >= .416 (same form as the v12 amendment). Epochs 0 and 2 pass; S picks **epoch 2**; rule 3 met.
  **Robert, 2026-11-13: pressure "in a prox or mid-LAD, so excluding FFR with distal-LAD"** -> pressure endpoint = measurements
  whose recorded position (`strict_labels.parquet` `position`) is prox_lad or mid_lad; primary from now, all-positions
  secondary. Excluded: val 7, test 4 (iFR), train 48. Re-scored with the new definition, earlier test results: v12 .721
  [.654, .785] (270), v13 .689 (all positions unchanged: .721 / .692). Files: `v14_prep/selection_evidence.json`, addendum in
  `v14_prep/v14_prereg.md`, `v14_prep/v14_r_icc.py` (reproduces ep0/ep1), `v14_prep/pressure_proxmid.py`,
  `v14_val_pressure_proxmid.json`. Protocol `integrated_final_eval_protocol_v14_v14_curated` (sha 12322d2a...), lock
  `integrated_v14_curated_test_eval_v1/validation_selection.json` (epoch 2, ckpt 231b3ce5e95c = best.pt).
  **Running:** `integrated_v14_curated_test_eval_v1/run_chain.sh` (predict + benchmark vs CLIP/EJ/v4..v13, cuda:1, ~2 h)
  and `lesions_v1/v14_lesion_eval_v1/extract.py` (cuda:3, ~2.8 h; matches stored val outputs exactly on 8 studies).
  After both: `integrated_v14_curated_test_eval_v1/finish.sh` (lesion table + `score_lesions.py` vs CLIP/EJ A/EJ B/v11/v13,
  pressure for v12/v13/v14 with both definitions).
  **PACS-AI (from the parallel session):** PR #422 force-merged (`4ac4335`); PR #437 open (branch
  `fix/deepcoro-jepa-blackwell-torch`, `64d1495`, not to be self-merged): container 1.1.2 = same v13 weights, torch
  2.14.1+cu130 so it runs on Blackwell; image 1.1.1 on Docker Hub (cu121) cannot run on Blackwell. **Finding: v13
  outputs depend on the PyTorch build**: same clips, 120 test studies, 44 of 8,880 calls differ (max .57 probability / 43
  stenosis points on single segments); pooled AUROC .908 vs .908, macro .854 vs .852, mean r .484 vs .481; bf16 vs fp32
  within one build up to 13 points. Full test set not rerun under the pin.
- 2026-11-13 19:35 UTC **Robert's decisions (also in goal.md):** (1) post-PCI videos may be inputs "as long as you have post
  PCI % that are not always 0" -- checked on `cohorts/curated_postpci_v10` train post rows: after a successful PCI the
  treated-segment target is 0 in 99.2% (89 / 11,612 non-zero, median 20%); non-zero mainly failed PCI (265 / 272, median
  95%) and treated segments without a result row (168 / 229, median 40%); untreated segments 22% > 0. (2) Multi-reader
  set: yes, later, challenging cases. (3) **LVP dropped from the r target and removed as an output** (from v15). (4) FAME 3
  external pressure test only once internal LAD pressure reaches .75. v15 draft by the parallel session:
  `step3/v15_prep/v15_prereg_DRAFT.md` (anchor loss to cached v13 severity; not registered, waits for the v14 test).
- 2026-11-13 20:00 UTC **Post-PCI stenosis in the same model (Robert's request): label check and plan,
  `step3/v15_prep/postpci_plan.md`.** "0% after successful PCI" is a reporting convention: 99.2% of treated targets are 0,
  residual GRADE is written in only ~2,100 of 29,751 post-PCI lesion rows, post-stent IVUS / OCT in 62. **Repeat cath
  within 30 days** re-reads 1,075 treated segments (661 studies; val 160 / test 158): later reading > 0 in 26%, >= 50% in
  ~10% (enriched for problems). Plan: relabel table (repeat cath > written grade > failed pre value > text > 0 by
  convention, source kept), text-extraction audit, v10 / v13 / v14 baselines on validation post rows, then v10's post rows
  + procedure head in the v14 line with the pre-PCI anchor loss. Open question to Robert: does a post-PCI read (second
  bag of post videos) fit "<= 2 passes per study"?
- 2026-11-13 20:30 UTC **Post-PCI relabel table v1** (`cohorts/postpci_relabel_v1/`, labels only): where the label says 0%
  by convention and the patient had another cath within 30 days (983 treated segments), the later report reads > 0 in
  21%, >= 50% in 6% (median 20%; 4% re-treated) -> Robert's "we over-call 0%" is confirmed. Real-valued treated segments
  (repeat / written grade / failed): val 358, test 335 = post-PCI evaluation set. Robert accepts a separate post-PCI read
  of the post videos. Details and training-target options in `step3/v15_prep/postpci_plan.md`.
  Robert: a stent reported under-expanded (IVUS / OCT at a repeat cath, or uncorrected at the index PCI) -> post-PCI
  target 50%. Needs language-model reading of ~1,941 reports with specific wording or IVUS / OCT (regex fails on negation
  and same-procedure correction); route (no API key here) pending.
- 2026-11-13 20:15 UTC **Stent imaging LLM extraction running** (Robert: Fireworks DeepSeek V4.1 Flash + LLM-as-judge;
  per study IVUS / OCT used, post-PCI imaging, stent problems as a dict; save with the DeepCoro dataset; code in
  HeartWise-AI/CathAI_LLM_Extraction, new `stent_imaging.py`, not yet committed / pushed). 3,262 of 52,053 studies
  selected; output `/media/data1/datasets/DeepCoro/..._2017-2025_STUDY_LEVEL_STENT_IMAGING_LLM_v1.parquet`. Label rules
  planned in `step3/v15_prep/postpci_plan.md` (under-expanded stent -> 50%). Fireworks key stored only in
  ~/.config/deepcoro/fireworks.env (was pasted in chat; rotate after the run).
- 2026-11-13 21:00 UTC **CORRECTION, post-PCI over-call:** the "re-cath reads > 0 in 21% of 0%-by-convention stents" was
  an artefact: DeepCORO_Pre_Processing `report_merger.load_lesions` sets `{segment}_stenosis` = max GRADE over all lesions
  of the segment, so at a re-cath an untreated second lesion masks the stented lesion (which has its own LESION row,
  PTCADEVICE "ATCD stent", mostly 0%). With the stented lesion's own grade: > 0 in 5.4%, >= 50 in 2.1% (10 of them
  thrombosis-like 95-100%). 0% after success is right for ~95% of stents. In-stent grade per exam-segment is available
  for all 23,109 prior-stent lesions (clean in-stent / ISR label). Gallery of the 39 ">= 50%" cases on Notion. Details:
  `step3/v15_prep/postpci_plan.md`.
- 2026-11-13 21:15 UTC **Dataset v2.3: in-stent / de novo split** (Robert: fix preprocessing, commit, merge, update the
  parquet and Notion). DeepCORO_Pre_Processing PR #8 merged (`edbf817`): `load_lesions` adds `{seg}_stenosis_instent`
  (-1 none), `{seg}_stenosis_denovo`, `{seg}_n_lesions`; `{seg}_stenosis` unchanged; `scripts/add_lesion_split_columns.py`.
  New file `/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split_LESION_SPLIT_v1.parquet`
  (656,588 rows, +75 cols, `{seg}_stenosis` reproduced on all 614,773 matched rows); original untouched. Notion dataset
  page v2.3 updated. Effect on v13 (validation): stented segments 2.3% of labels; MAE 20 vs 11.7 without stent; severe
  in-stent restenosis AUROC .917 vs de novo .884 -> label construction did not hurt the pre-PCI model. Post-PCI rerun
  (`cohorts/postpci_relabel_v1/relabel_v2.py`): 0%-by-convention stents re-read > 0 in 4.1%, >= 50 in 0.7%.
- 2026-11-13 21:55 UTC **v14 TEST (locked epoch 2, read once; 3,194 studies / 2,941 patients): thrombus gain is real,
  everything else flat or worse; no target newly met; v12 stays deployed.**
  | Test | CLIP | EchoJEPA | v4 | v6 | v12 | v13 | v14 |
  |---|---|---|---|---|---|---|---|
  | stenosis macro AUROC | .850 | .851 | .887 | .889 | .884 | .885 | .880 |
  | mean r 18 / 17 (no LVP) | .313 / .333 | .438 / .449 | .453 / .474 | .494 / .513 | .500 / .519 | .503 / .521 | .487 / .504 |
  | segments r > .5 | 6 | 7 | 8 | 8 | 9 | 9 | 8 |
  | mean ICC(A,1) | .179 | .284 | .382 | .405 | .447 | .446 | .442 |
  Lesion AUPRC macro / micro (bar = best of CLIP / EJ A / EJ B): calcification v14 .118 / .182 (v13 .117 / .181; bar .125 /
  .203); **thrombus v14 .379 / .303 (v13 .304 / .224; v14 - v13 macro +.075 [.020, .126]; bar EJ B .410 / .305: micro
  within .002, macro -.031 [-.137, .061])**; CTO v14 .121 / .155 (v13 .133 / .171, -.012 [-.036, .009]; bar .139 / .201).
  LAD pressure, prox/mid LAD only (270 measurements): v12 .721 [.654, .785], v13 .689, **v14 .649 [.577, .717]; v14 - v12
  -.072 [-.128, -.021]** (all positions: .649, same conclusion). Validation pressure (.755) did not predict test.
  Files: `step3/integrated_v14_curated_test_eval_v1/{canonical_comparison,pressure}/`, `lesions_v1/v14_lesion_eval_v1/score_test/`,
  r/ICC `step3/r_icc_all_versions_v14/`. Reading: the study lesion pooler trained end to end lifts thrombus (to EJ B's
  micro level) but costs stenosis r (-.016) and LAD pressure; trade-off, not adopted for deployment. Next: keep the
  pooler's thrombus gain without touching stenosis / pressure (the parallel session's R118 = frozen v12 + lesion head +
  pooler, launched 21:40 UTC on cuda:0 without Robert's go-ahead, validation only; see its message), plus the post-PCI /
  dominance / LVP plan.
- 2026-11-13 22:10 UTC **R118 stopped by Robert** ("No, it should not."): the parallel session's frozen-v12 + lesion head +
  pooler screen (launched 21:40 UTC on cuda:0 without his go-ahead; dir `step3/integrated_v15_frozen_v12_lesion_run1`,
  W&B 65841060) was killed after ~30 min, before any validation read-out. Parallel session asked to revert its default-off
  shared-code edits (backups in `step3/v15_prep/backup_20261113/`) and not to launch anything without Robert's go-ahead.
  The name v15 stays reserved for Robert's plan (anchor + post-PCI rows/heads + LVP removed + prox/mid pressure +
  dominance head). Dominance labels: `experiments/cohorts/dominance_v1/` (ObjectRecon RCA-video majority, else LCA;
  Stenting videos excluded; VasoVision for 2025). Note: `patient_id_anon` is unreliable across years (raw MRN 2020/2023,
  blank 2024-2025, per the data dictionary): the repeat-cath pairing must be redone on `Patient_ID`.
- 2026-11-13 22:20 UTC **Contrast-peak sampler packaged** (Robert, for the FAME 3 collaborator who asked for a peak sampler):
  DeepCORO_Pre_Processing PR #9 merged (`034272a`): `deepcoro/video/contrast_peak.py` + `scripts/contrast_peak_frames.py`
  (adds contrast_peak_frame, contrast_peak_time_s, contrast_peak_score, n_frames, peak_window_start/_end,
  contrast_peak_error); identical frame indices to `integrated_data.load_video_clip(sampling="peak_s2")` on 8/8 real
  videos. DeepCORO_CLIP PR #110 force-merged on Robert's request (`0d15c9d`; `frame_sampling: peak`, `peak_stride: 2`;
  default unchanged; CI passed). Replied to the collaborator in #deepcoro-clip-ffr (thread of 2026-11-13 14:44 EST).
- 2026-11-13 23:10 UTC **Stent imaging LLM extraction v1 done** (`..._2017-2025_STUDY_LEVEL_STENT_IMAGING_LLM_v1.parquet`; 3,262
  reports read; after the retry of 230 failures: judged 3,214, extracted without judge 47, failed 1; any stent problem 1,769). Judge: correct 2,353 / minor 613 / wrong 25.
  IVUS 780, OCT 373, post-PCI imaging 463, any stent problem 1,599. Under-expansion not fixed: 15 (stent placed in that
  procedure), 14 (older stent at a later cath); malapposition not fixed 9; stent thrombosis 99; in-stent restenosis 2,460;
  stent OK by IVUS / OCT 315 / 128. Where measured, under-expansion is often mild (MSA 76% of reference, "< 20% residual"):
  the 50% target may overstate it. Six training-study galleries on the Notion handoff page.
- 2026-11-13 23:25 UTC **Relabel v3:** repeat-cath pairing redone on `Patient_ID` (826 pairs vs 749 with patient_id_anon);
  0-by-convention stents re-read > 0 in 3.9%, >= 50 in 0.8%; `cohorts/postpci_relabel_v1/treated_segments_v3.parquet`.
- 2026-11-13 23:45 UTC **v15 pre-registration DRAFT written for Robert's approval** (`step3/v15_prep/v15_prereg.md`; no code,
  no training): warm start v14 epoch 2; anchor loss to cached v13 severity on pre-PCI rows; post-PCI rows (20%) with the
  agreed relabel rules + procedure head; LVP removed (17 segments); prox/mid pressure labels; dominance head (weight .2).
  Gate all-17 r >= .496, distal-4 >= .429 (v13 ep0 - .01); select by L; test only if L >= .144 (CI > 0 vs v13) and post-PCI
  treated AUROC >= .80. Open: under-expansion target U (reported number else 50 [recommended], or 50 always).
- 2026-11-14 02:01 UTC **v15 APPROVED by Robert and launched** (`step3/integrated_v15_anchor_postpci_run1`, cuda:3, seed 15,
  W&B 2563ce01). U = report's own number (residual %, or 100 - expansion %), else 50: rules 1-2 change 27 treated segments,
  247 imaging-confirmed 0 (`cohorts/curated_v15/build.py`). Before launch: anchor check (training-mode v13 vs cache, 200
  studies) pooled r .993, min segment .978 -> cached anchor used; smoke: outputs at init = v14 epoch 2 (max diff 0),
  gradients reach procedure / dominance heads and blocks 18-23, block 17 frozen, peak 12.8 GiB, bundle round trip OK.
  After each epoch: `v15_prep/postpci_val.sh EPOCH cuda:3` + validation r / ICC (17), L, prox/mid pressure, dominance AUROC.
  **02:19 UTC: stopped at study 25 (DataLoader timeout, 180 s).** Cause: another project's MIMIC-IV-ECHO DICOM conversion
  (tmux `mimic_echo_convert`, 40 workers, since 00:23) saturates /media/data1; ffmpeg stream reads take 30-46 s. Not
  killed (not ours). `v15_prep/resume_when_io_ok.sh` (log `v15_prep/resume_watch.log`) probes 4 random training videos
  every 10 min and resumes with `--resume auto` after two probes with every read < 5 s.
  Resumed 03:06 UTC; supervisor `v15_prep/supervise_v15.sh` (log `supervise.log`) re-resumes on any crash. Epoch 0 saved 10:33.
- 2026-11-14 14:40 UTC **v15 epoch 0 validation** (`v15_prep/v15_score.py 0` -> `v15_val_score_epoch0.json`; 4,647 studies):
  all-17 r .4947 (v13 e0 .5061, v14 e2 .4955) -> **gate fails by .0013**; distal-4 .4290 (gate .429, passes at the line).
  L .1494 vs v13 .1341, +.0153 [.0035, .0304] (L >= .144 and CI > 0 met). Thrombus study AUROC .818 (v13 .793). Prox/mid
  LAD pressure .738 (v13 .742, v14 e2 .755). Dominance AUROC .925 (agreement >= .9, n 3,764) / .897 all. 13 / 17 segments
  below v13 (largest: D1 -.023, bx -.032). Anchor not yet restoring stenosis.
  Post-PCI read (cuda:1, `v15_prep/v15e00_val_postpci_score.txt`, `v15e00_val_post_rows_score.json`): step6 treated
  AUROC auroc_hard .833 [.806, .858] vs v10 e1 .802 (+.031 [.006, .054]) -> **gate ii met**; auroc_all .835. Relabelled
  val post rows (1,519 studies, 2,458 treated segments): treated residual MAE 24.2, r .169, mean predicted residual 24.4
  (targets mostly 0: the post read still over-calls residual), predicted >= 50 in 10.7%; stent AUROC .814; failed PCI .740
  (n 55); TIMI < 3 .589 (n 35). Epoch 0 status: gate fails (r), all other test-read conditions met.
  Robert 2026-11-14: the post-PCI residual over-call (stenosis-based post AUROC .50) is acceptable; no change needed.
- 2026-11-15 ~5:30 PM ET **v17 precondition: LLM label audit, PARTIAL (Fireworks account suspended mid-run).**
  `step3/v17_prep/label_audit.py` (sample / extract / judge / score; out `v17_prep/label_audit_v1/`). 200 TRAIN reports
  (curated_v15, seed 17): 150 with a weak-segment stenosis > 0, 50 random. Same de-identified Fireworks pipeline as stent imaging.
  Labels are the operator-entered HEMO fields (`{seg}_stenosis`), not parsed text; the Conclusion names the labelled weak
  segment in ~80-88% (`text_mention_rates.json`; posterolateral = "artère rétroventriculaire postérieure", now in the prompt).
  Only 98 of 200 extracted (all weak-positive stratum): then HTTP 412 "account suspended (monthly spending limit or unpaid
  invoices)" -> Robert must fix billing. On the 98: weak-segment pair disagreement 7.0% of 882 pairs; 28.3% of pairs where
  label or LLM > 0 (29 label > 0 / LLM 0, 31 label 0 / LLM > 0, 2 both > 0 but >= 20 apart); D1 19%, OM2 13%, OM1 8%.
  UNJUDGED (judge pass not run), so not yet a label error rate; the >= 10% precondition is undecided. Resume after billing:
  `python label_audit.py extract && python label_audit.py score && python label_audit.py judge && python label_audit.py score`.
- 2026-11-15 4:30 PM ET **v16 prep (no training; pre-registration draft for Robert).**
  - Validation-only teacher comparison (`step3/v16_prep/teacher_choice_val.py` -> `.json`): v12 is NOT the better pressure
    model on validation (prox/mid .734 vs v15 .744; paired v12 - v15 -.009 [-.058, .038]); its test lead (.721 vs .674) did
    not show on validation. Mean of v12 + v13 + v15 outputs: 17-seg r .522 / ICC .451 (v15 .500 / .428, v13 .506),
    pressure .768 (standardised; raw-logit mean .761) vs v15 .747, +.020 [-.008, .048]. Lesions: v15 alone (L .158; +v13 .160).
  - Draft v16 (`v16_prep/v16_prereg.md`): warm start v15 e1; anchor to the 3-model mean severity (weight 3); pressure
    distillation to the 3-model mean (weight .5, all pre-PCI rows); lesion distillation to v15 (weight 1); encoder_lr 2.5e-6;
    else v15. Gate: r CI overlaps v13 e0, L CI overlaps v15 e1, pressure >= v15 e1; select by pressure. Release on test:
    pressure paired CI > 0 vs v15 or CI overlap v12, stenosis and lesions CI overlap v15.
  - Plan preview (seed 16, plan sha e09703f9...; `v16_prep/plan_preview/`): 7,558 pre-PCI rows / 6,934 studies need teacher
    outputs. Cohort builder `cohorts/curated_v16/build.py` (run after the cache). Default-off code: `integrated_data.py`
    (teacher fields), `train_integrated_resumable.py` (`pressure_distill_weight`, `lesion_distill_weight`),
    `launch_integrated_resumable.py`; backups `v16_prep/backup_20261115/`. Smoke: cache recomputes v15's v13 anchors exactly
    (4 rows, max diff 0). Check before training: `v16_prep/teacher_check.py` (training-mode vs cache > .95).
- 2026-11-15 9:15 AM ET (system clock) **v15 TEST (locked epoch 1, read once; 3,194 studies / 2,941 patients).**
  | Test | CLIP | EchoJEPA | v4 | v6 | v12 | v13 | v14 | **v15** |
  |---|---|---|---|---|---|---|---|---|
  | stenosis macro AUROC 18 / 17 | .850 / .846 | .851 / .848 | .888 / .884 | .889 / .885 | .884 / .881 | .885 / .883 | .880 / .876 | **.877 / .877** |
  | mean r 18 / 17 (no LVP) | .313 / .333 | .438 / .449 | .453 / .474 | .494 / .513 | .500 / .519 | .503 / .521 | .487 / .504 | **.486 / .508** |
  | segments r > .5 (17) | 6 | 7 | 8 | 8 | 9 | 9 | 8 | 8 |
  | mean ICC(A,1) 18 / 17 | .179 / .190 | .284 / .300 | .382 / .404 | .405 / .426 | .447 / .465 | .446 / .461 | .442 / .455 | **.419 / .438** |
  v15 - v13 macro AUROC: 17 seg -.0056 [-.0092, -.0017], 18 seg -.0080 [-.0121, -.0040] (`v15_prep/paired_test/paired_macro_auroc.json`).
  v15 LVP (unsupervised) r .12 / AUROC .884, which is why the 18-segment numbers drop more.
  Lesion AUPRC macro / micro (v13 -> v15; bar = best of CLIP / EJ A / EJ B): calcification .117 / .181 -> .122 / .188 (bar .125 /
  .203); **thrombus .304 / .224 -> .402 / .321 (bar .410 / .305: micro bar MET, macro -.008)**; CTO .133 / .171 -> .139 / .160
  (bar .139 / .201: macro at the bar). Mean of the 6: v13 .1885, v15 .2220, +.0335 [.0121, .0512]; thrombus macro +.0976
  [.0251, .1594] (`v15_prep/paired_test/paired_lesions.json`).
  LAD pressure prox/mid (270): v12 .721 [.654, .785], v13 .689 [.624, .756], **v15 .674 [.605, .737]**; v15 - v13 -.015
  [-.059, .030]; v15 - v12 -.047 [-.094, -.002] (all positions .674; `v15_prep/paired_test/pressure_*_v15.json`).
  Post-PCI test (step6 benchmark, 754 studies): treated vs untreated-diseased AUROC .794 [.763, .826] vs v10 .782 (+.012
  [-.013, .036]); all-untreated .840 vs .815 (+.025 [.015, .034]); treated post read 23.5% vs v10 16.6% (`v15e01_test_postpci_score.txt`).
  Dominance test AUROC .923 (RCA-based labels, 2,943 studies, 203 left), .940 (agreement >= .9), .909 all labels.
  **Release rule (Robert, 2026-11-15; v15 -> JEPA 1.5; comparator deployed v13):**
  - Original (8:15 AM, before test): A r17 >= v13-.01 (.5075 vs .5113: FAIL) and macro >= v13-.01 (.877 vs .875: pass) -> A FAIL;
    B prox/mid >= v13-.01 (.674 vs .679) -> FAIL; C mean-6 > v13 and thrombus macro not lower -> PASS. -> NO RELEASE.
  - Final, post-hoc (9:50 AM, after test numbers seen): kept = per-model CIs overlap and direction agrees with validation.
    A kept (r and ICC CIs overlap / touch; down on validation and test). B: CIs overlap (.605-.737 vs .624-.756) but direction
    differs (validation v15 - v13 +.002, test -.015) -> not kept on the strict reading. C passes (+.0335 [.012, .051]).
    -> **NO RELEASE on the strict reading (B direction clause)**; RELEASE if a +.002 validation difference counts as "no direction".
    Robert's call. Release not started.
- 2026-11-15 7:20 AM ET **v15 epoch 2 validation; selection LOCKED on epoch 1 before any test inference.**
  | Validation (4,647) | v13 e0 | v15 e0 | v15 e1 | v15 e2 | rule |
  |---|---|---|---|---|---|
  | all-17 mean r | .506 | .4947 | **.4999** | .4994 | >= .496 |
  | distal-4 mean r | .439 | .4290 | **.4335** | .4240 | >= .429 |
  | mean ICC (17) | .447 | - | .428 | .436 | |
  | L | .134 | .149 | **.158** (+.024 [.013, .038]) | .160 (+.026 [.014, .038]) | max among passing; >= .144, CI > 0 |
  | post-PCI auroc_hard | v10 .802 | .833 | **.823** | (read running) | >= .80 |
  | prox/mid pressure | .742 | .738 | .744 | .745 | reported |
  | dominance AUROC (agreement >= .9) | - | .925 | .934 | .944 | reported |
  Gate: e0 fails (all-17), e2 fails (distal-4 .424), e1 passes -> **epoch 1 selected**; test conditions met. Evidence
  `step3/v15_prep/selection_evidence.json`; protocol `step3/integrated_final_eval_protocol_v15_v15_curated` (sha 1bc1e81f...,
  same 3,321 curated test bags / 18,061 videos as v14); lock `step3/integrated_v15_curated_test_eval_v1/validation_selection.json`
  (epoch 1, ckpt b997d2327839, lock 259b293605f9). Test inference started on cuda:3.
- 2026-11-15 ~12:05 PM ET **DeepCORO-JEPA 2.0.0 (v15) LIVE on MHI PACS-AI** (Robert authorised in the PACS-AI-backend
  session: "Don't wait for Jacques ... I'm the owner"). Local build image id sha256:6c063f12..., source a2a548f4 (draft PR
  #458, not published, no registry digest); torch 2.11 cu128; thrombus .40; rollback container deepcoro-jepa-pre-2.0.0-
  f118f6084c72 (1.4.1 / v13) stopped. Incident: predictions failed ~11:46-12:03 ET (peakMemoryMiB 16000 exceeded the gateway
  budget; reset to 11000). Checks: verify-model source PASS, 3 real studies at 2.0.0, all 37 stored results render. Open:
  image verification (no digest), first automatic ingestion at 2.0.0, docs/examples, PR #458 draft. `v15/deployment/post_deploy.md`.
- 2026-11-15 PACS-AI-backend on JEPA 1.5.0: source port started (branch feat/jepa-1.5.0-v15 from master = 1.4.1), not
  deployed. Live MHI is **1.4.1** (Robert: thrombus flag threshold 0.40 override; rollback target = 1.4.1). Blockers: official
  images only from Jacques' post-merge "Publish inference model image" workflow (runner broken, six failed runs; Jacques
  messaged; Robert: "In all cases follow Jacques"), and the MHI server's HF token is expired (401). It will finish the PR,
  verify-model source, and a local dev build for parity / rendering only; putting a dev build live is Robert's decision in
  that session. Thrombus at 0.40 on v15 validation: 166 flagged, PPV .26, sens .215 (spec_99 .0648: PPV .087, sens .395).
  **Robert: "0.40 is good"** -> thrombus flag threshold stays 0.40 for v15 / 1.5.0 (relayed to PACS-AI-backend).
  **Container renamed 2.0.0** (Robert in PACS-AI-backend session: "Update to 2.0"; model v15, header v15-cal1). Built and
  GPU-tested on MHI (draft PR pacs-ai-backend #458; 158 tests; verify-model source PASS; torch 2.11.0+cu128 because the MHI
  driver is CUDA 12.8; v13 weights in the 2.0.0 image reproduce stored 1.4.1 results exactly). NOT deployed: official image
  needs Jacques' publish workflow (broken) and the MHI HF token is expired; dev-build-live is Robert's call there. v15 vs v13
  on 3 real studies: mean |stenosis diff| 4.5-10.4 points (max 34), 6-8 of 17 display categories change per study, one CTO
  flag moved prox LCx -> prox LAD. Dossier fixed (2.0.0 / 1.4.1 names, vendored echojepa_src import, Dockerfile v15.1,
  NAS path aliases); still OVERALL PASS. Open: v15 parity under cu128 vs training-code reference (asked for outputs on 2-3
  validation studies), peak GPU memory 13.9 GiB vs declared 11 GB.
  **cu128 check (here, uv env torch 2.11.0+cu128 on Blackwell):** runs on Blackwell; not bit-identical to the evaluated
  model (24 studies: median |diff| .2 pts, max 15.5, 16 call/category mismatches; same code under NGC torch = exact; decoding
  identical) but accuracy unchanged on 300 validation studies (17-seg mean r .4932 reference vs .4933 cu128; |diff| median
  .25, p95 2.9, max 49). `v15/deployment/parity_cu128.json`. PACS-AI memory: peakMemoryMiB raised to 16000 (13.1-14.8 GiB seen).
- 2026-11-15 ~10:30 AM ET **Robert: DEPLOY v15 as JEPA 1.5** ("Yes, deploy, because ... if you take the 95% confidence
  interval, they're all the same, except improvements in some areas"). Test: stenosis r .508 [.495, .519] vs v13 .521
  [.510, .533]; ICC .438 vs .461 (CIs touch); prox/mid pressure .674 [.605, .737] vs v13 .689 [.624, .756] (v12 .721);
  lesions mean of 6 AUPRC .222 vs .189 (+.034 [.012, .051]); thrombus .402 / .321 vs .304 / .224 (micro beats EJ bar .305);
  post-PCI .794 vs v10 .782; dominance .92. Release per `model-publishing` (dossier) + `pacs-ai-model` deploy.
- 2026-11-15 ~10:30 AM ET **Robert approved deploying v15 as DeepCORO-JEPA 1.5** ("Yes, deploy, because ... if you take the 95%
  confidence interval, they're all the same, except improvements in some areas"). Release done ~1:00 PM ET except the container:
  - Weights `/media/data1/models/DeepCORO_JEPA/v15/model.safetensors` sha256 `23b8255ba908...c54c` (epoch_01.pt sha b997d232...).
  - HF `heartwise/DeepCORO_JEPA` branch `v15`, tag `v15.1` = `ab6d12f7aa6c547cfdf5b47d3517d95566f6de0c` (LFS sha verified); main unchanged.
  - Release dossier `/media/data1/models/DeepCORO_JEPA/v15/` (skill model-publishing; `check_dossier.py` OVERALL PASS): decision,
    training, data, performance (train / val per epoch / test), thresholds (`v15_prep/derive_thresholds.py`, validation only;
    pressure prox/mid; dominance .0383), display mapping refit (T0 9.5; 21.5 / 34.5 / 49.5; CV exact .649, QWK .583), explainability
    (galleries TP/FP/FN, OUTPUT_GUIDE.md), validation exports, evaluation scripts, parity. Code `code_v15/` = deploy package.
  - Deploy package `deploy/deepcoro_jepa`: model code from the v15 source (lesion pooler, dominance, procedure heads), new outputs
    `study_*_prob`, `dominance_left_prob/_pred`; LVP flagged unsupported; v13 weights reproduce identically (backward compatible).
    Parity on 24 validation studies: max |diff| stenosis .0005, probabilities 5e-6, 0 call flips.
  - W&B release run 8n8j9y81 (model artifact, links training run 2563ce01).
  - PACS-AI container 1.5.0: handed to the PACS-AI-backend session (build, verify-model source/image, deploy with 1.4.0 kept stopped,
    post-deploy check); it confirms with Robert in its own session. Pending: PR, image digest, post-deploy check.
  - Notion Models page (DeepCORO-JEPA) updated with the v15 / 1.5.0 section and properties.
- 2026-11-15 9:40 AM ET **v15 TEST stenosis (epoch 1, read once; 3,194 studies / 2,941 patients)**: 17-seg mean r .508
  [.495, .519] vs v13 .521 [.510, .533], v12 .519; ICC .438 vs v13 .461; macro AUROC .877 vs v13 .885. Paired bootstrap
  (`v15_prep/paired_test/paired_r_icc.json`): v15 - v13 r -.014 [-.020, -.008], ICC -.023 [-.028, -.017]; v15 - v12 r -.011
  [-.019, -.004]. Original release rule: A fails (r needs >= .511). Robert then (post-hoc, after seeing these): "a 1% drop
  is noise; use 95% CIs; if they overlap and stable" -> separate model CIs overlap for r (ICC touches), paired CI excludes 0.
   Post-PCI test treated AUROC .794. Lesions / pressure pending.
  **Robert ~9:50 AM ET: per-model CI overlap counts as kept, even touching ("that's fine, even if it sits right on the
  line") -> stenosis A kept; go forward with v15 if the other metrics improve** (B pressure kept by the same CI rule, C
  lesions improved). Release follows `model-publishing` (dossier) + `pacs-ai-model` deploy once lesions / pressure are in.
- 2026-11-15 8:15 AM ET **Robert: release v15 to PACS-AI as JEPA 1.5 if, on TEST, it beats the current models, or keeps
  stenosis and pressure while improving lesions.** Rule written before any v15 test number was seen (comparator = deployed
  v13 epoch 0; v12 shown for pressure): (A) stenosis kept = 17-segment mean r >= v13 - .01 AND macro AUROC >= v13 - .01;
  (B) pressure kept = prox/mid LAD pooled AUROC >= v13 - .01; (C) lesions improved = mean of the 6 lesion AUPRCs (calcif /
  thrombus / CTO, macro + micro) > v13's, thrombus macro not below v13. Release if A and B and C (or if v15 beats v13 on
  stenosis r, pressure and lesions outright). Release = HF tag + NAS + PACS-AI container 1.5.0 with the display mapping
  refit on v15 validation (same method as cal1), handled with the PACS-AI-backend session.
- 2026-11-14 10:40 PM ET **v13 display-calibration inputs for PACS-AI PR #447** (Robert: refit the stenosis display
  rebalancing on v13, then roll out): validation-only per-segment raw severity + report stenosis for v13 e0 and v12 e1 at
  `/media/data1/models/DeepCORO_JEPA/v13/calibration_inputs_2026-11-14/` (83,646 rows each); path sent to the PACS-AI-backend
  session (Remote Control, no read receipt). Its v12 cut-points (10/23/35/49, 59,800 segments) are not reproduced here by
  max-agreement (collapses to normal) or quantile matching (v12 16/25.8/32.5/38; v13 15.3/24.9/31.6/37.0, 73.8% exact);
  waiting for its method before any rollout.
  Method (per PACS-AI-backend, being confirmed): t0 for normal via `pick_t0(tol=.002)` (any disease), then integer knots for
  30/50/70 maximising weighted kappa (linear vs quadratic unconfirmed). LVP decision (relayed from Robert via PACS-AI-backend):
  ship the mapping fitted WITHOUT LVP rows, applied to every displayed segment including LVP.
  **Refit done and cross-checked (11:30 PM ET):** v13 e0 validation without LVP (78,999 rows): T0 10, knots 23 / 37 / 51
  (quadratic-weighted kappa .586, exact agreement .657; raw display .220 / .402). Exact method: clip 0-100; T0 = largest
  cut in 0..40 (step .5) with Youden J (report > 0) within .002 of max; integer knots T0+1..79, c-b <= 40, max quadratic
  kappa over 0 / <30 / 30-49 / 50-69 / >=70. Reproduced independently here (`scratchpad fit_exact.py`): identical; v12 file
  gives 10.5/22.5/35.5/49.5. pacs-ai-backend commit d2c703c3 (branch feat/jepa-stenosis-display-calibration, PR #447);
  JEPA 1.4.0 not rolled out yet. **Caution:** the earlier v12 mapping (10/23/35/49) was fitted on the v12 TEST split
  (59,778 rows); never released, now replaced; do not quote any v12 test number that involves the display mapping.
  **Robert approved the 1.4.0 rollout (2026-11-14 ~11:45 PM ET)**; relayed to PACS-AI-backend to merge / deploy and report
  back. Standing rule from Robert: future display-mapping refits roll out automatically if, on validation only, both exact
  category agreement and quadratic-weighted kappa beat the deployed mapping on the same rows; otherwise report, don't deploy.
  PACS-AI-backend (11:55 PM ET): deploying 1.4.0 from branches (mapping d2c703c3 + report drawing changes in the same image;
  cardio-agent pin feat/jepa-1.4.0-pin f0d0523); NOT merging draft PR #447 without Robert's word in its session; the
  auto-rollout rule must be confirmed by Robert in that session before it applies there.
  **DeepCORO-JEPA 1.4.0 LIVE** on the PACS-AI server (MHI staging tenant), ~11:20 PM ET 2026-11-14: image
  deepcoro-jepa-local:1.4.0-a33aa2c8 (branch feat/jepa-report-lesion-drawing = d2c703c3 mapping + drawing commit; weights
  unchanged); below T0 prints "normal"; rollback container deepcoro-jepa-pre-1.4.0-bb390667ab4e kept stopped. Pins:
  study-service JEPA 1.4.0 (cardio-agent f0d0523), api-pacs registration, ingestion job. Check: all 30 stored JEPA results
  render (older ones now show calibrated values, recomputed from stored raw); 3 new runs at 1.4.0 carry display_pct /
  display_category. Not verified: automatic ingestion of a new study at 1.4.0; flagged-never-normal rule on v13 data.
  PR #447 / #454 / #439 now merged to pacs-ai-backend master (reported 2026-11-15). Refit variants (per vessel / main vs
  branch / per segment) did not beat the single cal1 mapping on both QWK and exact agreement -> live mapping unchanged.
  2026-11-15 ~7:45 AM ET: exported v13 validation predictions WITH probabilities for display work
  (`/media/data1/models/DeepCORO_JEPA/v13/calibration_inputs_2026-11-15/`): no-LVP 22,038 flagged significant at the
  balanced thresholds, 3,965 of them raw < 10 (would print "normal" without the flagged-never-normal override).
  PACS-AI-backend result on that export (CV, no LVP): adding prob_significant does not improve the displayed category
  (QWK .586 / exact .663 vs .585 / .655). The live rule "flagged and raw < 10 -> shown mild" touches 3,965 rows: 85.6%
  report 0%, 7.2% report >= 70%. With rule QWK .582 / exact .616 / report>=70 shown normal 8.8%; without .586 / .657 /
  13.0%. Decision (keep / drop / tighten the rule) is Robert's; nothing rolled out.
- 2026-11-14 7:15 PM ET (times in ET from here on, Robert's request) **v15 epoch 1 validation** (`v15_val_score_epoch1.json`):
  all-17 r .4999, distal-4 .4335 -> **gate passes**; ICC .428 (v13 e0 .447); L .1584 vs v13 .1341, +.0244 [.013, .0375];
  thrombus study AUROC .828; prox/mid pressure .744; dominance .934 (agreement >= .9). Post-PCI auroc_hard .823 [.792, .852]
  -> gate ii met. **Epoch 1 meets every test-read condition**; selection waits for epoch 2 (max L among gate-passing epochs).
  Training sped up after the NAS freed: epoch 1 saved 1:50 PM ET; epoch 2 at study 1,800 at 7:15 PM ET.
- 2026-11-12 12:45 UTC **Deployment: the model is now called DeepCORO-JEPA and ships yes/no calls (v12, no retraining).**
  - **Name.** "DeepCORO-JEPA" everywhere (earlier working name: DeepCORO-Integrated). The DeepCORO-CLIP containers are
    other models and keep their names. Deploy package `deploy/deepcoro_jepa/` (`deploy/deepcoro_integrated` is a link to it).
  - **Deployed version: v12 epoch 1** (v13 is not better on test; v14 is not finished). Weights unchanged, sha256 `cc9d84a3...`.
    (Later the same day v13 was released as container 1.1.x; see the entry "v13 released for PACS-AI".)
  - **Thresholds** (`step3/v12_prep/derive_thresholds.py` -> `v12_prep/thresholds_v1/{thresholds.json,report.json}`): chosen on
    **validation only**, rule of the deployed DeepCORO-CLIP checkpoint (highest geometric mean of sensitivity and
    specificity; positive when the probability is strictly above the threshold). Test is reporting only.
    | Output | Operating point | Threshold | Test sensitivity | Test specificity | PPV | NPV |
    |---|---|---|---|---|---|---|
    | FFR <= .80 (n 76, 29 abnormal) | balanced (default) | .4396 | .59 | .70 | .55 | .73 |
    | | high_sensitivity | .1831 | .90 | .36 | .46 | .85 |
    | | high_specificity | .6859 | .28 | .87 | .57 | .66 |
    | iFR <= .89 (n 198, 97 abnormal) | balanced (default) | .6141 | .61 | .73 | .69 | .66 |
    | | high_sensitivity | .1136 | .90 | .30 | .55 | .75 |
    | | high_specificity | .8719 | .36 | .90 | .78 | .59 |
    Segment flags (18 thresholds, .0007 for the posterior LV branch to .27 for mid LAD): test mean sensitivity .807,
    specificity .798, PPV .248, NPV .980 (DICOM path .811 / .798).
  - **Finding: the old flag rule was nearly blind.** "Estimated stenosis >= 70% (left main 50%)", which the PACS-AI
    container used, has a mean per-segment sensitivity of **.139** on test (specificity .996; prox LAD .067), because the
    estimated percentage is pulled toward the mean. The probability thresholds give .807 / .798. At study level ("any
    segment flagged"): old .477 / .983, new .963 / .614, so 39% of studies without a significant lesion get at least one
    flag. Flags are a prompt to look, not a diagnosis.
  - **Hugging Face:** `heartwise/DeepCORO_JEPA` (private, renamed from `DeepCORO_Integrated`), tag `v12.1` = commit
    `49c8ddf` (v12 weights + `thresholds.json`; `inference.py --operating-point`, `*_pred` columns). Tag `v12` = 927beaf.
  - **PACS-AI PR HeartWise-AI/pacs-ai-backend#415** (merged into `master` on 2026-11-12 15:19 UTC as `82492f2`, squash, admin
    override on Robert's request, after the bot review comments were addressed; container 1.0.0 = v12):
    folder `model-examples/DeepCORO-JEPA`, image `heartwisehub/deepcoro-jepa`; new `"Thresholds"` block in
    `models/config.json` (`path`, `pressure_operating_point`); per segment `prob_threshold` and `significant`; LAD
    physiology `ffr_abnormal`, `ifr_abnormal`, thresholds, `operating_point`; flagged segments come from the probability;
    all dependencies pinned. Executed: container tests 12 passed, repository script tests 131 passed, 4 real test studies
    through the container with a fresh `v12.1` download (80 of 80 calls equal the Hugging Face `inference.py`; 1.2 to
    5.2 s per study; peak 7.5 GiB), unreadable-DICOM failure path. **Not executed: the Docker build** (no Docker here).
  - **Records:** NAS `/media/data1/models/DeepCORO_JEPA` (link to `DeepCoro_Integrated`; `v12/thresholds.json`,
    `verification_2026-11-12/`); W&B `2zd31uk8` (tags v12, val, thresholds); Notion Models row = deploy guide; Notion
    Experiments row `4160855e87b6815d933bcdf182197ba1`; decision tree node P10 (green, `decision_tree_20261112d.png`).
  - **EchoJEPA training code: PR HeartWise-AI/EchoJEPA#49 merged into `main` as `6a747df` (2026-11-12 14:08 UTC,
    forced merge on Robert's instruction; Codex no findings, CI passed).** Adds `pooling_mode: region` to
    `study_multitask_frozen`, the DeepCORO-JEPA config, the fine-tuning example
    `configs/eval/vitl/study_multitask_deepcoro_jepa_finetune_example.yaml` with the data description, the bundle
    converter and 53 tests; docs `docs/study_multitask_probe.md`, section "Fine-tuning on your own angiograms". No
    accuracy number has been reproduced through this path (smoke-tested only); it uses the shared frame reader, not the
    peak-opacification sampler. Worktree `/volume/repos/EchoJEPA-deepcoro-jepa`.
  - **The released v12 does not convert with that example config** (the config has the calcification / thrombus / CTO
    readouts and `study_pooler`, v12 has neither). Helper `deploy/finetune/prepare_v12_finetune.py` downloads HF `v12.1`,
    writes a v12 config (stenosis + FFR/iFR heads, 40 target columns) and converts the weights. Smoke runs (8 train / 4
    validation studies, 4 optimizer steps, bf16): 6 trainable blocks loss 1.227 -> validation .769; encoder frozen 7.4 GB;
    6 blocks 11 GB at step 0 and above 20 GB on studies with many runs (finished under a 30 GB cap). Not run:
    `--test_only` with the v12 config, any full training. The helper and a peak sampler are not in the EchoJEPA
    repository yet (needs a new PR; ask Robert).
  - **Stanford (Jimmy Zheng, FAME 3):** email sent from Robert's Gmail on 2026-11-12 14:34 UTC to Jimmy, cc Jacques
    (William Fearon not copied): results, access, how to pull and run `v12.1`, how to fine-tune (helper attached and
    pasted inline), and what is not verified. Access was already in place, nothing changed: GitHub `jimmyz-cv` in the
    HeartWise-AI organization (EchoJEPA is public), Hugging Face `jimmyzheng1` reader in `heartwise`.
- 2026-11-12 **v13 released for PACS-AI** (requested by Robert; v12 stays the better model for pressure):
  - **Model:** v13 epoch 0, unchanged. Hugging Face `heartwise/DeepCORO_JEPA` (private) branch `v13`, tag `v13.1` =
    `8144d015bfdd2a6fa4f18e859f1cb8da0cb8689e`; `main` is still v12. Weights sha256 `370e14c5…fe729`. NAS:
    `/media/data1/models/DeepCORO_JEPA/v13/`, `code_v13/`, `verification_2026-11-12_v13/`.
  - **Thresholds** (validation only, file `thresholds.json`): stenosis per segment `balanced`; pressure `balanced`
    (FFR 0.2644, iFR 0.4337); lesions default `specificity_99` (calcification 0.2225, thrombus 0.0851, CTO 0.1570).
    Test at these points: stenosis macro sensitivity .80, specificity .80, PPV .25, NPV .98; default lesion point
    sensitivity 19% / 51% / 37%, PPV .27 / .10 / .21.
  - **PACS-AI:** PR #419 merged into `master` on 2026-11-12 15:33 UTC as `5b3a825` (squash, admin override on
    Robert's instruction) = container **1.1.0**. PR #415 (v12, container 1.0.0) merged 15:19 UTC as `82492f2`.
  - **Slip:** #419 was merged with four Sourcery inline comments unanswered (they arrived just before the merge and
    the merge command did not gate on them). Rule since then: read inline comments in a separate step before any merge.
  - **Follow-up PR #420** (`fix/deepcoro-jepa-v13-review`, commit `6803b19`, container **1.1.1**): MERGED by Jacques
    Delfrate (the requested reviewer) on 2026-11-12 15:54 UTC as `e0b6de4`, so `master` now holds 1.1.1 and the
    image should be built from `e0b6de4`. Codex review: no findings. Content: probabilities returned with 6 decimals (was 4) and every
    call taken on the returned value; diagnosis and HTML report never print a probability on the wrong side of its
    threshold; `load_thresholds` keyword-only; OpenAPI describes the lesion fields. Why 6 decimals: calls that
    differ from the unrounded rule on validation + test (7,968 studies) are 44 stenosis / 3 default lesion with 4
    decimals, 0 / 0 with 5 and with 6 (3 of about 860,000 lesion calls at the two non-default points with 6). In
    1.1.0 a probability shown at its threshold next to a positive call occurs for 17 of 59,778 stenosis calls on
    test (all `lvp`, threshold 0.0006) and 2 calcification calls. Hugging Face `inference.py` is unchanged (calls
    on the unrounded probability, 5 decimals written); an aligned `v13.2` is optional.
  - **PR #421** (`test/deepcoro-jepa-call-checks`, tests only, no version change): MERGED by Jacques Delfrate on
    2026-11-12 15:58 UTC as `91cc8e4`. It answers two Sourcery comments that arrived on #420 after its merge (the
    test now checks the CTO probability with its flag and reads the report row cell by cell).
  - **PR #422** (`test/deepcoro-jepa-report-row`, tests only, one assertion, force-merged 2026-11-13 as `4ac4335`; was: Jacques requested, NOT to be
    self-merged): a Sourcery comment on #421, 28 s before its merge, was right that the row check sliced off the
    stenosis cell. The assertion now compares all seven cells; the test fails when the stenosis, threshold or flag
    cell of `render_html` is altered (each tried). 18 container tests pass. Container code is identical from
    `e0b6de4` on, so the image can be built from `e0b6de4` or any later `master`.
  - **Structure check (17:00 UTC):** Jacques added a verification skill and script to pacs-ai-backend (PR #423,
    `cf09a93`: `.claude/skills/pacs-ai-model-verification/SKILL.md`, `scripts/verify-model.py`, CI workflow
    "Model verification"). It checks that the configuration files are there and that the container plugs into
    PACS-AI; it does NOT test predictions. Run on DeepCORO-JEPA 1.1.1 at `cf09a93`, `source` mode with
    `--run-model-tests`: 8/8 PASS (required-files, manifest, image-repository, release-contract, shared-helpers,
    openapi, source-artifacts, model-tests 18 passed). Same with the PR #422 change applied. `image` mode not run
    (no published image digest; no Docker here). Evidence JSON in scratch `verify_skill/`. Skill copied to the
    Notion skills database (page `4160855e87b68106991fcb60a224a279`) and cross-referenced from the
    `pacs-ai-model-deployment` skill page. The user will run the Docker build / run steps themselves.
  - **Records:** W&B run `xm58vd7a` (tags v13, val, thresholds, deploy: thresholds, test numbers at each operating
    point, rounding counts, container check); Notion Experiments row "v13 thresholds + release v13.1 for PACS-AI"
    (`4160855e87b681c39b94d2275aa9b9f0`); Notion Models row deploy guide now covers v12 and v13.
  - **Verification (sample, not the full test set):** `inference.py` on training videos, 120 studies: equal to the
    locked predictions. On DICOM, 40 studies: 33 identical, 7 with H.264 training videos differ (9 of 2,960 calls).
    Container code on the same 40 studies (1.1.0 and again 1.1.1): all 2,960 calls equal to `inference.py` on
    DICOM, 2 passes, peak GPU 8.57 GiB. Not done: Docker build or run, call through the PACS-AI backend, full test
    set from DICOM.
  - **Slack:** the ping to Jacques for deployment at MHI exists only as a DRAFT in #pacs-ai-platform (the channel is
    shared with an outside organization, so the tool cannot send); Robert has to send it; the draft predates the merges, so it should name commit `e0b6de4` (container 1.1.1).
  - **EchoJEPA PR #49** (training code for DeepCORO-JEPA through the study probe) merged 14:08 UTC as `6a747df`.
    Open item from its parity check, not verified here: the research model's stenosis estimate differs by up to 19
    points between float32 and bf16 (bf16 is what training, evaluation and the container use).
- 2026-11-11 **Skill `auto-research`** (procedure distilled from this campaign): `/root/.claude/skills/auto-research/`,
  Notion https://app.notion.com/p/4150855e87b681eab6c4f34a81cfba0d (HeartWise AI Skills), announced in Slack #general.
- **Notion handoff (keep in sync with this file):** https://app.notion.com/p/4130855e87b6813c9fedd4bb44903a6f

## 0. Latest (2026-11-05): v8 is the best single model
v8 = v6 continued 2 x 7,500 studies, MSE (epoch 0 locked by the pre-registered distal rule). Locked curated test, 3,194 studies / 2,941 patients:

| Model | Macro AUROC | Mean r | r > .5 | Mean ICC(2,1) | ICC > .5 |
|---|---|---|---|---|---|
| DeepCORO-CLIP | .850 | .31 | 6/18 | .18 | 5/18 |
| EchoJEPA | .851 | .44 | 7/18 | .28 | 6/18 |
| v4 | .887 | .45 | 8/18 | .38 | 7/18 |
| v6 | .889 | .49 | 8/18 | .40 | 7/18 |
| v8 | .891 | .51 | 9/18 | .44 | 8/18 |

v8 - v6 AUROC +.0024 [.0002, .0045]. Still r < .5: posterolateral .48, OM2 .45, D1 .43, dist LAD .41, OM1 .38, dist LCX .30, D2 .29, bx .29, LVP .23.
Files: `step3/integrated_v8_curated_test_eval_v1/`, `step3/r_icc_five_models_v8/`. W&B cb5xvn4b. Notion row 40f0855e (done).

## 1. Goal and hard constraints

| Target (test split) | Goal | Historical result (pre-audit) | Current gate status |
| --- | --- | --- | --- |
| Stenosis macro AUROC vs EJ and DeepCORO-CLIP | lower 95% CI of paired Δ > −0.02 against each | 0.877 vs 0.862, legacy Run 24, before audit | Main v2 test .8584: Δ vs EJ +.0074 (+.0005, +.0146), vs CLIP +.0101 (+.0032, +.0170); passes; ancestry open |
| Pearson r, distal LAD | > 0.5 | 0.37 (Run 23) | Unmet: main v2 .2604 (warm .2500) |
| Pearson r, distal LCX | > 0.5 | 0.28 (Run 22); 0.23 (Run 23) | Unmet: main v2 .2327 (warm .2435) |
| Pearson r, PDA | > 0.5 | .54 (Run 24), before audit | Unmet: main v2 .4049 (warm .3860) |
| Pearson r, posterolateral | > 0.5 | .37 (Run 23), before audit | Unmet: main v2 .2865 (warm .2996) |
| LAD FFR/iFR AUROC, image-only | ≥ 0.75 | .721 (Run 7), before audit | Unmet: warm FFR .7252 / iFR .6992 / pooled .7023 |
| Calcification macro + micro AUPRC vs EJ and CLIP (new 2026-11-03) | point estimate ≥ each baseline (AUPRC gate; ratio CI reported) | CLIP .116 / .180; EJ-FT A .125 / .203; B .123 / .203 → bar .125 / .203 | Baselines done (A = EJ-FT native lesion heads, B = frozen EJ-FT + linear probe; `lesions_v1/score_clip_B_A_v1`); v3/v4 have no lesion output → v6 |
| Thrombus macro + micro AUPRC vs EJ and CLIP (new 2026-11-03) | point estimate ≥ each baseline (AUPRC gate; ratio CI reported) | CLIP .331 / .224; EJ-FT A .343 / .237; B .410 / .305 → bar .410 / .305 | Same as above; very sparse test positives (80 in macro) |
| CTO macro + micro AUPRC vs EJ and CLIP (new 2026-11-03) | point estimate ≥ each baseline (AUPRC gate; ratio CI reported) | CLIP .125 / .170; EJ-FT A .112 / .165; B .139 / .201 → bar .139 / .201 | Same as above |

PDA and posterolateral replaced distal RCA (user, 2026-10-28).

**Deployment constraint (user, 2026-10-28):** targets count only for **one model, one or two forward passes per study, no
ensembles** (no seed averaging, no stacks, no multi-member segmentation at inference). Ensembles are upper-bound
benchmarks only. Legacy MIL2 uses external segmentation/crop/token caches and remains a reference. The new integrated
bundles produce their own masks/crops with measured two-call inference; accuracy and other goal requirements remain.

Stop-hook goal (user): don't stop until thresholds are met; send photos of results and masks; log every run to W&B
and Notion.

## 2. Logging conventions

- **W&B:** entity `mhi_ai`, project `deepcoro-segmentation`, groups `step1-benchmark`, `step3-seg-aware` and
  `step5-physiology`. Log every run, with images.
  Name and tag every integrated-model run with its version (`vN`) and a kind (`train`, `test`, `screen`, `lesions`,
  `figures`). Notion Experiments rows of retired versions get Status `archived`.
- **Notion Experiments database:** data source `collection://f0e3e52b-7fa3-442c-9ef5-5f868ed0a350`, one row per run.
  - Row properties: Run, Status, Step, Date, Eval set, r dist LAD, r dist LCX, Config, Notes, W&B, Gate met.
  - Runs 1–26 plus an ICC row exist.
- **Other Notion pages:**
  - Plan: `4060855e87b6813a9b76ffdd0e36aaa6`.
  - Overview with Mermaid chart: `4070855e87b681db9e88c1a995ef7dfd`.
  - Phases hub: `4070855e87b681ac84ebde1ab5391b75`.
  - Directions hub: `4070855e87b681278659c6e77c8a499b`. It includes "Single-model, single-pass" (`4070855e87b68133bfbae6da05ddae73`), which holds the ranked plan from the literature agents.
- **Git:** continuation work is uncommitted. Attribute any future commit to its actual contributors; do not reuse
  an unrelated prior assistant's coauthor or session metadata. Keep caches, private identity keys, and patient data out of commits.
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
  OMP_NUM_THREADS=4`. From `experiments/step3`, run `source cpu_limits.sh` before sklearn jobs.
- **Startup segfaults.** About 25% of EchoJEPA training launches segfault at startup (EXIT 139), more often when
  several start together. Stagger launches by about 90 s and wrap them in a retry loop; see `run_ft_all18.sh`.
- **Killing processes.** Never `pkill -f`/`pgrep -f` with a pattern that matches your own shell; kill by PID.
- **Waiting.** Use background `until grep -q DONE log; do sleep N; done` watchers, not chained sleeps.
- **Crop markers.** `crops.py` skips videos with an existing `.npz` or `.started` marker. A crash leaves `.started`;
  delete stale markers before re-running a set.
- **Checkpoints.** `finetune_mil.py` (Run 19) saved no checkpoints. `finetune_mil2.py` saves `best.pt`: head and query
  parameters plus the last 6 blocks.
- **Disk.** `/volume` has about 4.4 TB free; crop v4 uses about 500 GB.

## 8. Next steps (rewritten 2026-11-11 from nine literature notes, Slack/Notion and the v13 epoch-0 validation)

Sources: `experiments/literature/sota_20261111/` (angiography: foundation models, training methods, stenosis/lesions,
physiology) and `experiments/literature/crossdomain_20261111/` (other medical fields: rare lesions, severity grading,
hidden physiology, study-level architectures, unconventional supervision). Local checks:
`experiments/step3/next_steps_diag_20261111/`. Gains below are estimates, not measured. One epoch = 0.75 GPU-day.

### 8.1 How to read the four targets now

| Target | Status (test) | What the evidence says |
|---|---|---|
| Stenosis macro AUROC non-inferior | met (.884-.892 vs CLIP .850, EJ .851) | Level with or above published models (DeepCORO-CLIP .888/.89, Eschen .903/.833, CathAI .862). |
| r > .5 on all 18 segments | 9/18 | No published model reaches it on distal/branch segments (DeepCORO-CLIP .00-.23 internal, ours .27-.47). Report labels agree with independent readers at r ~.5 (MHI experts .50, core lab ICC .50). Val split (v13 ep0): weak segments fail on BOTH parts: any-disease AUROC .67-.80 and grading r within diseased .19-.41. |
| LAD FFR/iFR AUROC >= .75 | .721 | Independent validation of commercial angio-FFR lands at .73-.75; image-to-iFR is weaker and 73% of our labels are iFR. Val (v13 ep0, n 302): head .73 > model's own LAD stenosis .68, but REPORTED max LAD stenosis .84 (test .77; not an image-only ceiling, the percentage was probably written knowing the pressure result, see R113). In wired patients own vs reported max LAD r is .47 (.77 in all val) and the model reads a median 34% where the report says 50%. Within .03 of the cut-off every score is near chance (.57-.61; report .73). |
| Calcif / thrombus / CTO AUPRC >= best baseline | below (R110 refit closest) | The only published AUPRCs are ~.2 at these prevalences. Calcium and thrombus labels are noisy (site vs core lab kappa .42/.30; reports mention CT calcium in 25-69% of true cases). CTO labels are reliable (kappa .82-.91), so that gap is the model's. |

### 8.2 Now, no training (hours)

1. **v13 (R111)**: epoch 0 val passes the gate (all-18 .492, distal-4 .439), P .7316 (v12 .7264), L .134 (v11 .126),
   S 2.063. **DONE 2026-11-11:** epoch 1 failed the distal gate, epoch 0 locked and tested (section 0a, "v13 TEST"): no
   target newly met, v12 stays deployed.
2. **Severity rescale for ICC** (pre-registered in `step3/v13_prep/calibration_prereg.md`): per-segment mean/SD
   matching fitted on validation. Val ICC .435 -> .491 (= r), no training; r unchanged, MAE worse. Report raw and
   rescaled for all models.
3. **Crop audit** (`next_steps_diag_20261111/crop_audit.py`, v13 ep0, 1,492 val studies incl. every CTO/thrombus
   study): share of segments with no pass-2 crop among CTO / thrombus / diseased distal segments. Note: a segment
   without a crop still gets mask-weighted pass-1 tokens (`_pool_study`), so "no crop" is not "no input".
   **Result (2026-11-11, `crop_audit_v13ep0.json`, `crop_audit_v13ep0_long.parquet`):**
   - **D2 almost never gets a crop**: none in 92% of random studies (mean 0.09 crops per study); 214 of 255 diseased
     D2 segments and 43 of 45 with stenosis >= 70 have no D2 crop. The decoder's argmax mask rarely contains D2.
     D2 is the weakest segment (r .22). This corrects section 9.0 ("not crop coverage") for D2.
   - Other segments, no crop although the same coronary has crops: OM2 30%, posterolateral 26%, ramus 20%, lvp 18%,
     RCA segments 15-18%, mid LAD / OM1 / D1 / distal LAD 10-12%, the rest 3-8%.
   - No left-coronary crop at all in 7.9% of studies and no right-coronary crop in 2.6% (mostly bags of 1-2 runs), yet the
     report grades those vessels (e.g. 69 diseased mid-LAD labels). Small effect on r (+.01-.03 when excluded).
   - r with vs without an own crop (coronary imaged): distal LAD .47 / .12, distal LCx .41 / -.04, mid LCx .49 / -.01,
     OM1 .36 / .16, posterolateral .47 / .06, PDA .48 / .16, distal RCA .65 / .13, mid RCA .69 / .24. Confounded (poor
     runs, occlusions), so an upper bound on what better crop coverage can give.
   - Lesions: no crop for 28% of CTO segments (prox RCA 38/124, D2 15/16), 24% of thrombus, 20% of calcified, 22% of
     stenosis >= 70. Score split, crop / no crop (enriched subset, not comparable with the bars): CTO AUROC .91 / .80,
     AUPRC .31 / .18; thrombus AUPRC .24 / .10; calcification AUROC .90 / .82.
   - Consequence: crop fallback (borrow the parent / sibling segment's crop tokens, pooled with the segment's own soft
     mask; no extra encoder pass) moves to the top of 8.3, together with the lesion heads (same cache).
4. **Physiology reporting**: always show the head next to the model's own LAD stenosis and the reported stenosis,
   AUROC by distance from the cut-off, and a nested (added-value) test (`ffr_vs_own_stenosis.py`).

### 8.3 Ranked experiments (one model, two passes, no ensembles)

| # | Experiment | Target row | Evidence (source field) | Expected | Cost |
|---|---|---|---|---|---|
| 0 | **Crop fallback (R112 Part A, DONE: not adopted — +.008 all-18 r [.003, .013], D2 +.037, below the bar; lvp -.031)**: a segment with fewer than 4 own crops borrows its parent / sibling segment's crops, re-pooled with its own query and soft mask; no extra encoder pass. Screened head-only on the v13 ep0 cache (`v14_prep/r112_prereg.md`), then in v14 end to end. | r, lesions | Crop audit (8.2 item 3): D2 no crop in 92%, 7 segments >= 15%, 28% of CTO segments; r with / without own crop .47 / .12 (distal LAD), .65 / .13 (distal RCA). | D2 +.05-.20 r; +.01-.02 mean r; upper bound confounded | cache 11 h (shared), fits minutes |
| 1 | **Lesion heads rebuilt on cached per-crop + pass-1 tokens (R112 Part B, DONE: no arm beats the refit control; L .131-.136 vs EJ B .170 with post-PCI videos, .143 diagnostic only, see R114 F)**: own token pooling per finding (not the stenosis-pooled vector), per-crop logits with top-k + max stream, losses at segment / vessel / study level, asymmetric loss, class-balanced sampling, AUPRC selection. CTO gets an absence path: pass-1 territory tokens, mask mass, neighbour-segment features, a "no crop" embedding. | Lesions | Classifier re-training beats end-to-end for rare classes (long-tail; EJ B here). Mammography GMIC: top-k +.013-.026, fusion +.02. Stroke CTA/DSA: occlusion is read from the territory and from mask absence, not from a crop (TopCoW: mask-derived presence >= 2x direct classification). | +.01-.03 AUPRC calcif/thrombus; CTO +.02-.06 if the audit shows positives without crops | 0.5 GPU-day to cache, then head-only |
| 2 | **Physiology v14 (CLOSED 2026-11-11. Head part screened in R113: FAIL — best head +.017 on validation vs a +.05 bar; offset, separate heads, ranking loss, token pooling and assumed labels add nothing measurable on frozen features. End-to-end part not run: 40-70% LAD lesions are already 30% of train studies and grading inside that range is equally weak in measured and unmeasured patients, r about .35-.40.)** Original plan: abnormal logit = offset from the model's own LAD stenosis + residual head on pass-1 LAD-territory tokens; separate FFR / iFR heads with a within-modality ranking loss; oversample 40-70% LAD lesions in the stenosis loss (the wired population, where grading is weakest); assumed labels at low weight for 0% (normal) and subtotal (abnormal) LADs, classification loss only. Judge on referred-range val AUROC, paired bootstrap. | FFR/iFR | CT-FFR: features beyond stenosis .84 vs .76, .92 vs .84. Alzheimer MRI: extremes-trained .70 vs .68 in the intermediate group. Local: reported stenosis .84 vs own .68. | +.01-.04 | 1-2 GPU-days |
| 3 | **Report re-extraction with a language model**: hedging words, ranges, sub-segment, lesion mentions the parser drops -> soft, reliability-weighted stenosis targets and fewer false "absent" lesion labels. First check what the parser already reads (2-4 h audit of 200 reports). Test labels re-extracted under a frozen protocol. | r, lesions | Chest radiograph: labeller quality alone +.04 AUROC (same images, same model); richer labels +1.1 points. | +.01-.03 r on weak segments; lesions possibly more | 2-3 GPU-days, 4-6 reader hours |
| 4 | **Ranking / consistency loss on known-order pairs** inside pass 2: treated segment before vs after PCI, same segment across projections, segment pairs within one report. Not as ordinary rows (v5 and v10 showed those lower r). | r | Retinopathy of prematurity: experts agree kappa .27 on grade but .84 on rank; pair-trained networks rho .87-.89. | +.01-.03 r, low confidence | 1-1.5 GPU-days |
| 5 | **Token-fusion study head**: keep several tokens per crop, let crops and views interact before the decision, instance dropout; hurdle output (any disease, then grade), since both parts are weak. | r | EchoJEPA multi-view probe: late averaging 12% worse MAE than token fusion, no view dropout 18% worse. Pooling-operator swaps alone do nothing. | +.01-.03 r | 1 GPU-day cached, then 2-3 |
| 6 | **Resolution audit, then native-resolution crops (audit DONE 2026-11-11: CLOSED — no larger sources exist. Stored videos 512 x 512 in 3,290 of 3,291; archive DICOM headers 512 x 512 in 399 of 400 sampled and in all 2,796 table rows with a matrix size; median .205 mm per pixel at the patient plane. Native-resolution crops are not possible with this archive.)** Original plan: share of studies with > 512 px sources and their pixel spacing (half a day). At ~.2 mm/pixel, 50% vs 70% in a 2 mm vessel is ~2 source pixels: the 512 px source, not the 320 px crop, is the limit. | r | Diabetic retinopathy: resolution alone AUC .942 -> .960; CT phantom stenosis bias 10.1% -> 2.3%. | +.02-.05 r only if native sources exist | 0.5 day, then 2-3 GPU-days |
| 7 | **Centreline-straightened, calibre-normalised crop that includes the proximal reference segment** (stenosis is a ratio). | r | Standard input for learned CCTA grading (ICC .879 vs experts). Geometry heads failed here (distal LAD r .28), so keep the learned head. | -.01 to +.04 | 2-3 GPU-days + 1-2 days code |
| 8 | **Encoder initialisation bake-off, frozen**: EchoJEPA-L vs V-JEPA 2.1 ViT-L (384). Read distal mask Dice and distal r. | r | V-JEPA 2.1 dense features far better than V-JEPA 2 (ADE20K 47.8 vs 24.4); nothing shown on angiography. | +.00-.03 | 1 GPU-day |
| 9 | **Study-level attentive lesion pooler trained end to end (v14 lesion part, from R114)**: per finding, a small attentive pooler (learned queries, cross-attention) over all un-masked pass-1 tokens of all views -> study vector -> 18 segment logits, added to the existing per-segment lesion logits; plus a study-level "any segment" loss. Same two encoder passes, no new pass, diagnostic videos only. Continue from v13 epoch 0. | lesions | R114: EJ-FT's poolers add L .145 -> .166 on its own inputs; on frozen v13 features no head beats the control (R112 B), so the pooler has to be trained with the encoder. Post-PCI videos would add about +.017 L but are outside the input rule. R114 F: on diagnostic-only validation videos EJ B is .143 vs v13 .135 (+.008 [-.008, .026]); the remaining lead is thrombus at study level (AUROC .848 vs .794). Pre-registered: `v14_prep/v14_prereg.md`. | +.00-.02 L on validation (lowered after R114 F), mainly thrombus; thrombus test bar (.410 macro) unlikely to be reached by this alone | About 17-18 h training on one GPU (about 14 GiB with the memory-only checkpointing, 20 GiB cap), plus three validation passes (as in `v14_prereg.md`) |

### 8.4 Needs readers or a decision from the PI

- **Multi-reader reference subset** (300-400 studies enriched for distal / branch disease; ~35-40 reader hours): readers
  rank pairs ("which segment is tighter") and adjudicate lesion flags, including model-ranked high-scoring "negatives".
  Used for checkpoint selection and as a second score. In diabetic retinopathy an adjudicated set of 0.2% of the data
  moved AUC .942 -> .986, and part of the gain was invisible against the routine labels.
- **Target wording**: for segments under ~4% prevalence report AUROC / sensitivity / NPV first; for physiology report
  added value over stenosis and a three-zone output (rule-in, grey, rule-out), as hybrid iFR-FFR does.
- **Operator identity** in report metadata (operator-offset head: 5-class error 23.8% -> 20.6% in retinopathy grading).
- **External physiology test**: Stanford FAME 3 (~680 LAD FFRs, channel #deepcoro-clip-ffr). On 2026-11-12 Jimmy Zheng
  was sent DeepCORO-JEPA `v12.1` (run as is first = external validation, then fine-tune through EchoJEPA `main`);
  waiting for his reply. Robert owes the auxiliary-variable (blood pressure) PR.
- **IVUS / OCT / CT linkage** for a calcium teacher (dense teachers needed ~100 patients elsewhere).

### 8.5 Not worth a run (evidence in the notes)

Gradient surgery (tuned static weights match it); LoRA, ViT-g, > 16 frames; continued self-supervised pretraining
below ~10M samples; unsupervised anomaly detection; text-to-image synthetic lesions without masks; graph priors on the
stenosis heads (they help naming, not grading); post-PCI rows as ordinary training rows; filling-time / flow features
at 15 fps; Monte Carlo dropout averaging (counts as an ensemble); pressure-head redesigns on frozen features (R113:
best +.017 vs a +.05 bar); oversampling 40-70% LAD lesions (already 30% of train studies; R113 range check);
native-resolution crops (the archive holds only 512 x 512 images); head-only refits on the frozen v13 cache (R112:
borrowed neighbour crops +.008 r, below the bar; four rebuilt lesion heads no better than the refit control; refitting
the stenosis pooling alone loses .05 r).

### 8.6 Deployment and collaborations

- v13 was tested on 2026-11-11 and does not beat v12 (pressure .692 vs .721, stenosis and r equal). On 2026-11-12 Robert
  asked for a v13 container anyway (it adds calcification, thrombus and CTO flags): HF branch `v13`, tag `v13.1`, PACS-AI
  PR #419 merged (container 1.1.0); follow-up PR #420 (container 1.1.1, review fixes) merged by Jacques as `e0b6de4`; PR #421 (tests only) merged by Jacques as `91cc8e4`; PR #422 (tests only, one assertion) force-merged as `4ac4335`; PR #437 (1.1.2, Blackwell torch) open. HF `main` and container 1.0.0 remain v12. Details in section 0a, entry "v13 released for PACS-AI".
- Since 2026-11-12 the deployed model is named **DeepCORO-JEPA**: HF `heartwise/DeepCORO_JEPA` tag `v12.1` (v12 weights
  + validation-derived thresholds), PACS-AI PR #415 (`model-examples/DeepCORO-JEPA`, merged 2026-11-12 as `82492f2`; Docker
  build still to be run on the release runner). Details in section 0a, entry of 2026-11-12 12:45 UTC.
- A new checkpoint needs its own thresholds: rerun `step3/v12_prep/derive_thresholds.py` on its validation predictions,
  publish `thresholds.json` in the same HF revision as the weights (the container refuses a file made for other weights).
- PR #416 (DeepCoro_CLIP container fixes): review requested from Jacques on 10 Nov, no reply yet.
- STICH3C (pacs-ai-backend #414): DeepCORO-SYNTAX for PCI vs CABG, 200 patients, 8 sites, March 2027.
- DEEPCORO-SCAD approved at MHI on 26 Oct; UBC data transfer authorised.

## 9.0 Session 2026-11-02 (07:10–09:35 UTC): repairs, main v2 test, diagnostics, v3 launch

GPU context: since at least 07:10 UTC every GPU shows ~9 GB / 100% utilisation from processes outside this
container (not visible in `nvidia-smi` process list). Our jobs fit alongside, but run slower.

| Item | Outcome | Evidence |
| --- | --- | --- |
| Main v2 reporting repair | Frozen finalizer allowlisted `Summary.update()`; wandb raised `SummaryDict.update()`. Repair snapshot accepts exactly that string; all completion/selection/hash checks rerun and passed; state `reporting_complete`. No retraining or selection change. | `integrated_joint_multilayer_sampled_v2_run1/finalization_repair_v1/{repair_receipt.json,preserved/}`; W&B `7a9ff462` |
| Main v2 held-out test | Observer ran the fixed 3,321-bag inference (3,850 s, ≤2 calls/study) and canonical comparison. 3,194 studies / 2,941 patients, 1,000 patient bootstraps. Macro .8584 (.8502–.8656); EJ .8510, CLIP .8483. Paired Δ (v2 − EJ) +.0074 (+.0005, +.0146), (v2 − CLIP) +.0101 (+.0032, +.0170). Distal r LAD .2604 (.188–.337), LCX .2327 (.138–.338), PDA .4049 (.347–.467), PL .2865 (.213–.353); AUROC(≥70) .81/.84/.86/.83. | `integrated_control_eval_observer_v1/{state.json,canonical_comparison/}`; W&B `hh6obxmo`, `o3lw0x2d`; Notion row |
| Strict CV parser repair | `history.csv` now read with `float_precision="round_trip"` in a separate foreman snapshot; round-trip selection equals saved checkpoint epoch in folds 0–3. Fold 2 outer + endpoint audit complete. Fold 4 OOM'd once at the 16 GiB cap because the relaunch omitted the recorded `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; relaunched with it, resumed from committed cursor 200. | `physiology_strict_parser_repair_v1/launch_receipt.json` (attempts 1–2) |
| Label noise ceiling | Consecutive same-patient diagnostic studies ≤90 d, no segment PCI at first, no CABG: ρ dist LAD .79, LCX .74, PDA .82, PL .79 → √ρ ceiling .86–.91. Optimistic if reports copy forward, but labels do not cap r near .5. | `experiments/step1/noise_ceiling_v1/`; W&B `uefcsx4j`; Notion row |
| Val diagnostics (main v2) | Vessel-level max r .60–.74 and low cross-segment leakage: localisation is not the main failure. Isotonic calibration adds only +.00–.04 r. Distal AUROC .82–.84; r > .5 at 2–6% prevalence needs roughly AUROC ≳ .95. On 594 val distal-positive studies, 76–91% of ≥70% positives get an own-mask crop; without a crop AUROC ≈ chance (.45–.59), with a crop only .75–.78. | `probe_distal_misses_v1/misses.parquet` |
| Crop-setting probe (VAL, inference only) | 1,000 val studies, v2 bundle unchanged. 4 crops/group at 224 px improved all 8 distal r metrics (+.02 to +.05; each CI touches 0). 320 px × 4 helped posterolateral most (+.09/+.10). | `probe_crop_inference_v1/{probe_predictions.parquet,analyze.py}` |
| v3 integrated run | Declared variant `v3_crop320x4_blocks6`: warm start from v2 selected bundle, `crops_per_group` 4, `crop_res` 320, 6 trained blocks, encoder lr 5e-6, 2 × 3,000 visits, seed 1, cuda:2, 28 GiB cap; the 121 reserved review studies excluded (22,423 train studies). Smoke: ~22 GiB peak, 8–9 s/study, so ~11 h per epoch including full val. Launched 09:25 UTC, PID 708201. | `integrated_v3_crop320x4_run1/`; `integrated_v3_variant/overrides.json`; W&B `dab34820` |

Pressure head on the frozen main-v2 body: plan v5 failed body verification (old finalizer allowlist), so
`physiology_head_only_plan_v6` = v5 + repaired finalizer (only changed file; `derived_from` recorded). Feature
extraction on cuda:3: attempt 0 SIGSEGV at startup (known gotcha), attempt 1 complete in 2,687 s (W&B `zpfbtgv6`).
Head fit (`physiology_head_only_v6_head1`, W&B `1lnpzlx0`) hit its 300 s cumulative budget at epoch 58/100. Selected
epoch 24, pooled val AUROC .723 (FFR .718, iFR .733, no-recorded-LAD-PCI .792); later epochs declined, so the budget
was not extended. Below .75, conditional head-only validation; the reserved test was not evaluated.

Nested CV of that same head on the cached frozen-body features (`physiology_head_cv_frozen_v2/head_cv.py`;
train+val pressure studies, outer StratifiedGroupKFold by patient, inner 20% patients select epoch; reserved test not
read): OOF pooled AUROC **.663 (.636–.688)** on 1,772 rows / 1,568 patients; FFR .665, iFR .668, no-recorded-LAD-PCI
.725. The single-split .723 was optimistic; a frozen-v2-body head cannot reach .75. Pressure needs new image
signal (end-to-end LAD-focused training, QFR-like centreline geometry, or Step 4 measurements), not another head.

Code changes (worktree): `launch_integrated_resumable.py` takes `--overrides` (declared variant) and
`--exclude-studies`; `train_integrated_resumable.py` applies the exclusion ledger in `frozen_rows` and checks the
variant in `check_authorized_configuration` (new test in `tests/test_integrated_resumable_runner.py`; 143 tests pass).

Next actions:
1. When v3 finishes, its trainer selects by the same four-distal val criterion. The existing finalizer and control
   observer hard-code v2 (3 × 3,000, cuda:3); write a variant-aware finalizer/eval protocol, then run the fixed
   canonical test comparison once.
2. Done (11:10 UTC): strict CV completed all five folds; summary watcher finished (W&B `63ygtuf0`). Pooled OOF
   pressure AUROC .532 (.466–.600); FFR .465, iFR .545. The same fold models give OOF all-18 stenosis macro AUROC
   .548, so the strict fresh-fit recipe itself is degraded (small pressure cohort, 3 epochs). That points to the
   recipe, not to evidence about image-only pressure. A defensible strict CV needs fold fits that keep stenosis
   performance (e.g. head-only or low-LR fits on the frozen selected body, refit per fold).
3. Done: the selected-pooling observer ran its fixed 4-bag TRAIN diagnostic after the main evaluation
   (`integrated_selected_pooling_v1/state.json`: `selected_train_pooling_complete`, W&B `y32notot`). The frozen-body
   pressure-head plan (`physiology_head_only_plan_v5`) is now unblocked on cuda:3; check bindings/budget before launch.
4. If v3 gains but stays below .5: the val probes say the remaining limits are crop discrimination and 9–24%
   uncropped positives. Candidates: lower `min_pixels` or argmax-free (soft-probability) crop selection, a
   trainable mask decoder with distal upweighting, and all-view crops rather than top-mass views.

### 9.0a Direction change (user, 2026-11-02): video-level segmentation trained with ARCADE

The frame-by-frame decoder (ARCADE still images repeated over time; per-frame argmax crops) is replaced by a
video-level decoder (VSeg v1). Notion plan: https://app.notion.com/p/40c0855e87b681be9203e53dc64c5728 (linked from
the main plan page). Code: `experiments/step3/vseg/`.

- `vseg_model.py`: `VideoMaskDecoder` = multilayer v2 decoder + temporal attention over the 8 tubelets + temporal
  3-tap conv on 1/4-res features, both behind zero-init gates (step 0 reproduces the v2 decoder exactly).
  `identity_consistency`: flow-warped JS divergence of segment identity among foreground pixels (SMART-style).
- `vseg_data.py`: `ArcadeClips` builds 16-frame synthetic-motion clips from ARCADE stills (affine + elastic
  cardiac-like motion, contrast wash-in/out; labels warped; frames with contrast < .35 labelled -1).
  `MhiClips` reads real clips. Example: `vseg/synth_clip_example.png`.
- `build_clips.py`: deployment 16-frame clips (`raw_clip_indices`) at 224, 3-member ARCADE-adapted teacher soft
  masks + agreement on every frame, RAFT-large forward/backward flow. Train: `clips_train_v1` (2,000 studies,
  3,664 videos, canonical_v1 eligible train, 121 reserved studies and their patients excluded, distal-enriched,
  left/right videos chosen by diseased side). Val: `clips_val_v1` (150 studies, 277 videos). ~0.7 s and 5 MB/video.
- `train_vseg.py`: frozen v2 body; ARCADE synthetic clips (CE+Dice+clDice) + MHI teacher KL (×0.5) + identity
  consistency (×1, ramped). Selection on ARCADE val distal-4 Dice (mean of still and fixed synthetic clips).
  MHI val metrics: teacher Dice, identity JS, label flip rate, video-level distal presence. ARCADE test only via
  `--final-test` on the selected checkpoint. Run `vseg/vseg_v1_run1` (cuda:1, 8,000 steps) starts after the build.
- Smoke (8 clips): v2 decoder label-flip rate between flow-matched consecutive frames ≈ .35.
- **Result `vseg_v1_run1` (W&B `8bs5qk0u`, selected step 6000):** ARCADE val still distal-4 Dice .611 → .661
  (LAD .71, LCX .63, PDA .62, PL .68); synthetic clips .546 → .646; teacher Dice on real val clips .515 → .597;
  label flips .37 → .29. The temporal gate stayed ≈.04; `vseg_v1_run2_gate05` started it at .5 and training closed
  it (.03 by step 3000). The gain is from training on clips, not temporal reasoning: frames with contrast < .35 are
  ignored, so per-frame labels never require context. Distal coverage (`coverage_probe.py`, ≥70% positives,
  ≥200 px in any frame): v2 .84/.88/.70/.71 → VSeg .78/.76/.78/.69 (LAD/LCX/PDA/PL), not better. Figures
  `vseg/compare_clip*.png`. ARCADE test not run yet.
- Run2 (`--gate-init 0.55`, W&B `dm01bzmf`) select .653; run3 (`--visible-thresh 0`, washed-out frames supervised,
  W&B `lyhvrird`) select .648. Both closed the temporal gate again (.04 / .06).
- Washed-out frames (714/3200 ARCADE val synthetic frames with contrast < .35, pooled distal-4 Dice): v2 decoder
  .364; VSeg run1/2/3 .607/.611/.615 (visible frames .546 → .646/.652/.647). Even run1, never supervised there,
  segments invisible-vessel frames: the EchoJEPA tokens are spatiotemporal, so a decoder trained on clips is
  already video-level. The add-on temporal blocks are redundant.
- Coverage threshold sweep (frame_max ≥ 50 px, ≥70% positives): v2 .94/.91/.87/.85, VSeg .83/.83/.87/.82.
  VSeg's masks are more conservative on LAD/LCX; it does not fix crop misses. Animated comparisons:
  `vseg/video_seg_clip{0,1,2}.gif` (`vseg/viz_video.py`).
- Conclusion: VSeg improves mask quality (Dice, flicker) but not the distal r bottleneck, which is not crop coverage.
  **Corrected 2026-11-11 (crop audit on v13 ep0, section 8.2 item 3):** D2 has no pass-2 crop in 92% of studies and
  7 segments lack one in >= 15%; crop coverage is a real limit for D2 and a partial one for branches.
  Swapping it into the integrated model is low priority unless a distal-r experiment shows mask quality matters.
- Earlier plan: if VSeg beats the v2 decoder on ARCADE val distal Dice and flicker, measure distal crop coverage on
  `probe_distal_misses_v1` with video-level-mask crops, then swap it into the integrated model and train.

### 9.0b Frame sampling (user, 2026-11-02): middle-out instead of uniform16

- User: load the middle frame first and expand both ways; the dye is usually mid-video. `raw_clip_indices` samples
  16 frames uniformly across the whole video.
- Image-only probe (`step3/frame_sampling_probe_v1/probe.py`, 1,869 val videos, median 72 frames): dye peak median
  at 0.51 of the video, 68% in the middle third. Share of sampled frames ≥ 50% of the video's peak opacification:
  uniform16 .44, middle16 .76, middle stride 2 .68, peak16 .89, peak stride 2 .76. Dye score = black top-hat
  vessel darkness; tracks teacher foreground area within videos (median r .90). Fails on no-contrast videos.
- Val-only inference probe on the frozen v2 bundle (`infer_probe.py`, 800 studies/698 patients, no retraining),
  paired patient bootstrap vs uniform16 (.346 distal mean r, .822 macro AUROC): middle16 +.018 AUROC [+.006,+.026];
  middle_s2 +.021 [+.004,+.034]; peak16 +.017 [+.001,+.033]; peak_s2 +.024 [+.008,+.034] and +.044 distal r
  [−.021,+.103]. Implemented as `integrated_data.clip_indices(frames, sampling)` (`frame_sampling` training key,
  protocol `forward.frame_sampling`).

### 9.0c Inputs (user, 2026-11-02): only diagnostic left/right angiograms with dye, no stent

- Rule (Notion "DeepCoro_Stenting_structure_contrast Labelbox Dataset"; already used in physiology code):
  `status == diagnostic`, `main_structure_name` in {Left Coronary, Right Coronary}, `contrast_agent_class == 1`,
  `stent_presence_class == 0`. v2/v3 were trained and tested on the raw bags, which apply none of this: the rule
  removes ~18% of their videos (≈17% catheter/LV/femoral/other, ≈8% no contrast); 16 test, 16 val and 187 train
  studies would be left empty. Example of the harm: v3 labels a pigtail in an LV injection as coronary segments
  (`integrated_v3_crop320x4_run1/epoch_01_val/model_masks.png`).
- The curated test video sets already exist with EJ/CLIP baselines (`audit_20261029/{clip,ej_ft}_diagnostic_shared_test`,
  18,061 videos, all match the rule). Frozen as `step3/curated_test_bags_v1/bags.json`; `infer_integrated_frozen_bags.py
  prepare --bags-kind curated` re-verifies the rule per video. v3 curated test: protocol
  `integrated_final_eval_protocol_v5_v3_curated`, chain `integrated_v3_curated_test_eval_v1/run_chain.sh` (cuda:3).
- v3 final (validation, epoch 1 selected): distal r .39/.26/.46/.36 (v2 .31/.24/.40/.29), all-18 macro AUROC .850.
  Explainer GIFs: `step3/v3_explainer/`.
- **v3 TEST, curated inputs (2026-11-03):** 3,194 studies / 2,941 patients, identical 17,408 videos for all models.
  Macro AUROC v3 .873 [.866,.880] vs EchoJEPA .851, CLIP .850; v3 − EJ +.022 [+.015,+.029], v3 − CLIP +.023
  [+.016,+.029] (non-inferior and superior). Distal r v3/EJ/CLIP: dist LAD .36/.23/.01, dist LCX .24/.27/.12, PDA
  .499/.38/.22, posterolateral .39/.31/.22. Distal gate (>.5 each) not met. W&B `dzyggysu`, `f3xww4qo`.
- **v3 TEST, raw inputs:** macro AUROC .873 [.867,.881]; v3 − EJ +.022 [+.016,+.029], − CLIP +.025, − v2 +.015
  [+.011,+.019]. Distal r dist LAD .38, dist LCX .23, PDA .503, posterolateral .39 (v2 .26/.23/.40/.29). W&B `8asn8qnd`.
- v4 launched 2026-11-02 ~23:40 UTC: `step3/integrated_v4_curated_peak_s2_run1` (cuda:1, W&B `84b65992`), variant
  `step3/variants/v4_curated_peak_s2.json`: curated inputs `cohorts/curated_trainval_readable_v1` (all 4,647 val
  studies keep ≥1 video; 89 train studies empty), peak_s2 sampling, v3 recipe, warm start v3 best.pt, 2 epochs.
  Its test needs a curated protocol (`prepare --bags-kind curated`) that records frame_sampling.

### 9.0d Status 2026-11-03 07:00 UTC
- v4 (curated + peak_s2, cuda:1) epoch 0 val: distal r LAD .41 / LCX .25 / PDA .503 / PL .414 (mean .394 vs v3 .368), macro AUROC .865 (v3 .850). Epoch 1 training.
- v5 (v4 + 6,570 post-PCI rows, treated segments = 0, cuda:3, W&B 9e01d34a) training epoch 0.
- Step 6 research on frozen v3 (`experiments/step6_tracking/*/REPORT.md`, Notion rows): stent gate for pre/post PCI
  (test AUROC .721→.797); progression head AUROC .77 (naive Δ .60; v3 retest SD ≈13 pts); ACS vs stable weak (.677);
  literature review; events agent still running.
- After v4/v5 finish: lock selection on val, prepare curated test protocols with `--bags-kind curated` (records frame_sampling), test once.

## 9. Current verified continuation (2026-11-02, 07:05 UTC)

This refresh inspected saved results, terminal receipts, exact PID/start-tick identities and GPU compute processes.
Evidence: `experiments/audit_20261029/handoff_verification_20261102.json`. All three main epoch bundles, their
validation predictions, the selected bundle/predictions, warm predictions, the pilot index and review manifest were
hash-checked. No training, inference, recovery, selection change, upload or new experiment was performed for this
handoff. The previous machine state is preserved under `audit_20261029/handoff_status_archive/`.

| Workstream | Verified outcome | W&B / local evidence |
| --- | --- | --- |
| Canonical raw baselines | Complete: 3,194 studies / 2,941 patients, identical 21,525 videos; EJ macro .850960, CLIP .848277 | `25lvc5en`; `step3/benchmark_canonical_raw_v1` |
| Same-model warm control | Complete: statistical macro noninferiority passes both baselines; all distal and pressure point targets fail | `7wownikf`, `a8fao3q6`, `c3b2pqns`; `step3/physiology_warm_joint_result_v1.json` |
| Main multilayer v2 | All 3 × 3,000 visits and 3 × 4,647 validation studies complete; reporting finalizer failed; test inference has not started | `7a9ff462`; `step3/integrated_joint_multilayer_sampled_v2_run1` |
| Strict physiology CV | Folds 0–3 trained; outer evaluations complete for 0/1/3; fold 2 selection check failed; fold 4 unstarted | `step3/physiology_strict_cv_resumable_v3` |
| Seven-teacher pilot | Complete: 1,000 studies / 991 patients / 7,459 videos / 22,226 native frames; actual exit 0 | `13k4goas`; `audit_20261029/pilot_seven_full_summary.json` |
| Manual review materials | Complete local draft export: 100 studies / 784 videos / 2,332 frames; actual exit 0; **zero corrected references** | `audit_20261029/manual_review_v2/package` |
| Original crop-v5 models | Four jobs and canonical validation selection/evaluation complete; selected `ft_mil5_d`; reference only | `jodahxdg`; `step3/eval_mil5_canonical_v1` |
| Full Step 4 adapter | Implemented and tested in isolation; not integrated into a trained deployment model | `f157d27f`; `step3/step4_adapter_plan.md` |

### Completed same-model control

Raw validation selected warm epoch 2 before test. Checkpoint SHA256:
`90365dc1d5f24bbc3eb6fcd079e006e392762f5761b9c278aed62f583454d395`.
Inference finished October 30 at 00:38:13 UTC with actual supervised exit 0, no timeout, 5,968.319 seconds and
6.699 GiB peak. All 3,322 unique studies have 40 finite outputs; at most two actual encoder calls per study.
These are the 3,321 fixed baseline inputs plus one pressure-only supplement. Prediction SHA256:
`62d3ce666f9d167abf62dea45e432c04e4c2052006832c8f71128232d9ef8300`.

On the fixed canonical 3,194-study / 2,941-patient cohort, 18-segment macro AUROC is **.839279**
(95% CI .830328–.848188). Paired difference versus EJ is **−.011681** (−.019431 to −.003928), and versus
CLIP **−.008998** (−.016844 to −.001202). Both lower bounds exceed −.02; all 1,000 patient bootstraps are valid.
Distal LAD / LCX / PDA / posterolateral r are **.2500 / .2435 / .3860 / .2996**, all below .5.

The same checkpoint and predictions yield these pressure results on 275 measurements / 257 studies / 254 patients:

| Endpoint | AUROC (95% CI) | Continuous r | MAE |
| --- | --- | --- | --- |
| FFR, 76 measurements | .725238 (.598010–.837687) | .137902 | .062913 |
| iFR, 199 measurements | .699182 (.621944–.768256) | .326360 | .052434 |
| Pooled | .702277 (.634294–.765428) | .336920 | .055330 |

The ≥.75 point targets remain unmet. The secondary no-recorded-LAD-PCI result does not establish measurement timing.
Continuous-prior controls are retained in `physiology_warm_control_continuous_report_v1`; the test FFR MAE change
versus the training-mean predictor is −.006954 (CI −.014436 to +.000793), so that improvement is uncertain.
`physiology_warm_control_cohort_attestation_v1.json` separately binds the cohort: preserve the producer manifest's
legacy null cohort field rather than rewriting history. `physiology_warm_joint_result_v1.json` joins both tasks
and explicitly records `full_objective_met: false`. This control is separate from main v2 and strict CV.

### Main v2: training finished; repair reporting before evaluation

All three epochs and 9,000 sampled visits are committed; the final pointer has sequence 21, epoch 3, phase
`complete`, SHA `6aafa74be569d4f544c496905682946d8f06634110ee976dec8dd1ce4817d2b2`.
Every epoch has 4,647 unique finite validation rows and at most two encoder calls per study. The predeclared
four-distal mean-r criterion selected **zero-based epoch 1**, validation mean r **.310743**, macro AUROC **.832842**.
Selected validation distal LAD / LCX / PDA / PL r: .309861 / .243620 / .398202 / .291287.
Selected bundle SHA `bc8aef508987df3d8f3ef0545888c4b59f677bbad3646c333f361aee6715bf97`.
These are validation results, not held-out test results.

The trainer then raised `TypeError: SummaryDict.update() got an unexpected keyword argument 'selected_epoch'`.
The finalizer's exact allowlist expects `Summary.update()` instead of `SummaryDict.update()`, so it rejected the
otherwise known post-training logging failure. Both trainer PID 3028758 and finalizer PID 3031896 are absent.
The original wait exit code was not captured; do not invent a successful trainer exit or delete `failure.json`.
`manifest.json: complete` describes saved artifacts, not successful final reporting.

Next repair: retain the old finalizer/source/error record, narrowly recognize the observed SDK error at the recorded
post-training call, rerun all completion/selection/hash checks, and publish a separate successful reporting receipt.
Do not rerun training or change checkpoint selection. Rebind any changed operational finalizer source explicitly:
the existing control observer expects its frozen finalizer, not an arbitrary new receipt. Once that dependency is
resolved, continue the already prepared exact 3,321-bag raw comparison on cuda:3, cap 8 GiB, within its three-hour
budget and recorded recovery policy. Its pressure outputs come from an untrained attached head and are not evidence.

The selected-pooling observer is also waiting. Its fixed plan is four TRAIN bags (1/3/6/12 views), actual pooling
weights/crops, at most two encoder calls, one supervised attempt ≤300 seconds on cuda:3/cap 8 GiB. Complete or inspect
that diagnostic before any later pressure-head feature extraction on the same GPU. No diagnostic has started.

### Strict CV: preserve four trained folds and repair float parsing

Execution remains `physiology_strict_cv_resumable_v3`, manifest SHA
`8c24e11a55009d3a73b350fa9ba8c1954da270986bdb92ed9daf9bd256dbbdd2`; the fixed reserved test is untouched.
The latest foreman PID 3644616 is absent, and `process.json` says `failed_resumable`.

| Fold | Three-epoch fit | Outer evaluation |
| --- | --- | --- |
| 0 | Complete, selected checkpoint `eff904dd…7188e` | Complete: 55 studies / 56 pressure rows; endpoint audit complete |
| 1 | Complete, selected checkpoint `dc89d5f1…25eb` | Complete: 57 studies / 64 pressure rows; endpoint audit complete |
| 2 | Complete, actual fit exit 0; selected epoch 2, checkpoint `480fb1de…b907` | Not started: foreman selection assertion |
| 3 | Complete, selected checkpoint `bde17209…66a3` | Complete: 55 studies / 59 pressure rows; endpoint audit complete |
| 4 | Not started | Not started |

The fold-2 CSV preserves AUROCs .4262452107279693 (epoch 1) and .42624521072796934 (epoch 2). The trainer selected
epoch 2. Default `pandas.read_csv` rounds both to the first value, so the foreman chooses epoch 1 via its tie rule
and fails `selected_payload["epoch"] == selected_epoch`. Read-only verification with `float_precision="round_trip"`
preserves both values and agrees with saved checkpoint epoch 2. This is an operational consistency issue, not a
reason to refit, introduce a new tie tolerance or choose a different model using outer outcomes.

Next: make a narrowly tested, explicitly snapshotted parser repair in the operational verifier, verify every saved
fold selection/binding, reuse completed fits and outer evaluations, run fold-2 outer evaluation and fold-4 training/
outer evaluation, then compute the full five-fold OOF report. Check other summary verifiers for the same parser
issue before restarting them. There is no complete five-fold CV accuracy result yet.

Earlier failures remain preserved: initial CUDA OOM and cancelled peer; fold-1 outer SIGSEGV; fold-0 constructor
SIGSEGV in discarded CPU `erfinv_` initialization. The constructor-only runtime guard preserves uniform RNG draws
and strictly loads saved weights. Its CPU check found all 454 tensors and RNG states equal, and TRAIN parity
`mj0fk0m1` found all 40 outputs bitwise equal for four bags with two calls. Runtime manifest SHA
`77991a34b439ea36eaabd162c14d175418d0dbcea42179ca49a0d864e59e6724`; original learning/data source is unchanged.
Exact resume-state restoration was verified; subsequent resumed losses were not all bitwise identical, with cause
unestablished. Do not claim bitwise trajectory equivalence. The 22 GPU-hour estimate was a projection, not a global
hard deadline; recompute cumulative actual phase cost before resuming remaining work.

The continuous-prior observer timed out after 172,800 seconds (exit −15); runtime-attestation observer timed out
after 86,400 seconds (exit −15), both waiting on incomplete CV. Preserve those terminal receipts and re-arm only
after reviewing their prerequisites/budgets. The separate CPU CV summary watcher is still alive and waiting.

### Pilot and review package: produced, not corrected reference data

The exact original 1,000-study / 991-patient pilot finished October 30 at 04:50:12 UTC, actual parent-wait exit 0,
no timeout. It produced 7,459 videos / 22,226 selected native frames, with zero dropped/replaced/refilled videos,
in 15,097.83 seconds (4.194 hours), peak 2.682 GiB, about 6.93 GiB saved. Seven anatomical teachers supply soft
probabilities, full-precision hard labels, votes and agreement; a separate binary lesion decoder supplies lesion
outputs. Outputs: `pilot_seven_original1000_v3/materialized_full_v1`, index SHA
`4ca905d7505107b67f7853e572dde6ecfd1a05f4ea00da0b52831434486e4e70`. This did not train a new model or scale to
the full cohort. The index was rehashed for this handoff; every frame array was not rehashed again.

The CPU export then finished at 04:53:58 UTC with actual exit 0 in 210.36 seconds. Package:
`audit_20261029/manual_review_v2/package`, 100 studies / 100 patients / 784 videos / 2,332 frames, about 1.25 GiB.
Manifest SHA `12493a25ca1755c87465d78fc11781e3dcadcdf1b4a139e3a81d9edd6887cec9`.
It contains native frames, draft anatomical/lesion PNGs, provenance and a return contract. It is local only: no
upload/sharing, no human correction, no ground-truth promotion, **manual reference count = 0**.
The importer requires lossless masks, exact membership/shape/class bindings and trusted reviewer/export attribution;
unchanged masks need an explicit reviewed-with-no-edit record. Automated exports cannot certify human review.

These 100 patients are reserved for future reference work, not independently held out for current models. All had
prior EJ SSL/supervised exposure, and 99 formerly had blank anonymous IDs. Their 121 source studies are in a private
exclusion ledger. The main model's completed 9,000-visit plan includes 58 visits from 38 of these patients (35 exact
reserved studies; 44 patient-linked source studies). Future reference-sensitive fits must exclude all 121 studies.
Do not substitute cases or silently alter the existing cohort. Corrected distal Dice ≥.7, the ~300-study reference
expansion, teacher ancestry and clinical reference independence remain unresolved.

### Other completed work and limitations

Original crop-v5 jobs all ended; their observer completed with evaluation exit 0. Canonical validation selected
`ft_mil5_d` once. On 3,194 studies / 2,941 patients, mean of the 18 reported segment AUROCs is .858262; distal
LAD / LCX / PDA / PL r are .404705 / .240484 / .557247 / .343559. This remains an external-mask/crop/token reference,
not a deployable integrated candidate. No matched raw EJ/CLIP noninferiority comparison was produced for it.

The eight-case native/export pixel probe completed successfully, but reports **zero validated export transforms**
and no clinical calibration claim: `audit_20261029/native_export_pairing_probe_v1/summary.json`.
All-18 cached measurement exports and the isolated Step 4 adapter are retained as described in section 10.
The deployment model still uses the limited 38-D own-mask geometry; the full geometry(1,18,22) and temporal(1,18,6)
adapter has not been trained into it. Metadata-supported widths and filling proxies are not validated QCA/TIMI.

The future main-v2 frozen-body pressure-head plan is prepared in `physiology_head_only_plan_v5/plan.json`, with
proposed extraction/fitting caps 3,900/300 seconds and 12/2 GiB. No GPU extraction or head fit has started. First
finish main finalization, its frozen control evaluation and the selected-pooling diagnostic; then check selected-body
bindings and the concrete budget before launch. Strict fresh-base CV remains a separate scientific experiment.

The canonical cohort remains SHA `dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648`.
The primary evaluation excludes 127 exposed studies from 3,321 fixed inputs; 1,448 other eligible source-test studies
remain outside that predeclared primary cohort. Twenty-four SSL videos in two generic-ID studies remain unresolved,
teacher patient ancestry is unknown, and historical CLIP training content hashes are unavailable. Source `diagnostic`
status does not prove clinical pre-PCI provenance. Pressure timing/wire position are unverified. No eligibility,
threshold, patient grouping or deployment constraint has changed.

### Live handles and next actions

At verification `nvidia-smi` listed no compute processes. Only these experiment observers were alive, with matching
start ticks; they are waiting CPU processes, not active training or inference:

| Observer | PID / start ticks | Current dependency |
| --- | --- | --- |
| Main raw comparison | 3211119 / 270035040 | Successful bound main finalizer |
| Selected pooling | 3358707 / 270381263 | Successful main control evaluation |
| Strict CV summary | 3185862 / 269948238 | Reviewed CV recovery and all five outer folds |

Recheck identities before acting. Do not launch duplicate watchers or restart completed training. Preserve immutable
snapshots and failure receipts; operational fixes need their own source/receipt bindings. Priority is main reporting
repair and strict-CV parser recovery, followed by their fixed evaluations/reports and the prepared combined model.
Then assess target gaps honestly and complete manual references, ancestry, clinical timing and full Step 4 requirements.

W&B IDs above identify retained run evidence. Remote W&B terminal status and Notion rows were not re-queried during
this documentation refresh; reconcile the October 30 completions/failures before claiming all runs are fully logged.
The last recorded full repository pytest was **132 passed in 9.07 seconds on October 29**, not a new test of all
later code. This handoff update uses JSON consistency/hash checks and `git diff --check`; it does not rerun models.
The goal remains open, and no commits have been made.

## 10. Historical continuation snapshot (2026-10-29, 23:20 UTC)

**Historical record only.** The running/queued states, pending work and estimates below describe October 29.
Use section 9 and the refreshed machine state for November 2 outcomes and recovery instructions.

The user requested Sol at max with subagents. Three `gpt-6.1-sol`, max-reasoning agents cover audit/baselines,
integrated segmentation, and physiology. The active goal retains every requirement in `goal.md`. No gate or target
has been relaxed. Changes are uncommitted. Read `experiments/continuation_state.json` for machine-readable handles,
then verify actual processes and artifacts; stored status alone never proves completion.

### Frozen patient cohort and ancestry

- Source: 32,473 studies. Stable official Patient_ID + IDPATIENT pairs resolve all 3,816 previously blank anonymous
  study IDs and repair 816 paired-ID groups with multiple anonymous aliases. Four truly ambiguous studies are
  excluded. The repaired 32,469 studies represent 28,115 patients; no canonical patient crosses the source split.
- Private HMAC identities are stored instead of raw identifiers. The local identity key is ignored and mode 0600;
  never print, commit, or upload it. Full source eligible counts: train 22,762 / val 4,700 / test 4,642.
- Frozen common cohort: `experiments/cohorts/canonical_v1.parquet`, SHA256
  `dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648`.
  Eligibility uses identity, original split, and documented ancestor exposure only, never outcomes.
- All 3,321 shared-test prediction studies have repaired identities. Exclude 127 studies / 106 canonical patients
  with documented SSL exposure; the corrected shared test has 3,194 studies. Historical 2,888-study/2,724-anonymous-
  patient results are retained as historical and are not the corrected canonical evaluation.
- All 292 frozen EJ tensors exactly match the original epoch-15 checkpoint. Original supervised train/val manifests
  were found under `/media/data1/jdelfrate/EchoJEPA`: 22,679 train studies, 4,865 val studies, no source-test patient
  supervised overlap. SSL data include later images of evaluation patients, hence the explicit exclusions.
- The latest SSL audit leaves only 24 videos in two studies with unresolved generic identifiers. Other later-year
  identities were matched through verified DICOM namespace links. The v2 audit does not change any cohort rows;
  `canonical_v1_latest_ancestry_evidence.json` holds updated evidence. `ancestry_audit_complete` stays FALSE.
- CLIP ancestry is separately audited: stage 1 has 117,120 training videos / 22,764 current-train studies; stage 2
  has 142,766 training rows / 22,679 studies. Neither contains a current val/test canonical patient or exact
  evaluation-study overlap. Historical training-time dataset hashes were not recorded, so immutability is unverified.

### Baselines and input protocols

Historical CLIP bags contained POST_PCI videos in 1,359/3,240 paired studies because the first video assigned the
bag status. New curated diagnostic reruns use exactly the same 18,061 videos / 3,321 studies as legacy MIL2.

| Run | State at last verification | PID / device | W&B |
| --- | --- | --- | --- |
| CLIP curated diagnostic | Complete; 3,321 rows, prediction hash verified | 1572778 / cuda:1 (finished) | 3a2l690y |
| Original EJ-FT curated diagnostic | Complete; 3,321 rows and prediction hash verified | 1599629 / cuda:0 (finished) | 17xlwbzk |

Outputs are `audit_20261029/{clip,ej_ft}_diagnostic_shared_test/test_predictions.parquet`. Both have locked input,
source, checkpoint and prediction manifests. CLIP reproduces historical predictions numerically and retains its
legacy valid PAD semantics. EJ uses regression head 1 selected by validation MAE and binary head 0 documented by
validation, without averaging separately trained probes. CLIP timing runs: ioaqmwpb, ze8kmots; EJ timing: 0cjar0hc.

A separate raw protocol is authorized after each curated job succeeds: ALL source diagnostic videos for the SAME
3,321 study IDs, filename order, max 12 per study, no VasoVision view/contrast/stent selection. It selects 23,566
videos (22,685 on the 3,194 corrected studies), changes 2,259 bags, and truncates 218 studies. Original EJ semantic
angle bins must derive from verified physical acquisition metadata, never VasoVision. Raw outputs will be
`audit_20261029/{clip,ej_ft}_raw_diagnostic_cap12/`, with shared `raw_diagnostic_cap12/manifest.json`.
Do not conflate curated-reference and raw-deployment results.

Completed canonical curated comparison: `step3/benchmark_canonical_curated_v1`, W&B **bfiit1e0**. On the same
3,194 studies / 2,941 canonical patients / 17,408 videos, EJ macro AUROC is .851234 (95% CI .842398–.860687),
CLIP .850421 (.842350–.858662); paired difference +.000812 (−.006267 to +.007563). All 1,000 patient-bootstrap
replicates are valid. Distal LAD / LCX / PDA / PL r: EJ .23124/.26888/.38430/.30504; CLIP
.00780/.11938/.21820/.21588. All four baseline distal point targets remain unmet. Actual ordered input lists and
prediction bytes were verified; model-specific preprocessing remains distinct.

The expanded test input audit confirmed 1,527 malformed streams using independent FFMPEG on exact local bytes;
no transient NFS timeout was classified as unreadability. Every study retains valid videos. New frozen manifest:
`audit_20261029/raw_test_readable_cap12/manifest.json`, 3,321 studies / 22,364 selected readable videos, bag hash
`99f715ae7a8d0892afda5a7005661b0769475a633a4055e5acc7ec0c9ecf86ed`. Provisional raw v1 is preserved separately.
Both raw baselines are COMPLETE, with all 3,321 unique rows, 36 finite outputs per row, exact ordered bags and
prediction hashes verified. CLIP W&B **y9vfqvsu**, 70.63 minutes, peak2.311GiB; EJ W&B **6dcrzzsx**, 71.07 minutes,
peak2.396GiB. Both W&B runs are terminal `finished`, with image artifacts synced. The original parent wait handles
were lost during continuation. A read-only kernel observer captured EJ terminal wait status0; CLIP exit code is
unavailable. Do not invent it. Completion evidence is in `audit_20261029/raw_baseline_validation.json`.

The detached comparison observer finished after verifying terminal processes and committed artifacts. Raw comparison:
`step3/benchmark_canonical_raw_v1`, W&B **25lvc5en**. On 3,194 studies / 2,941 canonical patients / the same21,525
videos, EJ macro AUROC **.850960** (95% CI .842716–.859436), CLIP **.848277** (.840126–.856164); paired EJ−CLIP
**+.002683** (−.004223 to +.009491), all1,000 patient bootstraps valid. Distal LAD / LCX / PDA / PL r:
EJ **.22382/.26956/.39080/.31083**, CLIP **.00873/.11761/.22340/.21670**. All four distal targets remain unmet.
Source snapshots, ordered input hashes, per-segment CIs/MAE/stenosis-present metrics and figures are retained.
This primary cohort is not all 4,642 eligible source test studies: 1,448 other eligible studies lie outside the
predeclared shared 3,321-case input cohort. Of the 257 pressure-test studies, 256 are in the primary baseline cohort
with exactly matching ordered bags; one has a separately verified input supplement. No silent intersection is needed.

Curated-to-raw comparison is descriptive protocol sensitivity, not an isolated gating ablation. Alongside video
selection/cap/PAD changes, EJ angle IDs change for3,281/17,236 retained videos (19.0%) across2,013 studies:
curated uses Vaso semantic labels, raw uses predeclared physical DICOM bins. The24/24 metadata check verifies physical
degrees, not semantic-bin equivalence. See `curated_raw_angle_semantics_audit.json`. No test-driven selection occurred.
The source field labels these videos `diagnostic`. The runners add no runtime VasoVision/view/contrast/stent gate;
they do not establish clinical pre-PCI provenance. An upstream notebook derives status from stent predictions,
but its equivalence to this frozen source field is unverified. Input manifests remain unchanged.

Root evaluators: `step3/experiment_protocol.py`, `evaluate_study.py`, `benchmark_study.py`. They use canonical
patient-cluster bootstrap, LM >=50% / all other segments >=70%, stenosis-present r/MAE, explicit missing labels,
and no implicit averaging. `benchmark_study.py` verifies actual ordered video lists and prediction hashes, reports
both baselines, fixed-18-segment macro CIs, paired differences, figures and W&B. Predictions alone never certify
the complete deployment gate. Candidate selection uses validation before reading test files.

### Original crop v5 jobs: preserve them

| Variant | Original trainer PID | W&B |
| --- | --- | --- |
| ft_mil5_a | 1509572 | 0egms5u8 |
| ft_mil5_b | 1510226 | wk7iilnw |
| ft_mil5_c | 1510608 | lkwjt2om |
| ft_mil5_d | 1511102 | ufk012vj |

All four were live at 21:40 UTC. They run six epochs; validation and the old
in-memory test loop take substantial time. Do not call a process stalled based on sparse logs.
Detached observer PID **2437435** now watches exact PID start ticks. Prior PID1841103 disappeared and its exec
session60385 was missing at20:35; only the observer was resumed after all four trainer start ticks were verified unchanged.
The observer has a process lock; an actual duplicate-launch check was rejected without affecting any trainer. It requires all four successful exits,
`EXIT 0`, and every checkpoint/prediction artifact; then selects by CANONICAL validation and evaluates once.
Output: `step3/eval_mil5_canonical_v1`; watch state: `eval_mil5_canonical_v1_watch.json`. The old observer session
17477 was intentionally terminated and its state superseded. Trainers were untouched. Shell `V5_DONE` is insufficient.

Future MIL2 launches now fix LM thresholds, missing-label handling, deterministic instances, canonical grouping,
validation-only selection, atomic checkpoints, source hashes, and one final test evaluation (or `--skip-test`).
Smoke `ft_protocol_smoke_lm`, W&B qeck9jp1, passed two updates, saved validation/checkpoint, and performed no test.
Legacy MIL2 still needs external segmentation, crop caches, and separately frozen full-view tokens; it is a reference.

### Genuine integrated model

`integrated_model.py` and related `integrated_{data,cache,train,study,losses,inputs,batching}.py` implement one shared
EchoJEPA, dense masks, own-mask pooling/crops, all 18 heads, MAE + per-segment CCC + BCE, and optional continuous
physiology with own-mask geometry. A self-contained bundle contains every weight. Raw study hooks verify at most
two actual encoder calls, including geometry and physiology. Training teachers/caches are not deployment inputs.
Raw AVI tests used native 7-FPS exports and recorded frame indices; they do not establish 15-FPS compatibility.

| Experiment | Result / scope | W&B |
| --- | --- | --- |
| `integrated_decoder_arcade_v1` | 1,000 train / 200 val ARCADE; 30 epochs, epoch 20 selected; pooled-confusion distal LAD/LCX/PDA/PL Dice .7115/.6014/.6333/.6748; distal-class mean .44288 | 1gmy7vhg |
| `integrated_decoder_mixed_v1` | ARCADE + real soft/agreement targets from the existing 868-study eligible pilot; 15 epochs, epoch 12 selected; same Dice estimand .7179/.6227/.6385/.6830; distal-class mean .448355 | be24dits |
| `integrated_raw_smoke` | Three studies; measured two passes; engineering only | 56do4pps |
| `integrated_bundle_smoke` | Self-contained reload, real five-video study, 17 own crops, two measured calls | fedpqmvn |
| `integrated_crop_audit_v1` | 30 validation studies, teacher-proxy only; mixed box IoU improves all groups, crop recall has tradeoffs; no clinical/reference Dice claim | l1z3uu33 |
| `integrated_ccc_train_smoke` | Four two-study updates; finite gradients, per-segment CCC, all 18 heads | x18b950r |

Mixed bundle `integrated_bundle_mixed_v1/model.pt`, SHA256
`cf3c9c79019e2d3a642fa9e585144e0e4dbca6fcd17186cda7345ba477340fef`, is selected for new training by the predeclared
ARCADE validation criterion. Both bundles are preserved. This is not evidence of superior clinical accuracy.
The decoder remains below the requested corrected-MHI reference gate; pseudo-labels have not scaled beyond the pilot.
All seven released teacher checkpoints are local, but only three have ARCADE-adapted weights. Existing pilot targets
used those three. Anatomical masks have channels 0–25; a separate lesion decoder supplies stenosis label 26.
Patient-level training manifests for the original seven segmentation teachers are unverified; mixed-model teacher
ancestry cannot be certified from the EJ audit. Distal LAD/LCX Dice are single-class pooled confusion values for
classes8/16; PDA/PL merge their anatomical branches. The broader distal-class macro is a different estimand.

ARCADE metadata audit found199/200 incorrect validation `image_path` associations in the old manifest, caused by
COCO ID versus filename ordering. Every actual cached image AND target matches its correct annotation image
(all1,200 pairs; zero mismatches). Training and metrics use those arrays, so numerical results remain valid.
Corrected metadata is saved separately; old sources/cache bytes remain preserved.

Seven-teacher control: all seven released checkpoints strictly load as26-channel models; pinned Hub revision and
all200 native512-pixel validation image/target pairs audited. Smoke **me7hj31q** ran40 actual CNN forwards across
four fixed pairs for released-seven and adapted-three conditions, saved real soft/vote/agreement arrays, peak1.374GiB.
The full 200-pair / 2,000-forward comparison is COMPLETE: **r2euaw1s**, observed runtime 95 seconds, peak 1.3742 GiB.
Released-seven → adapted-three pooled Dice for distal LAD / LCX / PDA / PL:
.71802/.62396/.70933/.59853 → .74165/.66306/.72066/.73579. All 400 soft-probability/vote files were independently
reloaded and checked; full-precision hard labels preserve 89 pixel argmax ties introduced by FP16 probabilities.
Five best/worst/centreline/agreement panels are logged. Adapted checkpoints used this validation split for selection,
so this is not independent superiority evidence. Outputs `integrated_teacher_seven_arcade_val_v1/benchmark`.
The full seven-member MHI pilot is not executed; its bounded native-input preflight is complete below.
No pseudo-label scaling or corrected-MHI reference claim.

Pilot continuation decision: reuse the EXACT original 1,000 studies (991 canonical patients), all now eligible after
identity repair, with 7,459 readable source-labelled diagnostic videos. Existing mixed soft targets cover only
868 studies / 868 videos / 2,604 frames; this is a target-coverage gap, not current canonical ineligibility of the other
132 studies. The separate pressure-priority proposal is unexecuted; combining it with the old pilot would cover
1,817 distinct studies. Audit proposals: `audit_20261029/step2_pilot_1000_proposal_v2/`.

The reuse cohort has 480 triad >=50% studies, 590 with any triad stenosis, and 253 pressure-labelled studies. All 14
missing video metadata records were probed: readable 1016×1016, 35–83 frames, positive observed AVI FPS. Native-input
preflight **e7s9lnju** completed eight videos / 22 frame bundles with actual child-wait exit 0 at 22:49:42, peak
2.682 GiB and 87.6 seconds measured work (101.2 seconds supervisor wall time). All five native grids and observed
5/8/15/30 FPS were represented; no uniform 15-FPS resampling or clinical timing claim. Seven anatomical teachers,
separate binary lesion decoder, centreline/junction proxies and representative panels were verified. Lesion model
SHA `c336169a6b7763891da97e4f8abb6d009e2b5d53d6a7183ccb8bab37268bfe3c`; its scores are not ensemble agreement.
Preparation fingerprint `fa9343dafc320bf0616e4721796de873dc4d7cb30e0b0f37b6edcaff32326e7f`.

Measured plan `audit_20261029/pilot_seven_measured_plan.json` projects 4.50 hours after native-size weighting,
5.62 hours with 25% allowance, and proposes a six-hour ceiling. Compressed storage projection is 6.76 GiB from
eight videos; the conservative uncompressed anatomy-plus-lesion bound is 409.25 GiB, with about 4.1 TiB free.
These are planning estimates. Full materialization is conditionally authorized within this exact pilot: a
source-pinned CPU observer is armed behind authentic successful warm-control completion, full artifacts and
NVML release. It may launch only the original1,000studies/7,459videos on cuda:2 cap8GiB, with one absolute six-hour
budget including failed attempts and recovery gaps. Changed/failed/missing warm evidence stops for inspection.
Scientific v3 is unchanged; operational v3 includes bounded receipt grace and strict call checks.
The warm held-out control and any reviewed recovery retain priority on cuda:2. SDK finish and eight synced media
were observed; an independent remote W&B terminal check was unavailable. No fitting or full-cohort scaling.

Exact pilot plan is `pilot_seven_original1000_v3/full_plan_v3/plan.json`, fingerprint
`5eb31c72e66e27d7eb7b9d70e1774bf3e1af950ae375864199ddeee2947283fb`. Queue **3334899** / ticks270302776,
detached parent **3334898** / ticks270302772, is waiting in `full_plan_v3/queue_v1/`; config SHA
`3f6b07af476f9b11052cdb949073b81d606a930b2b6913d1401d452037a9b244`, queue source SHA
`05345d81d1ed193dae84b7fa994bc80a4447cb477b3dab4d1651854f834194e0`. Stable inherited lease and durable one-shot
claim prevent duplicate dispatch. Exact-supervisor receipt grace is15seconds; actual encoder calls must be1or2 and
agree with reported counts. Fifty focused execution/release/queue CPU contracts pass. At23:20 the full worker,
dispatch claim and elapsed budget have not started. Queueing does not consume the six-hour worker budget.

The proposed 100 annotation candidates are UNCORRECTED, patient-disjoint from future fits and existing mixed-mask
patients, but all have ancestral EJ exposure. Ninety-nine had formerly blank anonymous IDs, so the reservation is
not representative or independent clinical reference evidence. Existing models and cohorts are unchanged.

`integrated_multilayer.py` and `integrated_multilayer_cache.py` add a backward-compatible v2 with block 5/11/17 taps
plus final normalized tokens during the SAME full-view forward. Zero-initialized residual gates preserve v1 exactly
at initialization. Explicit cache/bundle schemas reject mismatched layers or lineage. Eight CPU tests verify taps,
gradients, hook cleanup, cache guards and two-call inference. Real cuda:3 benchmark **cp967tt5** completed: 12 full views +17 own crops, two actual encoder calls, peak11.864GiB,
and finite nonzero gradients to block23 and all three intermediate gates/projections. Model time was2.60s/train and
2.43s/val study. ONE three-epoch ×3,000-sampled-study joint run is authorized (estimated13.3h including full raw val),
with last1 block, all18 heads, MAE/CCC/BCE/mask retention, and validation-only selection. This is NOT three full
training passes (estimated55.6h, not launched).

Frozen raw train/val readability v3 independently confirmed12,258 malformed streams on exact local bytes using
FFMPEG, zero disagreements/unresolved cases. `cohorts/raw_trainval_readable_cap12_v3/manifest.json` has22,544
training studies /19,580 patients /139,641 selected videos, and4,647 validation studies /4,052 patients /29,146 videos.
Sixty all-empty training studies are explicitly excluded in addition to158 without a diagnostic video; no validation
study is empty. Inventory SHA b1d8ac27fa36c613df1289021c972d2f187871f1a0bbcd95cf8b412e922a79b9.

Long run **7a9ff462** is active in `integrated_joint_multilayer_sampled_v2_run1`, with two rotating atomic optimizer,
model and full RNG states, immutable literal sampled order, source/data bindings, and hashed100-study validation
parts. Initial worker2938267 had confirmed CUDA OOM before its first periodic commit. Preserve
`attempts/attempt_00_oom` and `recovery_attempt_01.json`: unsaved updates were discarded; recovery starts at committed
study0 with the same source/model/data/order/cap16GiB and only `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
Recovered worker **3028758**, start ticks 269645483. Recovery is verified through committed study 504 / 63 optimizer
updates: SHA `3f2320790d8200f8e69bcee4936bd2390b30c4f3189db938dc62c8f1d131579b`. A read-only observer reloaded all
151 AdamW states at step 63, every RNG state and exact sampled order, with unchanged source/data bindings and no
partial gradient accumulation. Peak allocated memory 11.9011 GiB. Training continues; no validation accuracy yet.
At 22:35 the verified pointer reached study 2,016 (sequence 4), SHA
`d4a6cd18d9ab36606445fdb37896dd0c53dbc790be913d49bc8b002245f57dc8`.
At23:15 the first3,000 training visits are committed and1,200 of4,647 raw validation rows are saved. No complete
epoch validation metric or checkpoint selection exists yet; continue the unchanged three-epoch protocol.

Finalizer **3031896**, start ticks269647170, watches the recovered worker. Frozen trainer has a known final W&B
summary-call TypeError. Finalizer may repair only that exact nontraining error after verifying all9,000 visits,
all three epoch weights, all4,647 validation predictions per epoch, hashes and validation-only selection. Original
failure stays recorded. External parallel validation writers are unsafe for this frozen reader; CPU contracts prove
it scans a contiguous prefix once and would overwrite later external chunks. No replicas have been launched.

Final stenosis-control evaluation is armed behind detached observer **3211119**, start ticks 270035040, in
`integrated_control_eval_observer_v1/`. Config SHA
`c19dae6c32b43ccce2d2688dd075fcb578c2967a90d2bf239a0bd874e35130be`; frozen frontend protocol v3 SHA
`541a499ea61c6b92cbee4e8992a10ad271f7734bcd3bf5c207f4723ff2c3dacb`.
It requires the exact producer to terminate, all three epochs to commit, and the bound finalizer to finish. Then it
locks the predeclared validation choice, predicts all 3,321 literal baseline bags, and runs the frozen root paired
benchmark against raw EJ/CLIP. Prediction cap is 8 GiB on freed cuda:3, total ceiling three hours with at most one
exact per-study recovery; data/memory/integrity failures stop for review. No selection or test inference has begun.

The label-free frontend avoids the old CLI's early eligibility filtering and saves per-study provenance, finite
all18 outputs and actual call counts. Kernel `flock` on a stable inode prevents duplicate writers. Real TRAIN-only
smoke **hza8hvaa** passed four bags (1/3/6/12 views), two calls each, 6.600 GiB, 32.46 seconds. Its pressure columns
come from an attached untrained head and are not pressure evidence. This control remains combined-goal-ineligible.
Old CPU observer 3194769 was replaced only while waiting, with no children or selection/output artifacts; records
are in `operational_history`. The child launcher already specified the expandable allocator, and the replacement
observer's environment now matches that declaration. No trainer was restarted for this bookkeeping change.

### Measurements and physiology

Native DICOM calibration covers about 97%; the old .2-mm fallback is excluded from new measurements. Geometry
recomputes calibrated and normalized centerline diameters, quality flags, and temporal filling proxies. A target-blind
path-length/segment-coverage rule rejects catheter-like paths. The 38-D deployment adapter uses only OWN anatomical
masks, no independent lesion model. Historical sten_max/sten_area features required a separate lesion decoder.
Pressure labels are continuous; thresholds are FFR <=.80 and iFR <=.89. Both outputs are produced from the image
without measured modality as input. Reported location exists, but pre-PCI measurement timing and exact wire position
remain unverified.

| Experiment | Result / scope | W&B |
| --- | --- | --- |
| Historical geometry + head CV | Old anonymous grouping: OOF .7087 token / .7126 combined; selected token test .7146. Historical only | cjkg9k3w / 4m2o2zk7 |
| Canonical geometry | 7,606 videos / 1,886 studies; 19,800 profiles, 18,878 calibrated | 02gk4xa9 |
| Canonical nested head CV | OOF nested selection .67947 vs token .69992; delta -.02046, CI [-.03197,-.00913]. Full-development-selected combined fixed test .72056, CI [.6602,.7850], 274 measurements / 253 patients. Target unmet | j506tg1j |
| `physiology_integrated_canonical_mixed_v1` | COMPLETE: three epochs, curated train/val inputs; max12 views, last1 block, own geometry, stenosis/mask retention, all epoch checkpoints; raw-validation selection below | rfxw2usc |

Former physiology PID 1809325 exited 0 at 22:38:07, process manifest in its output directory. Epoch0 completed:
curated-val pressure AUROC .668645 on302 measurements /266 patients, continuous r .549407, MAE .045503.
No-recorded-LAD-PCI subset AUROC .749861 is SECONDARY and does not meet the primary target. All three epochs are complete.
Source/worker audit: all seven launch-hashed files match retained launch snapshots; persistent Linux fork workers
use launch definitions. New evaluation work is isolated in `physiology_finetune_v2.py` and snapshots its sources. Representative
full-view smoke: mean3.066s/train study, 2.203s/val study, peak11.335GiB, two encoder calls; W&B hs04ij6q. Other
engineering runs (including failed smoke) are in `physiology_experiment_registry.json` and Notion.

Raw validation/test manifests v2 are frozen in `physiology_raw_input_protocol_v2`: same283 val /257 test study IDs,
1,837 /1,720 readable videos, max12 and deterministic order, no runtime VasoVision gates. Watcher **2933056** completed
at 22:46:36 after the trainer's verified exit, evaluating all three epochs and selecting by pooled raw pressure
AUROC (earlier-epoch tie-break). No test/CV in this watcher. State `physiology_raw_validation_v2/`.
Epoch0 raw validation has completed separately and will be hash-verified/reused: W&B **18cqhh92**, primary pooled
AUROC **.675134** (95% patient CI .613042–.735510), r .547565, MAE .045538,302 measurements /266 patients.
FFR .619015 (.496125–.739643), n77; iFR .696627 (.626920–.768377), n225. Modality-prior reference .509600;
paired image improvement +.165534 (.095060–.239781). No-recorded-LAD-PCI .755278 is SECONDARY, not the target.
All18 stenosis and both pressure outputs, ordered bags and hashes are saved from the same execution. No test read.
Raw epoch 1 validation is COMPLETE, W&B **fy83z04l**: pooled AUROC .669859 (95% CI .606080–.730704), FFR .618673, iFR .700833;
r .548135, MAE .045891. No-recorded-LAD-PCI .747778 remains secondary. All 283 fixed bags are verified.
Raw epoch 2 **pucfpqpb** is selected: pooled AUROC .684998 (95% CI .623533–.745229), FFR .623461
(.493210–.746264), iFR .705556 (.636202–.776125), r .525766 and MAE .046065. Training-modality prior .509600;
paired pooled improvement .175398 (.100905–.257616). No-recorded-LAD-PCI .762083 is secondary. Exact selected epoch
file SHA `90365dc1d5f24bbc3eb6fcd079e006e392762f5761b9c278aed62f583454d395`; selection manifest is frozen in
`physiology_raw_validation_v2/raw_selection_manifest.json`. FFR-only, iFR-only and pooled endpoints remain separate;
the pooled result is not replication of the historical 0.656 FFR baseline. Validation targets remain unmet.

A separate warm-model held-out CONTROL is authorized after its truthful source/selection binding and TRAIN parity
check: one selected checkpoint, exact union of 3,321 baseline bags plus one pressure-only supplement, all 36 stenosis
and four pressure outputs per study, no silent filtering. Score canonical 3,194-study paired stenosis metrics and all
257 pressure-test studies separately. cuda:2 cap8 GiB, externally enforced three-hour inference budget, per-study
resume and true exit receipts. It follows the completed teacher preflight and precedes full pilot materialization.
This is a predeclared control, with no test-based reselection or changes to the main v2 experiment.
TRAIN parity **lxgelzdd** passed with actual exit0, 81.22 seconds external wall, peak6.486 GiB, bitwise-identical
all40 outputs on four 1/3/6/12-video bags and two actual encoder calls per study for each sequential loader.
Held-out inference **7wownikf** started at22:58:45: worker **3287578** / ticks270181095, detached supervisor
**3287577** / ticks270181089. Frozen protocol v3 SHA
`3692fc9cb19c1efb6f73f46248a8dc55be0624e2aa56fa12f43a871515550c34`; source SHA
`cb7419ea15032174c2515c07d91aa2606344d286db1af08071b44f22baf56811`. True receipts are in
`physiology_warm_control_test_v1_phase/`; full outputs in `physiology_warm_control_test_v1/`.
Pressure postprocessing will score275measurements from257studies, with modality-specific and pooled results.

CPU-only comparison observer **3299789** / ticks270209035 is armed in
`benchmark_warm_control_raw_v1_observer/`, config SHA
`241f985d48de4dd9b8d77b3b1fb4bace33de0542c96ef420c1aec781ca156e1a`. It requires exact native successful exit,
complete3,322-study/all40-output coverage, actual input/call provenance, and frozen source/checkpoint bindings.
Then the unchanged root evaluator scores the predeclared3,194-study baseline cohort against raw EJ/CLIP with
1,000 paired patient bootstraps. The one pressure-only supplement is excluded by the predeclared baseline manifest,
not by a post-hoc intersection. No result or model inference is duplicated. Three new observer contracts plus
13 existing protocol tests pass (16 total in2.02seconds). Notion rows for epoch2, preflight, parity and control are
reconciled after a temporary transport failure; IDs are in `continuation_state.json`.

Fivefold CV is prepared in `physiology_integrated_canonical_raw_cv_frozen_v1/`; serial estimate17.1GPU-hours.
It is not launched. The ancestry audit confirms all1,657 development studies were upstream-exposed:1,374 in
training and283 in current all18 validation/checkpoint selection. This would be conditional pressure fine-tuning CV,
not wholly unseen-patient evaluation.

Strict alternative plan: `physiology_strict_cv_plan_v1/`. Five outer folds protect283 original-val
studies /266 patients; every fold retains1,374 original-train pressure studies plus179–186 inner-training val studies,
42–46 inner-val studies, and55–59 outer-eval studies. Measured pressure-stage costs are reported below; they exclude
optional all18 pretraining. All18 validation could use4,326 non-pressure val studies /3,809 patients after removing
EVERY study of protected pressure patients. Exact fixed-epoch coronary SSL initializer is available:
`/media/data1/models/EchoJEPA/encoders/echojepa-vitl-coro-cooldown-ep60/checkpoint.pt`, SHA
`a0303cae6e271363a3a57a6fd94f1b6d8a3c59a70f14fe7f9e71255e61ee6861`. It was saved at fixed final epoch60 without
validation selection; strip optional `module.` then `backbone.` prefixes. Strict adaptation needs a FRESH ARCADE-only
decoder and fresh task heads, with no mixed/currentall18 weights or caches. Original-val survivors exclude documented
SSL exposure, while the24 unresolved videos remain explicit. Keep the reserved fixed test out of this CV training.

Fresh initialization/ARCADE preparation is COMPLETE in422.20seconds, parent W&B **3jpek83m**, decoder **pd368dgd**.
Directory `physiology_strict_ssl_ep60_prepare_v2`; fresh bundle SHA
`7181e7aa58e1010158b07cfd0f34288717aacb16871987ef51070b40ec225dc1`. Decoder epoch11 selected; distal-class mean
Dice .461402; distal LAD/LCX/PDA/PL pooled Dice .70473/.63441/.64740/.68042. No supervised/mixed weights or old
cache. Separate `physiology_strict_finetune.py` trains fresh all18 heads as well as pressure/pool/last block; the warm
trainer freezes its existing stenosis heads. The representative strict timing/gradient smoke is COMPLETE,
**c4dejmug**, exit 0 in 71.67 seconds, peak 11.519 GiB. Eight raw training studies averaged
2.493 seconds; four inner-validation studies averaged 1.993 seconds. All 18 heads, pooling, last encoder block and
the pressure head received finite nonzero gradients; exactly two encoder calls per study, auxiliary mask-training
calls counted separately. Updated five-fold pressure-stage estimate: 16.78 GPU-hours, 20.97 with 25% I/O allowance;
projected scheduler budget 22 GPU-hours. This is model-time extrapolation plus an allowance; observed full-wall
throughput must be measured separately. Real GPU recovery smoke **h87f1lbt** passed in 118 seconds: interrupted at
committed cursor 4, exact model/AdamW/CPU+CUDA RNG restored, remaining cases completed once. Detached terminal
supervisors were tested for success, nonzero exit, timeout and loss of the original launcher.

Strict CV is now authorized and launched in `physiology_strict_cv_resumable_v3`, five folds × three epochs, at most
two concurrent processes on cuda:0/1 with 16 GiB caps. Manifest SHA
`8c24e11a55009d3a73b350fa9ba8c1954da270986bdb92ed9daf9bd256dbbdd2`; frozen source SHA
`315d00a1a1c668513b94c6b88a102b126f87155c4c76b051f707b5a4627199b0`. Reserved test stays untouched. Fold 0 W&B
initial attempt **luzmouh8**, fold 1 **c3w5ad61**; remaining folds queued. This uses the fresh v1 architecture, not the main v2 model.

The first attempt had a real fragmentation OOM in fold 0 before its first 200-case commit; fold 1 was cancelled by
the coordinator. Exact exit records are 1 and −15; both failed directories/logs are preserved under
`failed_uncommitted_attempt_000` and `failure_evidence/attempt_000`. No committed progress was invented.
Allocator-only replay uses the same source/data/cap/seed/order/selection, with `expandable_segments:True` verified
in both processes. Current foreman **3196390** / ticks 269993444; fold 0 **3196422** / 269993597; fold 1 **3196421** /
269993595. Original foreman 3171118 and children 3171157/3171156 are terminal. Recovery W&B IDs are **yuoxf56w**
(fold 0) and **5j7fvvjx** (fold 1), separate from the failed attempts. Both first 200-case full checkpoints were
hash-verified; both have now committed1,200 cases, peak11.563 GiB. The 200→400 interval including I/O/checkpointing
took 376.80/384.87 seconds (1.884/1.924 seconds per case). This short window does not guarantee future throughput;
the 22-GPU-hour projected budget is unchanged. Original MIL5 jobs remain untouched.

Future combined-model helper `physiology_multilayer.py` fixes the later v2 pressure loader, auxiliary mask features
and saved architecture metadata without changing any current experiment. Six CPU tests establish exact output
round trips, correct auxiliary gradients and two-call study inference. A saved pressure head alone is not proof
that it was trained. Next proposed combined candidate freezes the selected main v2 body and fits a fresh pressure
head from its own train/val features and geometry, recomputed at deployment by that same encoder. No new GPU
adaptation is authorized until the selected main checkpoint and a concrete budget exist; no test-based choice.
The isolated implementation and immutable plan are now prepared in `physiology_head_only.py` and
`physiology_head_only_plan_v5/plan.json`, source SHA
`6d3188dbe737beb86a8751afdc20ea5ad5632725d33d0dfb1c3dbd97ab5b9e29`. The scientific recipe is unchanged; seven
operational CPU contracts now pass, including exact dropout/head/AdamW/Python+NumPy+Torch RNG restoration. Proposed
own-feature extraction covers1,657 train/val studies in about65 GPU-minutes (cap12GiB), followed by up to five minutes
of head fitting (cap2GiB). External cumulative supervised-attempt caps are3,900/300seconds, with termination grace
reserved. Atomic epoch checkpoints and immutable per-study feature commits support reviewed recovery. These limits
are proposed; GPU adaptation remains unauthorized until a selected main body exists. Every body tensor is
fingerprinted; cached features restore their original dtype. Deployment
recomputes features with the same body, preserving all36 stenosis outputs. This is conditional head validation;
strict whole-model CV remains scientifically separate. No GPU work has started for this option.

Pressure-timing audit **ya6nju6j** searched32,473 reports and2,047 canonical measurement rows. No pressure-specific
timestamp field exists; two narrow pre-PCI candidates (both training) and19 post-PCI candidates still require
adjudication. Verified pre-PCI rows: ZERO. Nine additional DeepIFR schemas also lack timing fields. Notebook video
status derives from stent predictions and does not prove pressure timing. No outcomes/eligibility were changed.
User questions for pressure timing/field definitions, teacher training manifests and corrected MHI masks remain pending.

All18 segment measurements: pilot **fs3r5sq8** found64.5% of14,878 local deficit peaks near path endpoints, indicating
taper/mask artifacts. Full export **gpb0ruw0** completed11,314 videos /166,309 segment-frame profiles in1,562seconds:
159,177 metadata-supported millimetre estimates,7,132 unknown, zero clinically validated transforms. Dense temporal
cache covers7,606 videos /136,908 segment-arrival rows. Outputs `measurements_segment_full_v1`, with coverage,
profiles and endpoint QC. These cached reference measurements are not clinical QCA/TIMI and are not the deployment
adapter. Historical QCA spreadsheets found elsewhere have2002–2014 rows and no current matched-study evidence.

Isolated Step4 preparation is complete in `integrated_step4.py` and `step4_adapter_plan.md`; no active model uses it.
It provides fixed geometry(1,18,22) and temporal(1,18,6) tensors plus availability/QC. Endpoint-driven deficits are
excluded from selected local proxies, ambiguous midLCX numeric values remain unavailable, and oriented downstream
length requires anatomical ordering/attachment evidence. Physical audit values require an evidenced export→DICOM
transform/calibration and are excluded from the head tensors. Current nominalFPS provenance cannot activate timing.
The16output mask slices share8two-frame token supports; source-bound support windows widen onset intervals and
prohibit unsupported point delays. None of these proxies is clinical QCA/TIMI or certification of Step4.

Snapshot `integrated_step4_adapter_v1/source/manifest.json` SHA
`a5cb20b1a252d5f619e019c8259b7701dd439010f264226dfa79d9ae884f2df4`; adapter SHA
`43b1a937b068beef9117932e528efd5ee090687f95b9c51e5433141f54ff73a1`. Twenty-one new CPU contracts include a real
tiny shared-trunk test with unchanged predictions and two calls. Synthetic12-view CPU cost is12.01seconds for all16
geometry frames or2.21seconds for an explicit fixed-three-frame geometry policy; temporal counts still use all16.
These are synthetic preparation estimates. Future own-crop masks and dense timing inputs require separate training
and budget review. Selected-candidate TRAIN-only pooling figures remain prepared, unrun, and require a new binding
to the eventual selected checkpoint.
Existing synthetic results, figure,21contract table and source evidence were logged to W&B **f157d27f** and Notion;
there was no additional model/benchmark/GPU execution. Initial logging-wrapper failure before W&B initialization is
preserved; its corrected wrapper exited0 and synced. The frozen snapshot is unchanged.

### Remaining requirements and verification

The full objective remains open: finish crop v5, train/evaluate the true multi-layer joint
model, complete defensible raw physiology CV, meet all four distal targets plus macro noninferiority and pressure
AUROC with ONE frozen model, and finish each `goal.md` deliverable. Neither smoke tests nor separate best models
can satisfy the combined gate. No test-selected variant, hidden ensemble or revised threshold is allowed.

Manually corrected MHI masks and the Labelbox upload attribution manifest have not been located. A user question
for an existing path/link is pending. Corrected-reference Dice cannot be substituted with teacher-proxy agreement.
The 24 unresolved SSL videos and clinical measurement timing/position provenance also remain open.

Latest root protocol tests: 13 passed (canonical identities, missing labels, patient bootstrap, validation-only
selection, wide outputs, input hashes). Latest full repository pytest: **132 passed** in9.07seconds, including
the frozen inference, pooling, warm-comparison observer, multi-layer pressure and Step4 contracts. Separate CV resume and supervisor contracts also
passed. Later changes need appropriate checks. Use `git diff --check`, source hashes and actual artifacts before final review.
Notion audit row: https://app.notion.com/p/4080855e87b681c8b1b2c3657a01b2ab.
Every W&B ID above is under https://wandb.ai/mhi_ai/deepcoro-segmentation/runs/ .

### 9.0e v4 curated test (2026-11-03)
- v4 (curated train + peak_s2, warm v3) epoch 1 selected on val (distal mean r .396). Protocol `step3/integrated_final_eval_protocol_v6_v4_curated` (sha a7a975be); results `step3/integrated_v4_curated_test_eval_v1/`.
- Test (3,194 studies / 2,941 patients, same videos as EJ/CLIP curated): macro AUROC **.887** [.880,.894]; vs EJ +.036 [+.029,+.044], vs CLIP +.037, vs v3 +.015 [+.010,+.019].
- Distal r: LAD .355, LCX .221, PDA **.542** [.484,.597], PL .438. v4 is the new best model; distal gate still unmet for LAD/LCX/PL. W&B as3wouwa / d7lohzrr; Notion row 40d0855e.
- v5 (adds post-PCI rows) still training on cuda:3; epoch 0 val .384 distal / .860 macro (below v4 epoch 0).

### 9.0f All-18-segment target and v6 (2026-11-03)
- User: every segment (incl. D1, D2, OM1, OM2, bx, LVP) must reach r > 0.5; added to goal.md. v4 test clears 8/18 (LM, prox/mid RCA, dist RCA, PDA, prox/mid LAD, prox LCX).
- Label ceiling is not the limit: repeat-report agreement (≤30 d) rho .76–.98 for every segment (`step1/noise_ceiling_v1`).
- Crops already cover all 18 groups (~21–30 own-mask crops/study), so "no side-branch crops" is ruled out.
- VAL diagnosis (v4 epoch 1): side-branch severity outputs collapse toward 0 (pred SD D2 0.4, bx 0.9, LVP 0.1, OM1 8.5 vs label SD 16–21). MAE optimum = conditional median (0 for zero-inflated segments); per-batch CCC is skipped when a batch lacks positives. Head-only ridge on frozen v3 features (766 train studies) did not lift side branches — too little data to conclude.
- v6 = v4 epoch 1 warm start + `severity_loss mse` (single change), cuda:1, seed 6, PID 2416943, W&B 2e00ffbe, dir `step3/integrated_v6_curated_peak_s2_mse_run1`. Watcher brjadsi3g.
- v5 finished: VAL epoch 1 all-18 mean r .412 vs v4 .439, distal mean .378 vs .396 (D2 .135, OM1 .124, bx .091). Post-PCI rows hurt; v5 not taken to test (Notion: superseded).
- v7 = v4 epoch 1 + `mae_ccc` with `ccc_weight 1.0` (single change), cuda:3, seed 7, PID 942355, W&B 051b1e98, dir `step3/integrated_v7_curated_peak_s2_ccc1_run1`. Watcher buosooloi. v6 vs v7 compared on VAL; the better one (if it beats v4 on VAL) goes to the curated test.
- v6 done (2026-11-04): VAL epoch 1 all-18 mean r .483, distal mean .435, macro .873 (v4 .439/.396/.865). Side branches up (OM1 .37, OM2 .41, D1 .43, mid LCX .48, dist LCX .34, bx .27); D2 .25 and LVP .10 unchanged.
- v8 = v6 epoch 1 + steps_per_epoch 7500 (2x7500 visits), mse, cuda:1, seed 8, PID 4136574, W&B 80ee9343, dir `step3/integrated_v8_curated_peak_s2_mse_long_run1`. ~22 h.
- v7 done: VAL best epoch 1 all-18 .466 / distal .428 / macro .872 — below v6. Not taken to test.
- v6 → curated test: protocol `step3/integrated_final_eval_protocol_v7_v6_curated` (sha b0e4f1af), epoch 1 locked on VAL; chain `step3/integrated_v6_curated_test_eval_v1` (PID 2203, cuda:3), compares vs EJ/CLIP/v4.
- **v6 curated test (2026-11-04):** macro AUROC .889 [.882,.895]; vs EJ +.038 [+.030,+.045], vs CLIP +.039, vs v4 +.001 [-.001,+.004]. r: prox/mid/dist RCA .72/.69/.61, PDA .54, PL .46, LM .73, prox/mid/dist LAD .68/.65/.38, D1 .42, D2 .27, prox/mid/dist LCX .65/.50/.30, OM1 .38, OM2 .46, bx .28, LVP .17. 8/18 > .5 (mid LCX .499). New best model (≥ EJ on every segment except LVP). W&B 9lng0jcp / 9cjw4i1d; Notion 40e0855e.
- **v6 vs published DeepCORO-CLIP (Nat Cardiovasc Res 2026, doi 10.1038/s44161-026-00890-8)**, `step3/corelab_reclassification_v1/`: study-level obstructive CAD (report reference, p≥.5) on 3,194 test studies: v6 2,672 correct vs CLIP 2,565 (net +107; +123 obstructive found, −16 specificity); AUROC .942 vs .933. Segment level net +279; +260 extra ≥70% lesions at CLIP's specificity. Core-lab Labelbox dataset B (`/media/data1/jdelfrate/DeepCORO_Labelbox`): only 78 held-out segments (11 positive) — inconclusive. Notion page 40e0855e87b68133a301fe2930b37a97 with 2 Mermaid charts (`step3/v6_notion/`).

## 2026-11-25 08:26 ET: V-JEPA 2.1 closed; 2.1 recipe ported to EchoJEPA (ej21port_v1, running)
- V-JEPA 2.1 supervised fine-tune (validation distal-4 r): arm a 2.1 .199, arm b EchoJEPA .185, a-b +.014 [-.003, +.028]
  -> KEEP EchoJEPA (rule > .03). Self-supervised 2.1 run 2 final .176 = raw .175 (null). Per-category AUPRC and FFR
  probes of Amendments 1-2 (vjepa21_supervised_ft/prereg.md) not yet run.
- New: experiments/step3/ej21port_v1 (prereg.md). EchoJEPA-SSL trained with the 2.1 recipe at 384 px: arm A dense
  masked+visible loss + 4-level deep supervision (tmux ej21_A, cuda:1); arm B = A + frozen V-JEPA 2.1 teacher with a
  learned projector (tmux ej21_B, cuda:3). Supervisors ej21sup_A/B, probe watcher ej21watch (cuda:0).
  Code: worktree /volume/repos/EchoJEPA-ej21port, branch feat/ra-echojepa-21-port (uncommitted, diff saved).
  Runs: /media/data1/models/EchoJEPA/encoders/ej21port_v1/. ETA A ~Thu Nov 26 00:30 ET, B ~04:30 ET.

## 2026-11-25 21:44 ET: raw V-JEPA 2.0 frozen probe; EchoJEPA paper recipe
- Raw Meta V-JEPA 2.0 ViT-L (base_weights/vjepa2-vitl-base.pt, target encoder), frozen probe, full validation:
  distal-4 r .146 vs EchoJEPA angio SSL .116 (+.030 [+.015, +.044]); 17-seg .233 vs .214. Our angio continued pretraining
  (W&B echojepa-pretrain zpjs35ws + cooldown xz4mc7r8, Feb 2026: 60k+18k steps, batch 64, lr 1.09e-5, 559k videos)
  made frozen features worse. Log: experiments/step3/vjepa21_supervised_ft/logs/vj20raw.log.
- ej21port_v1 probes decline with training (arm A e12 -.035 vs EJ-SSL on the subset; arm B e10 -.018). Runs finish overnight.
- EchoJEPA paper (arXiv 2602.02603): L recipe batch 1024, lr 1.75e-4, 84k updates = 86M clips (ours ~5M, batch 64);
  baselines are EchoMAE/EchoPrime/PanEcho, never raw V-JEPA 2; tasks are global (EF, RVSP, views), not segment-level.

## 2026-11-26 10:28 ET
- EchoJEPA PR #69 merged (d083f9e, Robert: "force merge"): V-JEPA 2.1 angio continued pretraining, init_backbone echojepa,
  frozen external teacher with DDP AnchorProjector. Branch feat/ra-echojepa-21-port rebased on 586a2c2 first.
- Arm c approved: raw V-JEPA 2.0 + EJ-FT recipe, 15 epochs (vjepa21_supervised_ft/prereg.md Amendment 3,
  configs/c_vj20raw.yaml). tmux vj21sft_c waits for a GPU free 10 min, then runs ~4 days. Rule: c - EJ-FT distal-4 > .03, CI > 0.
- Running: mvit_frozen_probe_v1 (CLIP + Kinetics frozen probe, GPU 0, ~11 AM); ej21port full screens (GPUs 1/3, ~2:45 PM).
- Report-matching (SigLIP) ViT-L pretraining: maybe, after the mViT probe. H200 scaled 2.1 pretraining: later.

## 2026-11-26 22:18 ET
- ej21port_v1 FINAL (full validation, pre-registered): arm A distal-4 .078 (-.038 [-.056, -.021] vs EJ-SSL), arm B .117
  (+.001 [-.014, +.017]). Both fail (> .03 needed). Negative result; EchoJEPA-SSL stays.
- mvit_frozen_probe_v1: frozen DeepCORO_CLIP mViT .238 / .388 (distal-4 / 17-seg), Kinetics mViT .081 / .167 (same probe).
- Arm c (raw V-JEPA 2.0 + EJ-FT recipe, 15 ep) running since 2026-11-26 17:58 ET on GPU 0 (launcher picked GPU 1 but ran on 0),
  ~4.6 s/it, ETA ~Sun Nov 29 evening. GPUs 1, 3 idle.

## 2026-11-27 00:10 ET: ViT-L report-matching pretraining launched (vitl_report_pretrain_v1)
- Approved by Robert 2026-11-27 ("Yes please"). Prereg: experiments/step3/vitl_report_pretrain_v1/prereg.md.
  Raw Meta V-JEPA 2.0 ViT-L (target_encoder of base_weights/vjepa2-vitl-base.pt) + DeepCORO_CLIP SigLIP video-report
  objective with 8av1xygm's text/loss/temperature/schedule; backbone LR 2e-5 (aggregator 1.44e-4), top 87% trainable,
  32/GPU x 2 = 64 global, 11 epochs x 111,168 = 1.22M clips (19,107 steps), activation checkpointing, ImageNet stats.
- Code: HeartWise-AI/DeepCORO_CLIP branch feat/ra-vitl-report-pretrain (worktree /volume/repos/DeepCORO_CLIP_vitl_report,
  commits 6de7ab9, 31d9065 on top of feature/echojepa-backbone; local only, not pushed, no PR).
- Leakage: every DeepCoro val/test patient (canonical_v1 + probe/test lists) and every temporal_test_2025_v1 patient
  excluded (16,192 forbidden studies); CLIP train unchanged (117,120 videos, 2017-2024, already disjoint), CLIP val fully
  removed (= DeepCoro val). In-loop val = 5% patient-level holdout of train (5,922 videos / 988 patients); pretrain
  train 111,198 videos / 18,693 patients. Overlap 0 on all keys; asserted at load. Lists on NAS only:
  /media/data1/models/DeepCoro_CLIP/vitl_report_pretrain_v1/data/.
- Running: tmux `vitlrep` (window train = supervise.sh auto-resume, window probe = probe_watch.py), GPUs 1 and 3 (DDP),
  W&B mhi_ai/deepcoro-vitl-report-pretrain/ifumszcq. Logs: experiments/step3/vitl_report_pretrain_v1/logs/{train,supervisor,
  probe_watch}.log. Checkpoints: /media/data1/models/DeepCoro_CLIP/vitl_report_pretrain_v1/runs/DeepCORO_clip/
  deepcoro-vitl-report-pretrain/ifumszcq_*/checkpoints/checkpoint.pt; encoder snapshots .../snapshots/encoder_epNN.pt.
  Stop: stop.sh; status: status.sh.
- Smoke (cuda:1, 300 steps on a 4.8k subset): loss 3.47 -> 2.96, val 3.03, 15.3 GB peak, resume verified.
  Throughput 5.1 clips/s per GPU in the smoke; main run measured 6.3 clips/s on 2 GPUs (~10 s/step, NAS-read bound:
  NFS RTT ~200 ms, ~10 MB/s per stream). Epoch ~4.9 h, ETA ~59 h -> ~Sun Nov 29 ~11 AM ET (pre-registered cap: lower
  epochs if epoch 1 > 5.2 h). Another container holds ~14 GB on GPU 3.
- Screens: frozen probe (vjepa21_supervised_ft/eval_probe.py, unchanged) after epochs 3, 6, 8, 11, run by probe_watch.py on
  GPU 1/3 alongside training; results in vitl_report_pretrain_v1/probe/ (incl. vs_clip_*.md, paired vs CLIP-mViT).
- Rule: pass if final distal-4 r - vj20raw (.146) > .03 with paired CI > 0; strong pass if also >= CLIP-mViT .238. Pass ->
  EJ-FT supervised fine-tune (separate step). Auto-abort: val loss diverges, or epoch-3 distal-4 < .096.

## 2026-11-27 10:46 ET
- physics_ffr_screen_v1 (CPU, validation once): STOP per prereg. Physics features alone .617 (< .65 floor); v16 .754;
  v16+physics .749 (-.005 [-.017, +.007]); +HR+washout .753 (-.002). Mask widths read narrow (prox LAD ref 2.33 mm vs ~3);
  catheter check median 1.88 mm (5F/6F 1.67/2.00) so DICOM scale OK. Image heart rate (lag correlation) MAE 7.5 bpm, r .64, n 63.
- DeepCORO_CLIP: PRs #113 (c16a782, random surrogate pseudonyms) and #112 (c81f103, tests) merged with admin override at
  Robert's request; branch feat/ra-vitl-report-pretrain-rebased = ViT-L branch rebased on main + resize-default fix (9319dd4),
  local; swap in after the running pretraining ends.
- 2026-11-27 10:54 ET vitl_report_pretrain_v1: crashed twice overnight (NCCL timeout), idle 02:57-10:49 waiting for GPU 3 memory
  (foreign container). Fixed (DDP timeout 60 min, MIN_FREE_MB 17000) and restarted fresh 10:49 ET; ETA ~Sun Nov 29 evening.
- 2026-11-27 14:36 ET subpixel_edges_v1 (CPU, train only): half-max edges read catheter 1.67 mm (mask 1.26), prox LAD ref 2.65
  (mask 2.36; Dodge 1992 normal 3.7). Gate 1 passed for half-max only; G1 OOF .618 (< .65) -> STOP, validation not read.
  QC rules (ends/branches/bends/continuity/plausibility) pass 71% of frames; no AUROC gain. Physics-from-masks route closed.
  Bug noted: physics_ffr_screen_v1 geometry.py overwrites dref_prox_mm (2.33 reported; intended 2.46); G1 features unaffected.
- 2026-11-27 15:19 ET hemo_inputs_v1 (CPU, baseline pre-angio HEMO): image HR vs recorded MAE 7.3 bpm, r .62 (train n 1,240),
  r .57 val (15 fps .71, <=10 fps .35). v16 .754 -> v16+haemo .761 (+.006 [-.011,+.024]); +modality interactions .759. Below +.02: not integrated.
- 2026-11-28 11:30 ET vitl_report_pretrain_v1 epoch-1 hang debug (CPU only): attempt 3 also hung (step 913; 1-2 at 912/921). Rank 0 was blocked in next(train_loader), i.e. a stalled DataLoader worker. All 3,904 videos of batches 880-940 on both ranks decode cleanly under a 120 s timeout, so no bad file was found. Added a default-off train-split decode guard (try/except substitute + 300 s SIGALRM + faulthandler stack dump) and video_exclusion_path (empty list on the NAS) to the worktree /volume/repos/DeepCORO_CLIP_vitl_report (uncommitted); run config enables them. Supervisor tmux vitlrep:sup2 stopped at 11:11 ET (GPU 3 had freed); not relaunched. Details: experiments/step3/vitl_report_pretrain_v1/prereg.md, deviation 2026-11-28.
- 2026-11-29 07:29 ET hemo_film_head_v1 DONE (val read once): v16 .754; FiLM head .746; concat .752; matched control .744.
  FFR-only +.004/+.006 vs v16. Not worth integrating. Arm c at epoch 15/15 (combined lesion AUROC .6939 -> .8178 at ep13),
  ends ~10:30 AM ET; tmux scorec auto-scores c_final vs b_final/a_final (results_c/). ViT-L pretraining still waiting for GPU 1.
- 2026-11-29 09:03 ET local_features_research_20261129/report.md (Fable xhigh): masks already inform stenosis (mask-weighted
  view-token pooling integrated_model.py:480-484, log-mask attention bias in crops :489-491). RADAR-echo/EchoAlign use no pixel mask; neither shows
  local-alignment gains. Biggest levers: supervised encoder fine-tune (D4 +.145 probe), then v2->v3 crop bundle (4x320 px crops + 6 blocks); imaged r
  flat since v6; FFR no lever. Robert's "segmentation tokens" lever partly confirmed (it is the high-res crop pass, never isolated).
  Recommended: segment_token_pooler_v1 (zero-gated token-level mask-biased pooler across crops+views, RADAR blocks) vs gate-frozen control; CPU screens S1/S2 first.
- 2026-11-29 12:16 ET arm c (raw V-JEPA 2.0 + 15-ep EJ-FT recipe): distal-4 .222 vs EJ-FT .261 (-.038 [-.053,-.024]); 17-seg .363 vs .414.
  Keep EchoJEPA. After full supervised FT the angio-SSL start beats raw 2.0 by ~.04, though frozen it was .03 worse: frozen probes mislead.
  Arm d (raw 2.1, 15 ep) on GPU 3 until ~Wed. Crop-pass ablation chain started 12:15 PM ET on GPU 0.
- 2026-11-29 15:23 ET crop_pass_ablation_v1 (v16, validation, inference-only): distal-4 imaged r full .465 / no-crop .318 / mask-off .390
  (full-no-crop +.147 [.123,.172]; distal-specific +.064 [.039,.090]); imaged r .537/.439/.486; segs>.5 9/6/7; macro AUROC .866/.821/.848;
  lesion AUPRC all drop without crops; FFR/iFR .754/.748/.753 (no effect). Crop pass = main lever (upper bound). GPU 0 free.
- 2026-11-29 16:15 ET segment_token_pooler_v1 started (`experiments/step3/segment_token_pooler_v1/`, goal.md there).
  - **S1 on v13 (CPU, `screens/s1_v13.json`):** v13 e0 crop audit, 1,492 validation studies. Distal-4 imaged r is .523 with
    3+ crops vs .373 with 1 crop: +.150 [.037, .255]. P is not falsified. PDA goes the other way (.40 vs .53).
  - **Crops and runs:** each view gives at most one crop per segment, so "distinct runs with a crop" equals the crop count.
  - **Running:** S3 probe plus v16 logging for S1/S2, tmux `s3probe`, GPU 0, log `screens/logs/s3_probe.log`, ETA ~5:30 PM ET.
    - 1,000 validation + 600 train studies.
    - Arms change the distal-4 crops only: A1 8 crops, A2 448 px, A3 min side .12, A4 all three.
    - Pass rule frozen before results: `screens/s3_rule.md`.
  - **Pooler code:** `step3/segment_token_pooler.py`, plus small hooks in `integrated_model.py`, `integrated_multilayer.py`,
    `train_integrated_resumable.py` and `launch_integrated_resumable.py`. Backups are `*.bak_pre_stp`; frozen hashes are in
    `prep/SHA256SUMS`.
  - **Equivalence (`tests/equivalence_and_grad.json`):** with the gate at 0, outputs equal saved v16 e2 bit for bit; the
    gradient checks pass.
  - **Prepared, not launched:** `prereg.md` and `prep/{chain.sh,decide.py,overrides_C0.json,overrides_P.json}`. C0 and P
    have the same plan (sha 496f5b74).
  - **vitlrep auto-launched 4:01 PM ET** on GPUs 1 and 3 when GPU 1's foreign memory freed, as armed. It shares GPU 3 with arm d.
- 2026-11-29 17:21 ET segment_token_pooler_v1 screens DONE (`experiments/step3/segment_token_pooler_v1/screens/report.md`).
  - **S1:** distal-4 r with 3+ crops minus 1 crop: v13 +.150 [.037, .255]; v16 +.113 [-.050, .244], 1,000 val studies.
    P is not falsified, but the v16 interval includes 0.
  - **S2:** attention is already spread. One instance holds > .8 in 6-7% of bags (0.5% with 2+ crops); median max weight .36.
  - **S3** (rule frozen beforehand): K FAILS.
    - 8 crops: +.002 [-.001, .005].
    - 448 px: -.020 [-.056, .009]; dist LAD -.08, PL +.03.
    - min side .12: -.003.
    - All three: -.020.
    - K is not run.
  - **Prereg frozen** (`prereg.md`, `prep/decide.py`): C0 (pooler + gate frozen) vs P (trainable) from v16 e2,
    2 x 3,000 visits, seed 16, last epoch scored.
  - **Launch:** tmux `stp`, `prep/chain.sh`, GPU 0, `CUDA_VISIBLE_DEVICES=0`, MASTER_PORT 29641; C0 then P, ~16-18 h.
- 2026-11-29 17:55 ET **CPU thrash on the host since vitlrep started (4:01 PM ET)**.
  - **Host:** load ~100 on 64 cores, 93% system time, swap 8.7/10 GiB. vitlrep holds 216 GB RSS plus ~200 GB shmem in about
    48 loader workers.
  - **vitlrep itself:** its video_load_guard times out (5.5 min per sample).
  - **Effect on stp C0:** it started 5:22 PM ET and runs at ~16 s per step (v16 trained at 2.1 s); GPU 0 is at 0% utilisation,
    starved for data. At this rate one arm takes ~2-3 days.
  - **Arm d:** slowed too.
  - **Not touched (Robert's call):** vitlrep (armed by Robert) and arm d. The C0 numerics are unaffected; only wall time is.

### 2026-11-29 18:55 ET: segment_token_pooler_v1 C0 crashed; GPU 0 now occupied by an unseen process; chain stopped
- C0 (`experiments/step3/integrated_stp_v1_C0_run1`, pid 49868) died at about 6:16 PM ET at study 200/3,000 of epoch 0:
  `RuntimeError('DataLoader timed out after 180 seconds')` (`failure.json`). Cause: host thrash (load about 113 on 64 cores,
  swap 8/9 GiB, 190 GB shmem), mostly vitlrep's loaders. The committed resume point is epoch 0, study 0, so nothing is saved.
- The tmux `stp` chain is gone too, with no message in `prep/chain.log` (last line 5:37 PM ET). The cause is not known;
  a kill under memory pressure is the guess (dmesg not readable here).
- GPU 0 now shows 45.3 of 48.9 GiB used at 0% with no process visible from this container. No leftover trainer process
  exists here, so another container probably holds it. C0 needs about 30 GiB, so it cannot restart on GPU 0.
- Not restarted, nothing killed. vitlrep and arm d are untouched.
- To resume, once GPU 0 is free and the load is back to normal: `tmux new -d -s stp 'bash experiments/step3/segment_token_pooler_v1/prep/chain.sh 2>&1 | tee -a experiments/step3/segment_token_pooler_v1/prep/chain.log'`.
  First `rm -r experiments/step3/integrated_stp_v1_C0_run1` (no usable state), or let the chain's recovery path pick it up.
- Needs Robert: who holds GPU 0, and whether to pause vitlrep while C0/P run.
- 18:58 ET: GPU 0 is now at 100% utilisation from the unseen process. Crashed run moved to
  `experiments/step3/integrated_stp_v1_C0_run1_crashed1` (kept for the record). tmux `stp_rearm` runs `prep/rearm.sh`
  (log `prep/rearm.log`). It waits for GPU 0 < 2 GiB used and 15-min load < 70 on 3 checks 5 min apart, then starts the
  chain in tmux `stp`, which launches C0 fresh. Cancel it with `tmux kill-session -t stp_rearm`.
- 2026-11-29 20:56 ET: Robert: "No just wait". vitlrep is not paused; stp_rearm keeps waiting for GPU 0 to free and the load to drop.
- 2026-11-30 11:54 ET: GPU 0 freed (2 MiB) and load fell to about 12-26; rearm started the chain (tmux `stp`); C0 launched fresh into `integrated_stp_v1_C0_run1`.
- 2026-11-30 15:02 ET calcium_modification_v1 (CPU; dev=val, confirmation=old test only, 2025 deferred): Part 1 adjusted per AI quintile
  +3.6% [+1.5,+5.4] dev, +1.0% [-3.1,+3.8] test -> not confirmed; Part 2 (IVL/cutting/OPN, AI+): upfront 21/14, bailout 12/5 -> inconclusive,
  upfront longer (confounding by indication); Part 3 discordant +27% dev, +7% test (not replicated). Lesion tables in scratchpad only (identifiers).
- 2026-11-30 19:08 ET vitl_report_pretrain_v1 epoch-3 FROZEN probe (val): distal-4 .244 vs raw V-JEPA 2.0 .146 (+.099 [+.080,+.118]), CLIP-mViT .238,
  EJ-FT .261 (-.016 [-.033,+.001]); 17-seg .372. Prereg PASS + STRONG PASS at 27% of training. Run continues (epoch 4/11, ends ~Tue Dec 1 night).
  (The "Decision: REPLACE ... V-JEPA 2.1-FT" line in the probe md is a template label, not the prereg rule.) Calcium v2 inference: v16 shards on GPU 0.
- 2026-11-30 19:30 ET calcium_modification v2 (prereg Amendment 1; Robert approved 2025 read 04, RA/OA in primary, single-lesion kept):
  confirmation = old test 587 + 2025 950 + new "other" exams 835 single-lesion PCI lesions (2,179 patients). Other exams: 2,719 eligible
  (no training patients) -> 1,639 bagged, v16 scored in tmux `calcinfer` on GPU 0 (cap .35; VasoVision 90 min + v16 62 min, 0 errors;
  `experiments/cohorts/calcium_other_pci_v1/`). Part 1 adjusted per AI quintile +3.6% [+1.5,+5.6] dev, +2.0% [+0.6,+3.4] conf -> positive
  by rule but small (delta R2 .003; driven by other exams; test/2025 alone n.s.; v19.2 +0.6% n.s.); Part 2 upfront vs none +26% [+17,+36]
  (170 vs 775; longer, confounding) -> not positive; Part 3 discordant +7.5% [+1,+14] (exploratory). `experiments/calcium_modification_v1/results_v2.md`.
- 2026-12-01 07:51 ET vitl_report_pretrain_v1: OOM-killed in epoch 4 (Nov 30 ~3 PM), restart failed, orphans blocked GPUs until today; orphans
  killed, prefetch 4->2, resumed 07:51 ET (attempt 3). Arm d at epoch 9/15 (val AUROC .817). Status line now refreshes every 6 h.

- 2026-12-01 11:34 ET — DeepCORO_CLIP PR close-out (Robert, 2026-12-01): merged #137 (licence; closed #98), #116 (IVUS/OCT; no identifiers/secrets found), #123+#121, #126+#120, #125+#122 (yq conflict with #123 resolved, keeping #123's pin), #124+#119, #129+#127, #134+#131, #136+#132. Main = tested tree: 342 passed, 8 skipped, 0 failed (CPU, -m "not slow and not gpu and not real_data", huggingface_hub 1.5.0 per uv.lock). Left open: #130+#128 (conflict with #124, plus 7 cwd-leak failures), #135+#133 (conflict with #129), #118 (no fix; notebook outputs with MRN column/DICOM UIDs still on public main, needs Robert). #93 untouched.
- 2026-12-01 12:43 ET — DeepCORO_CLIP PHI cleanup (Robert, 2026-12-01): merged PR #138 (merge commit 80cb758). It strips outputs from all 4 tracked notebooks, replaces hard-coded study identifiers in plot_middle_frame.py, study_id_mapper.py and validation_logger.py with CLI args or placeholders, and adds a CI step that runs nbstripout --verify. #118's tests came in through #138; GitHub auto-marked #118 merged and it has a comment. Git history was NOT rewritten, so old commits still hold the outputs. Pre-existing on main: test_vasovision_unpinned_download fails in CI (pytorchvideo missing); locally the 2 linkage tests also fail because there is no sudo. Branch and worktree: fix/ra-clear-notebook-outputs, scratchpad/DeepCORO_CLIP-clear.
- 2026-12-01 23:05 ET vitl_report_pretrain_v1: OOM kill + orphans again; loader fix moved into the source config (was overwritten on restart); attempt 6 running, epoch 4 restarted; ETA end ~Thu Dec 3 morning ET. Arm d epoch 12/15 val AUROC .833.
- 2026-12-02 14:16 ET: **C0 complete** (finished Mon Nov 30 8:12 PM ET: epoch_00/01, epoch_01_val; trainer's selected distal mean r .433).
  The chain had died silently right after "C0 pid … on GPU 0: OK" both times. Bug: in `chain.sh`'s placement check,
  `grep -q … && {…}` was the last command in a `while` fed by nvidia-smi; when the last listed process was not ours
  (vitlrep on GPU 3), the pipeline returned 1 and `set -e`/pipefail exited the script. Fixed with if/fi (backup
  `chain.sh.bak_pre_fix`, tested). Lost ~42 h. Relaunched tmux `stp` 14:15 ET; it skipped C0 and launched P
  (`integrated_stp_v1_P_run1`). P ETA ~8 h train+val → scoring/verdict ~10-11 PM ET tonight.
- 2026-12-02 14:40 ET: P's first attempt hit the 180 s DataLoader timeout at about step 50 (load about 35-40, swap full). The chain auto-recovered (recover 1 of 4); at 14:47 P is training at about 2 s/step with load about 26.
- 2026-12-02 16:11 ET: P hit the DataLoader timeout again at about step 1,300 (load about 52-55). Recover 2 of 4; P resumed from its mid-epoch commit (step 1,125 at 16:17). A lab member asked in chat at about 16:00 for GPU 0 for a pretraining restart; not released, pending Robert's call.
- 2026-12-02 17:30 ET: P timed out a third time (recover 3 of 4). Each resume starts from the last mid-epoch commit (next_study 2016); at 17:32 P was at step 2,225 of epoch 0. If the 4-recovery cap is used up, plan: relaunch chain.sh (the counter resets; the resume is exact from the committed state), log it as an operational deviation, with no change to arms, data or the decision rule.
- 2026-12-02 22:30 ET vitl_report_pretrain_v1 DONE (11 epochs, 22:02 ET). Final frozen probe ep11 (val): distal-4 .251 [.229,.274], mean17 .399; vs raw 2.0 +.106 (pass, strong pass); vs CLIP +.013 [-.002,+.028]; vs EJ-FT -.009 [-.026,+.006], mean17 -.014. Plateau since ep6 (.250/.253/.251). Arm d (raw V-JEPA 2.1 SFT 15 ep): distal-4 .252, mean17 .393; vs arm c +.030 [+.016,+.044]; below EJ-FT (.261/.414): KEEP EchoJEPA. Orphan ViT-L workers on GPU 1 killed 22:20 ET. Next (pending Robert): 15-epoch EJ-FT-recipe fine-tune from encoder_ep11 vs EJ-FT (rule > +.03).

### 2026-12-03 1:49 AM ET: segment_token_pooler_v1 VERDICT: STOP the pooling route (validation only)
- Pre-registered rule (`prereg.md` s5, `prep/decide.py`), from `segment_token_pooler_v1/results.md`:
  - Distal-4 imaged r, P − C0: **+.000 [−.005, +.005]**. P .461, C0 .461, v16 .465; per-model CIs overlap.
  - r17 −.001 [−.003, +.001]; ICC17 −.003 [−.004, −.001]; macro AUROC −.000; FFR/iFR −.001. No harm gate failed.
- P's learned gate stayed about 0 (mean |g| .0004), so the pooler never really switched on. Reviving the idea would
  need a new prereg (non-zero gate init or higher pooler lr, longer training). That is Robert's call. No deploy, no test read.
- GPU 0 is free (since 1:43 AM ET); tmux `stp` has ended. Decision tree I33 is red (`decision_tree_20261203.png`).
- Ops: chain `set -e` bug fixed (cost about 42 h); P had 3 exact resumes after DataLoader timeouts.
- 2026-12-03 06:57 ET: arm e (EJ-FT recipe, 15 ep, init = report-matching ViT-L ep11) launched on GPU 1 (tmux vj21sft_e, port 37333), prereg Amendment 5 (rule e - EJ-FT distal-4 > .03, CI > 0); auto-scorer tmux score_e -> results_e.md. ETA ~3 days.
- 2026-12-03 ~10:15 PM ET: Robert asked for the requirements of the head-only pooler probe; sharing a GPU is allowed.
  Written: `experiments/step3/segment_token_pooler_v1/headonly_probe/prereg.md` (frozen decision rule) and
  `requirements.md`. Design: frozen v16 e2, one forward feeding 4 arms: Q1 = P head-only; Q2 = gate init 1; Q3 = fast
  lr; C = MLP on the feature only. 6,000 train visits; Q2/Q3 chosen on inner validation; primary distal-4 S − C.
  Rule: optimisation blocker if ≥ +.020 with CI > 0 and |gate| ≥ .05; redundancy if < +.010.
  GPU 2, about 7–9 h. Not implemented or launched yet.
- 2026-12-03 11:37 PM ET: **head-only pooler probe launched** on GPU 2 (Robert allowed GPU sharing), tmux `hprobe`
  (`headonly_probe/run.sh` supervisor, up to 10 restarts, placement check at +10 min), `CUDA_VISIBLE_DEVICES=2`,
  `MASTER_PORT=29651`, nice 10. Code: `headonly_probe/probe.py` (frozen v16 e2 from P's immutable snapshot; one
  no-grad forward per study replayed through v16's own forward_study for each arm). Logs: `logs/run.log`,
  `logs/supervisor.log`; outputs in `headonly_probe/run/` (commit every 500 visits). At the end `finish.sh` runs
  `crop_pass_ablation_v1/score.py` (S, C, v16, other) and `decide.py` → `verdict.json`.
  Executed checks (`checks.json`, all pass): (1) every arm and frozen v16 equal saved v16 e2 val predictions on 6
  studies, max |Δ| 0 over 152 columns; (2) grads reach only the arms (v16: 0 params with grad); (3) a 50-study smoke
  killed at 30 and resumed matches an uninterrupted run to GPU-nondeterminism level (same as two uninterrupted runs).
  Deviations, all recorded in prereg section 8: inner-val is 600 scored studies from the 10% of patients held out
  (10% is ~2,260 studies, not 600 as written); resume check uses "≤ repeat-run noise" (pooler attention backward is
  nondeterministic); DataLoader timeout 600 s. ETA: ~8 h training + ~5 h evaluation → verdict about Thu Dec 4, 1 PM ET.
- 2026-12-04 11:55 AM ET: **head-only pooler probe verdict: B_REDUNDANCY** (pre-registered rule, `decide.py`). Training ran
  without a restart (Dec 3 11:37 PM → ~6:40 AM), arm selection locked 6:53 AM (S = Q3, inner-val tie with Q2), validation
  done 11:35 AM. Validation distal-4 imaged r: v16 .465, Q1 .465, Q2 .464, Q3 .464, C .462; **S − C = +.002 [−.003, +.007]**
  (< +.010). Gates did open (Q2 mean |g| .99, Q3 .042), so optimisation was not the blocker: v16 already carries what the
  pooler could add. Guards pass. Token-level pooling route closed for good. GPU 2 released; tmux `hprobe` exited.
  Write-up: `experiments/step3/segment_token_pooler_v1/headonly_probe/results.md`. No test read. Tree node I35 → red.
- 2026-12-05 03:45 ET vjepa21_supervised_ft Amendment 6 (all-outputs, secondary; written 00:52 ET before any number and before arm e's result): frozen lesion (sten>=70/calcif/CTO/thrombus, trainer labels) + prox/mid LAD FFR/iFR probes for 13 encoders, CPU, val only. `eval_allcat.py`, `results_allcat.{md,json}`. Macro AUPRC best: sten>=70 EJ-FT .334; calcif CLIP .115; CTO CLIP .083; thrombus CLIP .157; FFR CLIP .717 (EJ-FT .603). Distal-4 best EJ-FT .261. "Preferred for all outputs": none (all fail distal-4 >= EJ-FT). Composite rank: CLIP +.166, ViT-L rep ep11 +.065 [-.008,+.155], ep8, ep6, EJ-FT 0, ... (driven by FFR/thrombus, small bases). ViT-L rep ep11 vs EJ-FT macro AUPRC: calcif +.006, CTO +.005, thrombus +.025 (CIs include 0), sten>=70 -.013 [-.021,-.005]; FFR +.089 [+.010,+.172]. Caveat: FFR probe trains on only 233 cached train studies. Hook: tmux `allcat_e` (allcat_e_when_done.sh, CPU) reruns with e_final when score_e writes cache/sten/e_final + sten_preds_e_final. Amendment 5 rule unchanged.
- 2026-12-05 22:25 ET arm e DONE: distal-4 .257 vs EJ-FT .261 (-.004 [-.018,+.011]); mean17 .409 vs .414; Amendment 5 rule NOT met (tie). vs arm c +.035. Auto 'REPLACE' line was a template error (compared with c), corrected in results_e.md. All-category row for e running (allcat_e).
- 2026-12-06 00:25 ET arm e all-category: composite +.003 [-.056,+.084] vs EJ-FT (rank 5; frozen report-matching ep11 was +.065, CLIP +.166); FFR AUPRC .649 vs frozen .692, thrombus .102 vs .116: fine-tuning washed out the report-matching lesion/FFR edge. Decision tree E9 -> yellow.
- 2026-12-06 07:55 AM ET **report_align_v1 launched** (Robert "Go" 2026-12-06: "add report matching to v16's training rather than only
  changing its encoder"). Prereg (frozen before R training): `experiments/step3/report_align_v1/prereg.md`.
  Design: arm R = v16 e2 + C0's exact schedule (same overrides, plan sha256 496f5b74…, seed 16, pooler present/frozen) + a
  training-only cosine distillation: head LN→2048→1024→GELU→512 on [mean pass-1 tokens ; mean of 18 segment features] → frozen
  DeepCORO-CLIP 8av1xygm study embedding (mViT+proj+aggregator per video, mean of L2-normed videos; 5,336/5,336 train rows,
  26,207 videos, 0 errors, `report_align_v1/teacher/`). Weight 8.0 from the pre-set gradient-scale rule (0.5 × median
  ‖g_main‖/‖g_align‖ = 7.7). Control = existing C0 (`integrated_stp_v1_C0_run1`), not retrained.
  Primary: Δ(R−C0) lesion/FFR score = mean(calcif, CTO, thrombus macro AUPRC, prox/mid LAD FFR/iFR AUROC), CI > 0; harm gates
  distal-4 r, r17, macro AUROC (CI lower > −.005), no segment drop > .02 with CI < 0. Validation only, last epoch, no test read.
  Smoke (`report_align_v1/tests/smoke_pass.json`): weight 0 reproduces C0's first 6 graph-batch losses bit for bit (after a fix:
  torch.manual_seed inside fork_rng reseeded CUDA dropout RNG); weight 8 finite. Code: `integrated_model.py` (ReportAlignHead,
  enable_report_align_head, result["report_align_embedding"]), `train_integrated_resumable.py` (teacher load, loss,
  loader_timeout), `launch_integrated_resumable.py` (keys + teacher sha binding); pre-edit copies in `report_align_v1/prep/pre_edit/`.
  Running: tmux `ralign` (`report_align_v1/prep/chain.sh`, auto-resume ≤6, placement check at +15 min, then
  `prep/score_and_decide.py` → `report_align_v1/{results.json,verdict.json,results_auto.md}`), GPU 1 (`CUDA_VISIBLE_DEVICES=1`),
  `MASTER_PORT=29661`, run dir `experiments/step3/integrated_report_align_v1_R_run1` (W&B aaeaef2d), logs
  `report_align_v1/logs/chain.log`, `<run>/training.log`. ETA verdict ~4:30-5 PM ET Dec 6 (C0 took 8.3 h). Tree node I36 (blue).
  Stop: `tmux kill-session -t ralign`, then kill the trainer by process group (command in chain.sh header).
- 2026-12-06 1:20 PM ET **distal_miss_audit_v1** (Robert "let's do 2"; prereg before any number; validation, CPU, no
  training, no test read). `experiments/step3/distal_miss_audit_v1/{prereg.md,audit.py,results.json,results.md}`.
  Frozen v16 e2 val predictions; dedicated view per distal segment from C-arm angles. G1 (dedicated view in bag) 85.6% of
  rows, r .486 [.452, .516]; G2 (view only in PCI-phase videos, excluded by the bag's "diagnostic" rule) 9.7%, r .337;
  G1 − G2 +.149 [+.063, +.242] (rule needed G2 ≥ 10%: not met as written); G3 (not acquired) 4.7%. Error anatomy:
  70-99% distal lesions read at 28 on average (other segments 42), 44% of distal squared error; occlusions 23 (other 53).
  Reading: mainly a reading problem (r(G1) < .60). Proposed next (needs Robert's OK, GPU ~1 h): crop coverage on G1
  severe misses. Tree node I37 (yellow).
- 2026-12-06 1:20 PM ET **label ceiling re-check** (Robert: "check also the labelbox annotation"). Labelbox expert reads vs
  report: core-lab B (2 annotators) r .483 (distal .474 [.257, .653], n 134); 2,000-stenosis project .462 (distal .458);
  the two sets overlap heavily. The 30-day repeat-cath ceiling (.87-.92) is inflated: reports are not independent (r among
  pairs both graded .89-.98). The earlier "labels leave a lot of headroom" claim is withdrawn; v16 distal .465 is in the
  expert-vs-report range. Reader study (400 test studies × 5 readers) has no export yet; it is the proper ceiling.
  `experiments/step3/distal_miss_audit_v1/label_ceiling_check.md`. Tree I37 updated.
- 2026-12-06 PM ET reader study status (Gmail, read-only): last progress count Robert's Nov 30 email = 5 of 2,000 reads
  (Raid 5); Dec 4 email changed the answer scale to 10% steps, so earlier reads must be redone. No email has set an
  end-of-December target. `~/.labelbox_key` is rejected by Labelbox ("Invalid API key", 47 bytes), so live counts could
  not be pulled; needs a new key. A reply draft asking for completion by Dec 31 (~80 studies/week/reader) is in Robert's
  Gmail drafts, not sent.
- 2026-12-06 16:22 ET report_align_v1 VERDICT (validation): primary lesion+FFR R-C0 +.000 [-.009,+.009]; distal-4 imaged +.002 [-.011,+.015] (harm gate fails on CI lower bound) -> pre-registered label HARM_DO_NOT_ADOPT; CTO AUPRC +.016 [+.000,+.026], FFR/iFR -.020 [-.043,+.003], ICC17 -.007. Not adopted. Decision tree I36 red. GPU 1 free.
- 2026-12-06 4:31 PM ET **lesion_label_audit_v1** (read-only, CPU, val only): no QCA geometry links to any DeepCoro study (DeepQCA/QCA_Data/QCA_Stenosis are 2002-2014 trial data, 0 study links; CathAI_Algo3 boxes non-MHI, 0 links); CathAI_Stenoses = automated detections only (18,791 canonical studies; 759/147/128 with prox/mid LAD pressure); human lesion reads (Labelbox 2000 + core-lab B) overlap prox/mid LAD pressure in ~17 train / 7 val studies. Exploratory screen (not pre-registered): v16 val .754; v16 + CathAI LAD detection features CV .735 vs .757 (seed-0 diff -.006 [-.043,+.027]). Recommendation: no lesion-supervision run; QCA on the 276 val pressure studies first if the FFR route is kept. Screen output `experiments/step3/lesion_label_audit_v1/screen_results.json` (report.md not written: the harness blocked report files from this agent; full text was returned to the caller).
- 2026-12-06 5:15 PM ET **physics_ffr_screen_v2** (Robert's 12-06 "derive those values automatically from the actual segmentation masks"; pre-registered, CPU, train + val): lesion-localised QCA on prox+mid LAD (sub-pixel half-max edges on the grey frame, MLD restricted to labels 6/7, 75th-pct shoulder reference, LL at <0.75 ref, Gould dP, ED-proxy frames, 2 least-foreshortened views). The v1 masks were already the R3 ARCADE teacher ensemble (`../frozen/v1`), so no better masks existed. Train prox LAD ref 2.75 mm (target 2.8 not met; mask 2.42). %DS vs report r .14 (train and val). Val: QCA alone .615 [.551,.677]; v16 + QCA cross-fit -.013 [-.031,+.005]; v16 .754 -> **STOP**. Coverage 252/276 val studies. `experiments/step3/physics_ffr_screen_v2/results.md`; decision tree P16 (red).
- 2026-12-07 09:24 ET FFR reflection (Fable 5.2 xhigh) on Jimmy round 2 + MHI: experiments/step3/ffr_reflection_20261207/reflection.md. Key: gap is cohort/label not recipe; .833 not comparable (ensemble, grid picked on scored patients, 76% Stanford weight); estimated ceiling ~.75-.78 on MHI mixed FFR/iFR; recommend locking 500 new Stanford FFRs as test, scoring Jimmy's best single model on MHI val, blinded-reader ceiling, restating .75 target as gray-zone metric. Jimmy page on Notion updated with round 2.
- 2026-12-08 22:49 ET **FFR hill-climb M1** (plan `experiments/step3/ffr_hillclimb_plan_20261209/plan.md`; pre-registered, CPU, validation 295 prox/mid LAD): v16 .754, v12 .734, CLIP probe .758 train-fit / .722 val refit, EchoJEPA .652, v4/v6 max-LAD .695/.687; upper bound z(v16)+z(CLIP refit) .770, +.016 [-.012,+.044] -> INCONCLUSIVE (not >= +.02 with CI>0, not < +.01); gain in iFR only (FFR -.001); train-fit CLIP variant +.030 [-.001,+.061] (secondary). No M6 on this basis. `experiments/step3/ffr_hillclimb_m1/results.md`; decision tree P17 (yellow).
- 2026-12-08 23:15 ET **FFR hill-climb M5 (a, b)** (plan B2 row M5; GPU 0, ~25 min): released v16.1 (NAS code_v16 inference.py + v16 weights) on the 50 FAME 3 review cases, left cines Jimmy used (290): predicted FFR vs Jimmy's `pred_ffr_jepa_zeroshot` median |diff| .002, max .009, none > .01 -> **parity PASS** (all 421 cines, secondary: median .003, max .011). Shift (descriptive, no AUROC on the 50): fps 15 [15,15] vs MHI pressure-val 15 [10,15]; frames 58 vs 71; 512 px in both (14% of FAME left cines 736-960 px); left cines/case 6 [5,7] vs MHI all runs/study 6 [4,7]; v16 P(FFR<=.80) .56 [.43,.68] vs .46 [.30,.62], prox / mid LAD % 32 / 39 vs 23 / 30 (FAME medians at MHI 66th-73rd percentile; expected, the 50 are enriched). `index_cines.csv` not in the share; `cines.csv` used. `experiments/step3/ffr_hillclimb_m5/results.md`; tree P18 (yellow).
- 2026-12-08 23:32 ET **FFR hill-climb M3 launched** (pre-registered `experiments/step3/ffr_hillclimb_m3/prereg.md`, written 23:20 ET before training): tmux `ffr_m3`, supervisor `run_m3.sh` (log `ffr_hillclimb_m3/logs/supervisor.log`), physical GPU 0 only, MASTER_PORT 29673, auto-resume, scoring automatic (`score_m3.py` -> `results.md/json`, `M3_DONE` marker). Sequence: (a) CLIP joint FFR+iFR fine-tune (DeepCORO_CLIP worktree `/volume/repos/DeepCORO_CLIP_ffr_m3`, branch `feat/ra-ffr-hillclimb-m3`, changes staged but NOT committed: no git identity on this host; config `config/linear_probing/DeepIFR/lad_ffr_ifr/m3_ffr_ifr_joint_seed0.yaml` + resume best-epoch fix; outputs `ffr_hillclimb_m3/clip/`; epoch on 15% train patient hold-out) ~6-7 h; then (b) JEPA v16 e2 warm start J24 (24 blocks, enc lr 2.5e-6) `step3/integrated_m3_J24_run1` ~10-11 h, then J6 control `integrated_m3_J6_run1` ~6-7 h. Declared deviations: JEPA 1 epoch x 4,000 visits, constant lr (trainer has no cosine), no JEPA hold-out (single epoch). Control for CLIP = M2 all-label head (M2 val_scores). Stage 1 pass: arm - control >= +.015 and >= v16 .754. ETA all done ~2026-12-10 00:00 ET [est]. J24 smoke `ffr_hillclimb_m3/jepa/smoke_J24` (W&B 9d94e578, killed after 100 steps; peak 26.2 GiB).
- 2026-12-09 00:08 ET **FFR hill-climb M2** (`experiments/step3/ffr_hillclimb_m2/`; pre-registered 2026-12-08 22:54 ET; CLIP extraction GPU 3, 4.5 min wall, tmux ffr_m2, 1,092 new train studies, parity bit-exact; probes CPU; validation 295 read once): frozen DeepCORO-CLIP probe 233 labels .758 (reproduces .760), all 1,390 train labels .769 (+.011 [-.024,+.048]; learning curve 25/50/100% .764/.766/.769, last doubling +.003) -> labels NOT a lever; FFR-only on FFR rows .737 vs pooled .707 (+.031 [-.031,+.092]) -> meets rule on point (still < v16 FFR .770); iFR-only -.005 -> no; v16-feature pressure-drop head at wire position vs matched control +.005 [-.018,+.027] (.730/.724, both < v16) -> no. Secondary UB z(v16)+z(CLIP all labels) .787, +.033 [+.006,+.060] vs v16 (iFR +.038, FFR -.017). Decision tree P20.
- 2026-12-09 00:40 ET **FFR hill-climb M6 pre-registered and QUEUED** (`experiments/step3/ffr_hillclimb_m6/prereg.md`, written 00:15 ET before teacher build / training / any M6 validation read; trigger = M2 secondary UB +.033 [+.006,+.060]; Robert "do them all", 1 GPU). Design: v16 recipe (3 x 4,000 visits, seed 16, same sampled order sha e09703f9, all losses/weights = v16), warm start v16 e2; ONLY change = pressure-distillation target on 861 pressure-labelled train studies (1,076 rows; cohort `experiments/cohorts/curated_m6` = curated_v16 + new `ptch_*`): teacher = (z(v16 e2 logit) + z(CLIP all-label probe))/2, CLIP probe OUT OF FOLD (M2's 5-fold patient-grouped StratifiedGroupKFold, C=.01; reproduces M2 OOF .742), quantile-mapped onto v16's own target values (marginals identical). Stenosis anchor + lesion distillation unchanged. Train-side (`teacher_summary.json`): new target AUROC .860 vs old .909 (old/v16 in-sample on train; CLIP OOF .752), Spearman new vs old .83-.90. CPU smoke PASS (`smoke/smoke_cpu.json`: launcher config = v16 except out/checkpoint, plan sha = v16, dataset items return new targets, loss finite); no GPU smoke (GPU 0 busy with M3). Waiter: tmux `ffr_m6`, `prep/chain.sh` (log `ffr_hillclimb_m6/logs/chain.log`) polls `ffr_hillclimb_m3/M3_DONE`, then launches `step3/integrated_m6_ffrdistill_run1` on physical GPU 0 only (MASTER_PORT 29681, cap 20 GiB, <= 6 auto-recoveries), then `score_and_decide.py` (epochs 0-2 vs v16 e2, v16 selection rule + harm gates) -> `results_auto.md`, `verdict.json`, `M6_DONE`. ETA: start ~2026-12-10 00:00 ET (M3), done ~2026-12-10 14:00-16:00 ET [est from v16 12.5 h + scoring]. Adopt as candidate only if Δ >= +.02 with CI > 0 and harm gates hold; no matched control (extra-steps confound stated). No test read without Robert's approval. Decision tree P21 (blue, queued).
  - M6 note 00:45 ET: waiter running (tmux `ffr_m6`, passed smoke + hash checks, silent until M3_DONE). Scorer pipeline tested on the existing stp C0 run (v16 e2 + 2 x 3,000 more steps on the unchanged v16 teacher; already-read validation predictions, no new read): pressure e1 .765 vs v16 .754 (+.011 [-.009,+.031]) but 17-seg imaged r -.005 [-.008,-.001] fails the harm gate -> continued training alone moves pressure by ~+.01 and costs r; read M6 against that.
- 2026-12-09 08:00 ET **3-vessel pressure model (physiology_3vessel_v1) pre-registered and being QUEUED** (Robert 2026-12-09: FFR on every epicardial vessel, prox/mid LAD / LCx / RCA, + left main, one head per wire position). `experiments/step3/physiology_3vessel_v1/` (prereg.md written 07:35 ET before any training / validation read). Cohort `labels.parquet` (`build_labels.py`) = the LAD cohort rules per vessel (FFRHYPEREMIE / IFRHYPER, basal unused, most-distal segment per vessel per modality, side-matched diagnostic no-stent video, canonical identity policy); LAD subset reproduces strict_labels.parquet exactly (2,047/2,047). Prox/mid val rows (positives): LAD 295 (137), LCx 76 (6), RCA 93 (9), LM 23 (9); train LCx 356 (41), RCA 390 (36), LM 104 (32); test counts only. Raw LESION.ARTERE filled on 100% of pressure rows (lesion segment, not wire-tip coordinates; no wire-position field exists). Design: v16 e2 + `src/pressure3v.py` (7 position heads LM / prox-mid LAD / LCx / RCA, shared MLP on own segment + upstream path mean/max + territory mean; per-vessel readout = max logit / min value), v16 LAD head + all anchors unchanged, weight .5 per measurement, masked; cohort `experiments/cohorts/curated_3v` (curated_v16 + p3v targets prox/mid only, as v15/v16 + 531 non-LAD `::pressure` rows). Matched control = same run with pressure3v_weight 0 (M3-J6 cannot serve: its order visits only ~80 LCx/RCA studies). Code runs from `physiology_3vessel_v1/src/` (live step3 untouched; M3-J6 and M6 launch from it). Primary: pooled LCx+RCA AUROC (15 val positives, per-vessel CIs too wide); adopt if CI lower > .65 + LAD drop ≤ .01 vs control + harm gates; secondary per-position, LM, localization check. CPU smoke PASS (`smoke/smoke_cpu.json`). Chain: tmux `ffr_3v`, `prep/chain.sh` (log `logs/chain.log`, MASTER_PORT 29691, GPU 0 only) waits for `ffr_hillclimb_m6/M6_DONE`, runs `integrated_3v_run1` then `integrated_3v_ctl_run1`, then `score_3v.py` -> `results_auto.md`, `3V_DONE`. ETA [est]: 3V ~2026-12-10 late evening ET, control + final score ~2026-12-11 afternoon ET (~25 GPU-h). No test read without Robert. Decision tree P22 (blue).
- 2026-12-09 11:12 ET ffr_ensemble_v1 (Robert: 'Do ensemble model'; exploratory, post hoc on validation, not adoptable): v16+CLIP fine-tuned .788 (+.034 [+.006,+.061]); v16+CLIP frozen .787; v16+both CLIP .792 (+.038 [+.004,+.072]); gains on iFR, FFR below v16. J24 to be added when done.
- 2026-12-09 11:55 ET **M6 amended -> M6v17** (Robert 2026-12-09: "Can we distill the weights of CLIP into v17 to maximise iFR, and give me always a breakdown over 3 vessels"; `experiments/step3/ffr_hillclimb_m6/prereg.md` Amendment 1, written 11:20 ET before any teacher build / training / M6v17 read; files in `ffr_hillclimb_m6/amend1/`). Original v16 M6 never started (waiter killed by process group 11:14 ET, no run dir). Design: warm start v17 e2, v17 recipe (peak_s3, label repair, one-sided post-PCI, curated_v17, seed 17, plan sha 65057300), 3 x 4,000; only change = pressure-teacher target (z(v17 e2 in-sample) + z(CLIP frozen all-label probe, M2 5-fold patient OOF)) / 2 on ~856 train studies, quantile-mapped onto v17's targets -> cohort `curated_m6v17`. CLIP choice: frozen head (OOF train iFR .749); fine-tuned M3a e6 ineligible (trained on 85% of teacher studies, no OOF; hold-out iFR .733 vs frozen .718). Primary: prox/mid LAD iFR AUROC (220) vs v17 and v16; adopt if iFR Δ vs v17 >= +.02 CI > 0, pooled >= v17 - .01, harm gates vs v17. Matched control CTL17 (v17 e2 continuation, own targets, same seed/steps) right after. Every report has the 3-vessel table (LAD/LCx 6 abn/RCA 9 abn/LCx+RCA/LM). Smokes PASS (CPU; scorer reproduces v17 .794, v16 .754). Queue: tmux `ffr_m6` (`amend1/chain_v17.sh`, log `amend1/logs/chain.log`, GPU 0 only, port 29681): M3_DONE (~9 PM ET) -> v17 train extraction (~30 min) -> teacher -> CPU check -> M6v17 `integrated_m6v17_ffrdistill_run1` (~12.5 h; results `amend1/results_auto.md` + `amend1/M6V17_SCORED` ~noon ET Dec 10) -> CTL17 `integrated_ctl17_v17cont_run1` (~12.5 h) -> rescore -> `ffr_hillclimb_m6/M6_DONE` (~1 AM ET Dec 11) -> tmux `ffr_3v` starts (unchanged marker; 3V now follows CTL17). Decision tree P21 updated (`decision_tree_20261209_m6v17.png`). Note: another session's tmux `ens_ft` is running `infer_clip_ft_cpu.py test` on CPU (not this work).
- 2026-12-09 11:54 ET ffr_ensemble_v1 TEST READ (pre-registered `experiments/step3/ffr_ensemble_v1/prereg_test.md` 11:15 ET; Robert 2026-12-09 "I allow you"; deployable-option result, NOT a goal.md result — ensembles excluded by the one-model rule). Canonical test prox/mid LAD, 270/271 rows (1 study has no test bag; 123 abnormal), validation-frozen z-scores and Youden thresholds, patient bootstrap 2000 seed 0. v16 .723 [.658,.787] (= release .7229); CLIP-ft .733; CLIP frozen .709; **E1 v16+CLIP-ft .750 [.687,.810], Δ +.027 [-.003,+.058] → not shown to improve** (iFR Δ +.038 [+.006,+.072]; FFR -.015); E2 +.015 [-.016,+.044]; E3 +.022 [-.016,+.060]. E1 at val threshold: sens .585, spec .762, PPV .673, NPV .687 (v16 .634/.714/.650/.700). CLIP inference on CPU (GPU 0 had 6.5 GB free), parity vs GPU val outputs: ft max |Δp| .0003, frozen rel L2 ≤ .0011. Files: results_test.md/.json, score_test.py; test_read.lock set (do not re-run). Identifiers only in test_read/private/.
- 2026-12-09 20:19 ET M3 DONE: J24 .756 vs J6 control .750 (+.006) and v16 .754 -> Stage 1 FAIL, JEPA full fine-tune closed at MHI. CLIP fine-tune M3a .776 vs frozen-CLIP control .769 (+.007 < .015) -> FAIL (scorer printed 'pending' because the control column name did not match; verdict by hand). Per-vessel J6: LCx .456, RCA .678, LCx+RCA .584 (6/9/15 abnormal). M6v17 next.
- 2026-12-10 1:15 PM ET **timi_flow_v1 PLAN (draft, nothing launched)** (Robert: "fine tune v16 to also have TIMI flow"). `experiments/step3/timi_flow_v1/plan.md`. Data check (read-only): video-parquet `{seg}_timi` unusable (3,594 all-zero empty-report fills; TIMI<3 in only 6/599 prox LAD 100%); raw ANGIO_RESULTATS `PRETIMI` true scale (-1 = not recorded 93%; 0/1/2 linked train 31/27/62, val 4/7/18, test 6/6/20); final `TIMI` shifted one grade (as v10). Label: vessel-level TIMI 0 (PRETIMI 0 or 100% stenosis) / 1-2 (explicit or audited text) / 3 default. Stage 0 frozen probe (v16 + CLIP/EJ/v4/v6), stage 1 fine-tune + matched control only if warranted. Primary slow-flow AUROC vs v16-severity baseline; ~25 val positives (CI ±.10). Awaiting Robert's answers (CTO=0? post-PCI? text-mining? GPU).
- 2026-12-10 PM ET reader study: Robert's 9:48 AM "new priorities" email puts procedure-phase labelling first and the reader study second; the Dec 6 end-of-December reminder draft (not sent) now conflicts with it.
- 2026-12-10 1:50 PM ET **timi_flow_v1 recheck done** (5 read-only CPU agents; `experiments/step3/timi_flow_v1/recheck/01..05_*.md`, plan.md section 8). Low TIMI is scarce from under-recording (TIMI field filled on ~0.5% of lesions; ~3% of expected TIMI 0/1 culprits recorded), not case mix (2,819 STEMI / 1,480 primary PCI). Merged `_timi` (DicomVideoProcessing merge_report.py) fills blanks with 3 → 8,318/8,396 100% segments = TIMI 3. Explicit TIMI ≤2 via LESION.TIMI: 268/63/63 (TIMI 1-2 only ~193/52/49). Occlusion → TIMI 0 gives ~4,500 train / 960 val main vessels (Robert: CTO = TIMI 0). Prior-CABG studies absent from the 2017-24 video parquet; acute culprit sides often lack a diagnostic-status run. Slow flow needs new reads (proposal: ~450 STEMI exams with treated 90-99% lesion).
- 2026-12-11 ET **timi_flow_v1 recheck 2** (3 read-only CPU agents; `experiments/step3/timi_flow_v1/recheck2/`, plan.md section 9): slow flow searched in every exam 2016-2026 and every source. Raw CSVs have no comment columns; report text adds 48/8/12 new baseline slow-flow vessels (`B_text_labels.parquet`); ~72% of mentions are non-STEMI; Labelbox/DICOM/LLM tables/Notion/Slack hold no flow grades. Pooled ceiling ≈ 290 / 65 / 70 TIMI 1-2 vessels → slow flow still needs new reads.
- 2026-12-11 00:17 ET M6v17 VERDICT: NEGATIVE (no epoch passes harm gates; primary also missed). Best e1: LAD iFR .802 (+.008 vs v17 [-.006,+.024]; +.041 vs v16), pooled .799 (+.005 vs v17; +.045 vs v16); e1 failed distal-4 gate by .0001 (CI lower -.0051), e0 macro-AUROC gate, e2 lesion gate. Per vessel e1: LCx .486, RCA .720, LCx+RCA .620 (+.050 vs v17). CTL17 running next.
- 2026-12-11 00:31 ET M6v17 e1 TEST READ launched (Robert approved step 1 ~00:25 ET). Prereg: ffr_hillclimb_m6/amend1/test_read/prereg_test_m6v17.md (sha in .sha256): B1 prox/mid LAD pooled >= v19 + .02; H1 macro AUROC, H2 r, H3 lesion L >= v19 - .01; H4 FFR-only >= v19 - .03. Epoch 1 = PI override (rule picked none). Lock integrated_m6v17_curated_test_eval_v1/validation_selection.json (ckpt sha 33fc70aa...). tmux m6test, GPU 0 shared with CTL17; log integrated_m6v17_curated_test_eval_v1/test_chain.log; ETA ~05:00 ET.
- 2026-12-11 09:37 ET M6v17 e1 TEST: NOT release-eligible (B1 +.015 vs v19, bar +.02). Pooled .720 (v19 .705, v16 .723), FFR .776, iFR .703; macro AUROC .878 (=v19). Non-LAD at chance. v19.2 stays deployed; step 2 not started. test_read/results_test_m6v17.md
- 2026-12-11 11:09 ET CTL17 stopped (Robert: do multi-vessel). M6_DONE written; ffr_3v chain launches 3V on GPU 0.
- 2026-12-11 11:20 ET Robert approved permanent deletion: experiments/_archive_20261211 (136 dirs, red/yellow tree branches) + step3 integrated_m3_J24/J6, m6v17 crashed1, ctl17 runs. /volume 4.8T -> 3.0T used (72% -> 45%). Record: experiments/deleted_20261211.md (+ archive README, classification.csv).
- 2026-12-11 13:43 ET Robert: Nano Banana 3 (Google Gemini API) approved for ANONYMIZED images, no contract needed (his decision as PI); total budget $2,000 (DeepCoro + RADAR). Key ~/.nanobanana3_key (shared). Pilot: experiments/nb3_arcade_pilot.
- 2026-12-11 15:02 ET Nano Banana 3 ARCADE benchmark done (1,800 calls, ~$80): vessel Dice .651 (centreline .944, run agreement .906), few-shot .675, SYNTAX macro Dice .403, stenosis F1 .476. Dataset /media/data1/datasets/DeepCoro/arcade_nanobanana3_inference/v1 (index sha 1b978b19...); Notion Original Datasets page 4330855e-87b6-81a2-a3bf-f4f9f2a2b702. Robert: hold Jimmy email; next = train segmentation with NB3 masks.
- 2026-12-11 19:59 ET NB3 dataset v2 (+998 ARCADE train pseudo-labels, consensus maps; segment-label run agreement only .57) at /media/data1/datasets/DeepCoro/arcade_nanobanana3_inference/v2 (index sha 30204d3d...); Notion dataset page updated with v2 + methodology. Production seg ensemble frozen/v1 on ARCADE test: macro .583, vessel .756 (comparator). U-Net ARCADE-only .553/.731; merged + nb3 arms running (seg_train/).
- 2026-12-11 22:54 ET 3V epoch 0 interim (validation, vessel-specific heads vs v16 LAD head): LAD .742 (v16 .754), LCx .505 (6 abn; v16 .465), RCA .701 (9 abn; .697), LCx+RCA .594 (.592), LM .683 (9 abn; .563). Not decision epoch (prereg scores e2). Seg retrain arms (ARCADE test macro/vessel): frozen/v1 .583/.756, U-Net ARCADE .553/.731, ARCADE+NB3 .583/.741, NB3-only .432/.646.
- 2026-12-12 02:54 ET Seg scaling (U-Net R34, ARCADE test macro Dice at 125/250/500/1000 imgs): ARCADE .441/.489/.528/.553; ARCADE+NB3 .445/.509/.546/.583 -> ~+.03-.04 per doubling, not saturated (data-limited). figures/scaling_law.png, seg_train/scaling_points.csv. Model-size runs (R101, MiT-B2) queued, blocked on GPU 0 memory (3V + TIMI s1). Robert ~2:30 AM: GPU 0 order = 3V control before TIMI; told TIMI session (pause s1 if still running when 3V e2 completes; hold timi ctl until 3V ctl launched).
- 2026-12-12 02:59 ET Robert approved 20 sample anonymized MHI key frames (nb3_mhi/sample20_grid.png) and ~2,000-frame NB3 labelling (~$270, cap $300). Export -> /media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v1 (mapping in private/, 700). tmux mhiexport.
- 2026-12-12 09:27 ET Robert: use GPU 2 for training (overrides the earlier GPU 2 off-limits rule for this work). Seg runs moved to cuda:2 (tmux seggpu2: merged_mhi, then R101/MiT-B2 model-size). NB3 billing 403 since 8:01 AM ET (1,339 MHI few-shot vessel calls failed); segment maps complete (1,971 frames with both runs).
- 2026-12-12 10:46 ET 3V epoch 1 interim (own-vessel heads, val): LAD .760 (iFR .771, FFR .730), LCx .521 (6 abn), RCA .770 (9), LCx+RCA .653 (15), LM .619 (9). Seg (ARCADE test macro/vessel): R34 ARCADE+NB3+MHI .574/.728 (no gain vs .583; LCx-system .479); R101 ARCADE .528, R101 ARCADE+NB3 .583; MiT-B2 ARCADE .595/.764 (best so far); MiT-B2 ARCADE+NB3 running (GPU 2).
- 2026-12-12 11:19 ET Robert: relabel ARCADE train with NB3 for all 25 categories, uniform scheme (segments25.py: ARCADE category ids 1-25, colours from RGB grid {0,128,255}^3). tmux nb3_25 waits for billing (403 outstanding balance), then 50-image test (gate: shared-13 macro >= 13-class prompt - .05), then 1,996 train calls; cap ~$110.
- 2026-12-12 11:23 ET View labels joined for all 2,300 MHI key frames (2017-2025 VIDEO_LEVEL parquet by file basename; mhi_keyframes_nb3/v1/views.csv, no identifiers). segments25.prompt_for(view, angles) adds the view + Robert's cranial/caudal LAD vs LCx rules to the NB3 prompt.
- 2026-12-12 11:38 ET Procedure/view classifier 2.0 plan updated with a PROJECTION head (Notion 4320855e87b681d8a9ecc9d1a5ae7495 + NAS PLAN_JEPA_BACKBONE.md; old copy _v20261210.md). Robert: reuse JEPA encoder, images + videos.
- 2026-12-12 12:10 ET MiT-B2 26-class (ARCADE + NB3 consensus, disagreement=ignore), 3 seeds: test macro .618/.619/.617, vessel .740/.738/.744. 3-seed ensemble vs production frozen/v1 (ARCADE test, paired 2,000 image bootstraps): macro .637 vs .583 = +.054 [+.037, +.070]; vessel .753 vs .756 = -.003 [-.012, +.008]. PASSES phase-2 gate (>= +.02, CI > 0). seg_train/mitb2_26c_ensemble_vs_frozen.json, weights seg_train/mitb2_26c_seed{0,1,2}/best.pt.
- 2026-12-12 12:44 ET Spawned background agent: procedure/view classifier 2.0 on DeepCORO-JEPA v19.2 encoder (GPU 2 only, tmux pvc2_*), heads phase (diagnostic/PCI/post-PCI; weak labels if Labelbox export absent), main structure 12, contrast, dominance, stent, projection 12 (DeepCORO-CLIP indices) + angles; video + still modes; baseline VasoVision 1.0.6. Outputs procedure_classifier_retrain_20261209/train_v0/runs/.
- 2026-12-13 11:07 ET SUMMARY. (1) 3V multi-vessel FFR epoch-2 (decision epoch, validation, interim, control running since 2026-12-12 19:05 ET, ~Dec 14): LAD .713 (v16 .754), LCx+RCA .561, LCx .486 (6 abn), RCA .647 (9), LM .722 (9) -> regressed from epoch 1 (LAD .760, LCx+RCA .653); final gates need control. (2) Segmentation: MiT-B2 26-class 3-seed ensemble (ARCADE+NB3 consensus, ignore disagreement) ARCADE test macro .637 vs production .583 (+.054 [+.037,+.070]), vessel even; not deployed. (3) View/procedure classifier 2.0 agent (GPU 2): encoder parity OK, weak labels built, stage-A features extracted for 40,140 videos (84 min), baseline 1.0.6 run on 8,001; heads NOT trained: agent stopped by API weekly limit (resets 2026-12-13 4 PM ET); resume via SendMessage. Run dir procedure_classifier_retrain_20261209/train_v0/runs/20261212-1300-pvc2_jepa_v2. (4) Labelbox: audit50 project cmxkpjn4s3oxj07y82i632wzg pre-filled OK (Robert reviewed: many false-positive "wire in" calls from VasoVision stent; post-PCI calls unreliable because of them -> device/wire detection is the lever). phase-v1 pre-fill (prefill_phase_v1.py) hit a Labelbox internal server error partway; check how many rows got pre-labels before re-running. (5) NB3 API billing still 403 (outstanding balance); view-aware 25-class relabel queued script ready (nb3_arcade_pilot/chain25.sh, not running).
- 2026-12-13 ~9:30 PM ET **Labelbox procedure phase reconciled with audit50 + Nidal priorities** (Robert). The required `projection` question (same feature schema as audit50, cmxkpjmo307pf071sg4lc8wkp) was added to deepcoro-procedure-phase-v1 (cmxho3i9607co07093ijyh1lv, 2,815 rows). Both projects now share phase / main structure (coronary) / contrast / old stent / dominance / projection. Projection MAL pre-fill from C-arm angles (|primary|<15 AP, >=70 lateral; |secondary|<15 straight; matches parquet view_class 99.9%): 2,676/2,676 SUCCESS; 139 rows have no angle and are left blank. Script `labelbox_phase_v1/mal_projection.py`, mapping `prefill_projection_private.csv` (600). Progress: phase 30/2,815 labels, TIMI v2 0/942, reader study 18/400. Nidal (nidal_etudes@hotmail.com, Project lead on all 3) emailed in thread "Stage de recherche" with the new order: phase week of Dec 14, TIMI week of Dec 21, stenoses week of Dec 28, then OCT/IVUS (this replaces Robert's Dec 13 order of TIMI first). The TIMI v1 per-study video build (663) finished; v1 is superseded by v2.
- 2026-12-13 20:40 ET NB3 billing fixed (text + image calls 200 since ~20:18 ET). chain25.sh ping was broken (maxOutputTokens -> 400 forever); fixed. Robert: view in prompt (LAD/LCx cranial-caudal confusion). ARCADE has no view metadata -> arcade_views.py derives a coarse ORACLE view from ARCADE annotation (right / left cranial / left caudal / left unknown; test 100/79/103/18). test50 (same 50 ARCADE test images, 1 run): plain 25-class swap .503, shared-13 macro .359, 25-class macro .238; rules only .507/.373/.214; rules+view .241/.458/.289 (13-class prompt on same images ~.40). Rules alone do nothing; the view halves LAD/LCx swaps. n=50, no CI, oracle view = upper bound. tmux nb3_25 (chain25v.sh, log chain25v.log/run25.log) relabelling ARCADE train with view arm -> out25_view/train (1,996 calls, cap $105). Next: score train labels vs ARCADE train GT, package as arcade_nanobanana3_inference/v3, retrain MiT-B2 26c on 25-class labels.
- 2026-12-13 20:45 ET View classifier 2.0 (projection head + angles, still + video mode, JEPA v19.2, GPU 2, tmux pvc2_view) resumed by background agent from run 20261212-1300-pvc2_jepa_v2; also predicts ARCADE views -> nb3_arcade_pilot/arcade_views_pred.csv (non-oracle views). Labelbox phase-v1 has a projection question pre-filled from C-arm angles (labelbox_phase_v1/prefill_projection_private.csv; DEEPCORO_SEGMENT_V2 session).
- 2026-12-13 21:20 ET Interim 25-class view labels on 581 ARCADE train images vs ARCADE GT: shared-13 Dice .474 vs old 13-class .445 (+.029 [+.009,+.050]), swap .23; main segments .5-.67, rare branches (9a,12,12b,14,14a,14b,15,16b,16c) ~0 -> ignore those NB3 classes. ~2% calls fail with "input token count exceeds 131072" (model-side, intermittent) -> retried. Robert plan: view classifier on DeepCORO-CLIP (MHI DICOM views, train with repeated stills too) -> ARCADE inference -> validate view prompt with PREDICTED views -> if good, ~2,000 more (MHI key frames, real DICOM views) -> Labelbox for Nidal to correct masks + segments -> best seg model beating mitb2_26c ensemble (.637) / production (.583). Queued tmux seg25v (nb3_arcade_pilot/chain_seg25v.sh): retry, check25_train.py, train_seg25v.py x3 seeds cuda:2, eval_25v_ens.py.
- 2026-12-13 22:08 ET physiology_3vessel_v1 FINAL (validation, e2, pre-registered): NOT ADOPTED, no useful non-LAD signal (P1 LCx+RCA .561 [.439,.685], bar .65). LCx .486 (6 abn), RCA .647 (9), LM .722 (9), LAD own-head .713; harm gates all pass (LAD via v16 head 3V-CTL -.002). No test read. GPU 0 free of FFR work. FFR hill climb: no adopted model; open = new segmentation in DeepCoro crops (Robert asked 2026-12-13), Jimmy FAME per-vessel data (email on hold).
- 2026-12-13 10:16 PM ET **Crop coverage, MiT-B2 x3 (ARCADE+NB3, 26c) vs production frozen/v1, ARCADE val 200: verdict NO DeepCoro retrain** (rule pre-declared in `experiments/nb3_arcade_pilot/crop_coverage/crop_coverage.py` docstring before scoring; code `crop_coverage.py` predict/score, `figures.py`; `results.json`, `per_image_{val,test}_224.csv`, `figures/ex1-6`; GPU 0, ~5 min). Estimand = step3 `integrated_train.crop_agreement` (224 grid, `_tracked_boxes`) on all 18 groups; paired image bootstrap 2,000. **Reproduction:** `integrated_decoder_{arcade,mixed}_v1/val_metrics.json` crop recall/missing reproduced EXACTLY (diff 0); those numbers are the integrated token decoder (v16 crop lineage), NOT frozen/v1 (frozen/v1 own: dist_lad .848/.122 miss, dist_lcx .802/.116, pda .742/.203, PL .913/.036). Predictions match saved test preds (pixel agreement .99999 / .9999). **MiT-B2 − frozen/v1 recall (val):** mid_rca +.041 [+.015,+.074], prox_lcx +.053 [+.011,+.105], mid_lcx +.072 [+.027,+.127], dist_lcx +.049 [−.014,+.115], D1 +.080 [+.029,+.138], om2 +.328 [+.104,+.558], pda +.099 [+.035,+.169], dist_lad +.054 [+.012,+.108], D2 +.664, bx +.513; LOSSES om1 −.133 [−.258,−.015] (om1 pixels called om2 '12b'), lvp −.104 [−.188,−.022], dist_rca −.029 [−.084,+.024]; prox_rca −.005, LM +.001. Rule: 5 target groups CI>0 but 3 groups lose >.02 -> NO. Native crops.py geometry: same verdict. ARCADE test sensitivity (MiT-B2 was selected on val): broader gains (all RCA/LCx groups, D1, om2 CI>0) but PL −.029, lvp −.040 -> also NO. Next: fix circumflex-branch identity in NB3->ARCADE labels (OM->'12a'/'12b', no L-PL class -> ignore), retrain MiT-B2, rerun crop_coverage.py; draft FFR-retrain prereg (conditional) in the agent report (REPORT.md write was blocked for the subagent; needs writing by main session).
- 2026-12-13 22:18 ET Crop coverage (ARCADE val): MiT-B2 FAILS retrain rule (om1 -.133, lvp -.104, dist_rca -.029 vs gains LCx/D1/om2/PDA); cause OM mapped to cat 14 ('12'=bx). Fix v2 (OM->12a) retraining 3 seeds on GPU 0 (tmux mitb2v2, seg_train/run_v2.log), then crop_coverage_v2/. Report nb3_arcade_pilot/crop_coverage/REPORT.md.
- 2026-12-13 22:30 ET Robert: ONE Nano Banana run per image (not two). Stopped run 2 at 872/998 (r1 files kept on disk, used only for the run-agreement statistic, NOT for training). run25.py default train reps = (0,) (override: 3rd arg "0,1"). train_seg25v.py now uses r0 only (no two-run consensus / disagreement mask; unreliable classes still ignored). tmux seg25v relaunched (retry r0 failures, check, 3 seeds cuda:2, eval). Future MHI 25-class batch: one run per frame. Separate job (not mine, started 22:18 ET): tmux mitb2v2 = seg_train/run_v2.sh, MiT-B2 26c v2 (OM -> cat 15 '12a' fix), GPU 0 -> fair comparator for 25v once done.
- 2026-12-13 22:31 ET Robert: "might as well finish it" -> run 2 of the ARCADE train relabel being completed (126 calls, ~$6); train_seg25v.py back to two-run consensus (same recipe as mitb2_26c). Run 1 complete 998/998 after retries. New batches (MHI) stay one run per frame. tmux seg25v relaunched: finish r1 + retry -> check -> 3 seeds cuda:2 -> eval.
- 2026-12-13 23:30 ET Arm A (25-class view NB3 consensus, train_seg25v.py) seed 0: VAL macro .649, test .599, vessel .742 vs current best mitb2_26c singles VAL .666-.670 / test .617-.619 (v2 OM-fix .663-.668 / .617-.630) -> A WORSE (~-.02). Likely fewer usable NB3 pixels (25-class run agreement .50 vs .57; 13 weak classes incl dist LCx/D1 ignored). Stopped A seeds 1-2 (tmux seg25v killed) to free GPU 2 for arms B (names + vessel-presence) and C (vessel only), tmux seg25vv (chain_seg25vv.sh; winner by seed-0 VAL; if A wins, rerun its seeds by hand). Dataset v3 registered: NAS .../arcade_nanobanana3_inference/v3 (index sha 08e56107...), Notion page updated (Latest, v3.0). Inverse scores: NB3 covers .79 of ARCADE vessel, names .56 correctly.
- 2026-12-14 00:15 ET View classifier 2.0 done (agent; RUN=/media/data1/datasets/DeepCoro/procedure_classifier_retrain_20261209/train_v0/runs/20261212-1300-pvc2_jepa_v2). MHI TEST (3,979 videos/1,895 pts): CLIP 8av1xygm (3 seeds) 12-class .825 video / .802 still, left cran-vs-caud still .975, swaps 1.0%; JEPA v19.2 (2 seeds) .863 / .851, .994, 0.13% -> JEPA better. Training with repeated stills essential (CLIP video-only on stills .590, swaps 14%). No 1.0.6 baseline (no projection output). ARCADE preds: nb3_arcade_pilot/arcade_views_pred.csv (CLIP), RUN/view/arcade_views_pred_jepa.csv. Checkpoints RUN/checkpoints/view_{clip,jepa}; metrics RUN/view{,_clip}/metrics_test_view.json. Token caches: /volume/DeepCoro/experiments/procedure_cls_v2/cache/stageA (196 GB, local disk), RUN/features/clip_8av1xygm (31 GB). Running tmux pred50: NB3 test50 with PREDICTED views (CLIP, JEPA; prompt_for view+angles), one run each, ~$5.
- 2026-12-14 00:04 ET MiT-B2 v2 (OM->12a fix), 3 seeds ARCADE test macro .617/.630/.623. Crop coverage v2 (ARCADE val): gains CI>0 mid_rca, prox_lcx (.921->.990), mid_lcx, om1 (.775->.940, fixed), om2, D1 (.852->.923); PDA .742->.839; dist_rca .947->.945, posterolateral .913->.927. Only failure: lvp (left posterolateral) .736->.635 (NB3 has no LPL class). Rule FAILS on lvp alone -> no retrain without Robert's decision. crop_coverage_v2/results.json.
- 2026-12-14 00:20 ET Seg arms seed 0 (ARCADE VAL macro / test macro / test vessel): A NB3 v3 names .649/.599/.742; B names+vessel-presence .647/.610/.730; C NB3 vessel-only (names from ARCADE) .657/.622/.763 -> pre-registered winner C (still below current-best singles VAL .666-.670; test .617-.619; vessel .738-.744). C seeds 1-2 running (tmux seg25vv), then tmux evalC: eval_25vC_ens.py -> 3-seed C ensemble vs production frozen/v1, mitb2_26c ensemble, mitb2_26c_v2 (OM-fix) ensemble, paired bootstrap; out seg_train/mitb2_25vC_ensemble_vs_refs.json. Predicted-view NB3 test50 (one run each): swap CLIP .13 / JEPA .20 (plain .50, oracle .24); shared-13 Dice .42/.42 (plain .36, oracle .46); naming25 .49/.51 (plain .45, oracle .56). Pending Robert: MHI 2,300 key frames 25-class view batch (~$115, one run), and left/right line in predicted prompt (~$2.50).
- 2026-12-14 02:30 ET RESULT arm C (NB3 v3 vessel-only, names from ARCADE) 3-seed ensemble on ARCADE test: macro .633, vessel .706. vs mitb2_26c ensemble .637/.753: dmacro -.004 [-.018,+.009], dvessel -.047 [-.054,-.040]; vs 26c v2 OM-fix ensemble (NEW, first computed: .640/.750 = current best): dmacro -.007 [-.020,+.005]; vs production .583/.756: +.049 / -.050. C better prox LCx .777 vs .734, OM .459 vs .431; worse D2 .186 vs .336, D1. Seeds unstable on vessel (.763/.646/.668). -> NOT ADOPTED. 25-class view relabel improves labels (swaps .50 -> .13-.24) but not the trained model. Current best = mitb2_26c_v2 (OM-fix) ensemble .640; its preds cached seg_train/mitb2_26c_v2_ensemble_test_pred.npy. Notion dataset page updated with this table. Speed note: train_seg*.py decodes ~2,000 NB3 PNGs per seed (slow under server load; seed 2 took 40 min to load) -> cache decoded maps before more seeds.
- 2026-12-14 02:45 ET Code committed LOCALLY (not pushed): branch feat/ra-nb3-25class-view, commit 1474407, worktree /volume/wt/DeepCoro-nb3-25class (based on origin/main 1245d4a, upstream unset). 17 files under experiments/nb3_arcade_pilot (25-class/view scripts, scoring, package_v3, seg arms A/B/C, evals; segments.py included as dependency). Push + draft PR need Robert's OK.
- 2026-12-14 06:23 ET STARTED (Robert: "regenerate the MHI frames and train of it with the fixed prompt") tmux mhi25, chain_mhi25.sh, log experiments/nb3_arcade_pilot/chain_mhi25.log.
  Labels: run25_mhi.py, NB3 v3 25-class + DICOM view/angles prompt, ONE run, 2,093 keep==True MHI key frames -> /media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v2/nb3_25view (v1 untouched). Cap $110 + $10 retry. 5-frame smoke test OK (5/5 images, labels follow view).
  PRE-REGISTERED training (seg_train/train_seg26_mhi.py): base = current best recipe (train_seg26_v2: ARCADE GT + v1 13-class NB3 fill, OM fix) + MHI frames, 30 epochs. Arm N: MHI v3 names except ARCADE-train-Dice<.20 classes -> vessel-presence; arm V: MHI vessel-presence only; black -> background (single run, so no consensus).
  Seed 0 of N (cuda:0) and V (cuda:2) -> higher ARCADE VAL wins -> seeds 1-2 -> eval_25vC_ens.py vs mitb2_26c_v2 ensemble (.640). Adopt only if delta macro CI > 0. Reference: earlier merged_mhi (v1 13-class 2-run MHI labels, 1 seed) VAL .642 / test .574, below ARCADE+v1 .667/.604.
- 2026-12-14 09:07 ET STOPPED mhi25 (arm N seed 0 mid-run, V not started): Robert flagged right-coronary frames labelled as left tree (AP Cranial +1,+19 example). Next: side (view classifier side head) + dominance (curated_v17 dominance_target) in prompt, re-annotate side-conflicting frames, then rerun N/V.

### MHI side/dominance re-annotation (2026-12-14 10:25 ET)
- side_conflicts.py (decoder fixed: unique colours, 12 s for 2,093 frames) -> v2/side_conflicts.csv. 287/773 right-injection frames >50% labelled as left tree; 689 frames >5% wrong side or impossible for dominance. Left frames carry ~3% scattered 1/3/4 colours in nearly all frames (thin branches drawn in PDA dark red).
- Example sheet: v2/review/mhi25_conflicts_seed0.png (gallery_conflicts.py).
- Running: tmux mhi25side -> run25_mhi_side.py 40 run 0.05 (689 frames, ~$35, cap $40) + retry, then side_conflicts.py nb3_25side side_conflicts_side.csv. Log run25_mhi_side.log. Output v2/nb3_25side/.

### Update 2026-12-14 10:38 ET: Robert reviewed the conflict sheet
- Rows 1-4 (right injections labelled as left tree) bad; rows 9-12 (dominance-flagged) look correct -> dominance NOT used for selection or prompt restriction.
  Relabel restarted side-only: tmux mhi25side, run25_mhi_side.py 25 run 0.05 -> 366 frames with wrong_side_frac > 5% (prompt_side(side, "unknown", view, angles)); the 46 files from the first dominance-restricted start moved to v2/nb3_25side_dompartial_20261214/ (not used).
- Robert: segmentation model should be VIEW AWARE + CORONARY AWARE -> seg_train/train_seg26_cond.py: v2 recipe + FiLM(view class, angles) on deepest encoder map and decoder output + hard side logit mask; other-side labels -> vessel-only.
  Running tmux segcond: arcade seeds 0 (cuda:0, then seed 2) and 1 (cuda:2); logs seg_train/mitb2_cond_arcade_seed*.log. Pre-registered: 3-seed ensemble vs mitb2_26c_v2 ensemble (.640), paired bootstrap, adopt only if CI > 0. Next: mhiN data arm after the side relabel finishes.
- 10:39 ET Robert: rows 5-8 (left frames with a few RCA names) -> not relabelled, silenced by post-processing (clean_mhi_side.py -> v2/labels_side_clean_v1/, 255 = other-side pixel). Prompt must state SIDE | DOMINANCE | VIEW: segments25.prompt_side now starts with that header (segment list restricted by side only). Relabel restarted: 295 right-injection frames with >5% left labels (tmux mhi25side, cap $20); the 151 outputs from the header-less prompt moved to v2/nb3_25side_nodomheader_20261214/ (unused). Chain then runs side_conflicts on nb3_25side and clean_mhi_side.py.
- 11:12 ET Side relabel DONE: 295/295 right frames (one run + retry). Re-check (side_conflicts_side.csv): 0/295 mostly left-labelled (was 295/295 >50%); median residual 4% (edge/branch colours, silenced). labels_side_clean_v1/ written: 1,289 left + 773 right frames (295 from nb3_25side). Sheet: v2/review/mhi25_sidefix_seed0.png (gallery_side_fix.py). train_seg26_cond.py cleanup step rewritten per image (large numpy temporaries extremely slow on this host; first launch hung 25 min); segcond relaunched.
- 11:37 ET segcond crashed at VAL (arcade_views_pred.csv has no val split). New arcade_view_all.py: JEPA view classifier on ARCADE train/val/test -> nb3_arcade_pilot/arcade_views_pred_jepa_all.csv (side = GT tree 1,500/1,500). train_seg26_cond.py now takes side/view/angles from it for all splits (deployment-like). Relaunched tmux segcond (seed0 then 2 on cuda:0, seed1 cuda:2).
- 12:31 ET Robert: impossible-for-dominance segment = probably missed continuation of the neighbouring vessel (e.g. dLCx/OM1) -> clean_mhi_dom.py: labels_side_clean_v1 -> v2/labels_side_dom_v2/ (+ .csv): each impossible component renamed to the most frequent allowed segment within 3 px, else 255. 1,193/2,062 frames touched; 597,616 px renamed, 8,228 silenced; 83% of renames are 14 PL (255,0,0) -> 9 D1 (128,0,0), possibly a colour near-miss. Sheet v2/review/mhi25_domfix_seed0.png (gallery_dom_fix.py). Robert: before/after review by Fable 5.2 (high) BEFORE launching anything -> review agent running; no NB3 calls or MHI training launched until it reports. ARCADE-only segcond training continues.
- 12:59 ET Fable 5.2 (high) review of labels_side_dom_v2: NO-GO. (a) SYNTAX Table 1: 14/14a/14b exist in right dominance (weight .5); only 15 n.a. in right, 4/16-16c n.a. in left -> segments25.allowed_cats fixed. (b) renames followed an anti-aliasing halo (bright colour rim decodes to its half-intensity sibling: 14 PL->D1, 15->9a, mRCA->pRCA), not anatomy. Also: dominance record looks wrong in 2/4 right-injection left-dominant rows. labels_side_dom_v2 NOT to be used.
  New clean_mhi_v2.py -> v2/labels_clean_v2/ (+csv): halo fix at decode (rim -> nearest core label), side -> 255, truly impossible dominance -> 255 (no renaming). Halo relabel 401,612 px; side-silenced 601,872; dominance-silenced 43,830 (105 frames). Sheet v2/review/mhi25_cleanv2_seed0.png (same 12 frames). Second Fable review running; MHI training waits for it.
  ARCADE-only segcond: epoch 20 VAL .632 (s0) / .593 (s1) vs baseline .605-.615 at epoch 20; baseline best VAL .663/.668/.668.
- 13:45 ET Fable review #2 of labels_clean_v2: go-with-changes; halo fix removed only 13-26% of rims (decode dead zone ~185-195 breaks core test) and 8-14% of painted vessel px were background. Recommended ridge decode -> clean_mhi_v3.py (stats|write FLOOR) -> v2/labels_clean_v3/ (+csv), floor 64. All-frame gates PASS: D1 rim of 14 PL 0.36% (<1), pRCA rim of mRCA 1.49% (<2), painted unlabelled 2.51% (<~3); side-silenced left 0.12% / right 1.15%; dominance-silenced 76,730 px / 100 frames; components/frame median 2. Sheet v2/review/mhi25_cleanv3_seed0.png (gallery_clean_v3.py). Review #3 (final go/no-go) running. train_seg26_cond.py mhiN now reads labels_clean_v3 (255 -> vessel-only) - NOT launched until review #3.
  Note: segcond ARCADE runs unaffected by the allowed_cats fix (they use dominance "unknown" -> same sets).
- 14:02 ET Fable review #3: GO for labels_clean_v3 after 14b fix (white within 90 captured pale OM2/dLCx/OM1 blends). Gates confirmed independently; no junction creep (0.16-0.18% interior px), no lost faint strokes, no text labelled. clean_mhi_v4.py (white only within 60) -> v2/labels_clean_v4/ (+csv): gates unchanged, 14b px 70,099 (v2 16,055; v3 138,923; all remaining 14b ridges are within 60 of white). Open (non-blocking): near-tie thin red strokes 14 PL vs D1; catheter painted as LM/pRCA (NB3 error); hand-checked subset suggested.
  segcond ARCADE results: seed0 VAL .659 test .615 vessel .727; seed1 VAL .664 test .623 vessel .740 (baseline v2 seeds test .617/.630/.623). seed2 running cuda:0.
  LAUNCHED tmux segcondmhi: train_seg26_cond.py 0 cuda:2 mhiN (ARCADE + 2,062 MHI labels_clean_v4, 30 epochs), log seg_train/mitb2_cond_mhiN_seed0.log.
- 14:39 ET DEVIATION: segcond ARCADE seed 2 diverged (VAL .115 at ep5 -> .00 at ep8, loss rising; seeds 0/1 ~.43 at ep10). Killed; log kept as mitb2_cond_arcade_seed2_DIVERGED.log. Replacement seed 3, identical recipe (tmux segcond, cuda:0). Ensemble = seeds 0,1,3; the divergence is reported with the result (1 of 4 runs unstable). MHI arm: label mapping rewritten per image (np.isin on 2,062x512x512 hung 30 min), relaunched tmux segcondmhi cuda:2 (killed by accident: `tmux kill-session -t segcond` prefix-matched it; relaunched as tmux mhicond).
- 15:31 ET ROOT CAUSE of all the "numpy hangs" today (76 s/frame decode, 25-30 min stalls in isin/concatenate): host THP=always/defrag=madvise + numpy madvise(MADV_HUGEPAGE) on large arrays -> direct compaction stalls (3 GB np.ones: 544 s; same with prctl(PR_SET_THP_DISABLE): 1.6 s). Fix per process: ctypes.CDLL(None).prctl(41,1,0,0,0) at the top of train_seg26_cond.py. System THP setting NOT changed (shared host; tell Robert/Jacques). MHI arm relaunched (tmux mhicond, cuda:2). ARCADE seed 3 continues (started before the fix; affects speed only).
- 15:53 ET mhiN seed0 (view+side conditioned, ARCADE + 2,062 MHI labels_clean_v4): best VAL .673 (ep21), TEST .632, vessel .738 (best single model so far; v2 baseline seeds .617/.630/.623). Launched mhiN seeds 1 (tmux mhicond1, cuda:2) and 2 (tmux mhicond2, cuda:0 after ARCADE seed 3 ends). Then ensembles (mhiN 0-2; arcade 0,1,3) vs v2 ensemble .640, paired bootstrap.
- 16:01 ET ARCADE-only view+side conditioned ensemble (seeds 0,1,3; seed 2 diverged) TEST macro .6452 vessel .749 vs v2 OM-fix ensemble (.6399/.7502): delta macro +.005 [-.004, +.015], vessel -.001 [-.005, +.003] -> NOT adopted (CI includes 0). vs production frozen: +.062 [+.047, +.079]. eval_cond_ens.py (smoke test reproduced mhiN seed0 .6315 exactly). Result seg_train/mitb2_cond_arcade_s013_ensemble_vs_refs.json. Waiting: mhiN seeds 1, 2.
- 16:22 ET RESULT (pre-registered rule met): view+side conditioned U-Net + MHI NB3 labels_clean_v4 (mhiN), 3-seed ensemble ARCADE TEST macro .6612 vessel .7537 vs v2 OM-fix ensemble .6399/.7502: delta macro +.021 [+.011, +.032], vessel +.004 [-.001, +.008] -> ADOPTED as new research best (not deployed; release needs model-publishing). vs production frozen: +.078 [+.063, +.094], vessel -.002 [-.013, +.010]. Seeds: VAL .673/.676/.680, TEST .632/.638/.643. Gains in branches: OM .506 vs .431, D2 .404 vs .336, D1 .478 vs .436, PDA .648 vs .613, pLAD .731 vs .706; RCA slightly lower (pRCA .779 vs .783, mRCA .761 vs .773, dRCA .744 vs .754).
  Caveats: (1) no unconditioned+MHI-v4 arm, so MHI labels vs conditioning not separated (ARCADE-only conditioned was +.005 n.s.); (2) ARCADE TEST now read for several arms today; (3) 1/4 ARCADE-only conditioned seeds diverged (none of 3 mhiN seeds). Files: seg_train/mitb2_cond_mhiN_seed{0,1,2}/best.pt, mitb2_cond_mhiN_s012_ensemble_{test_pred.npy,vs_refs.json}.
  Next: register MHI labels v4 in Notion Original Datasets (heartwise-dataset-update), commit new scripts to feat/ra-nb3-25class-view, optional unconditioned+MHI-v4 control arm.
- 2026-12-14 17:43 ET MHI NB3 labels registered in Notion Original Datasets: https://app.notion.com/p/4360855e87b681f39a47e1ad1a025e7a (v2 labels_clean_v4, 2,062 frames, Private; model mitb2_cond_mhiN section). README.md + v2/labels_clean_v4.SHA256SUMS written in mhi_keyframes_nb3. ARCADE NB3 page got a dated pointer. NOTE: mhiN training set 13/25 MHI classes (D1, 9a, 10a, 12, OM1, dLCx, PL, 14a, 15, 16b, 16c, OM2, 14b) -> vessel-only by the ARCADE-NB3 Dice<.20 rule = 32% of MHI vessel px lost their name; candidate next arm: all-names MHI. Chart: experiments/nb3_arcade_pilot/review/cond_mhiN_train_val_composition.png (fig_cond_trainset.py).
- 2026-12-14 18:39 ET v4 seg model bundle copied to NAS: /media/data1/models/DeepCoro_Segmentation/v4_mitb2_cond_mhiN_20261214 (weights seed0-2, results, figures incl. lineage + perf by segment/view, figures_mhi 750, code snapshot, README, SHA256SUMS verified). Originals kept in experiments/nb3_arcade_pilot. Notion MHI dataset page updated.
- 2026-12-14 7:03 PM ET **Crop coverage v4 (conditioned seg v4_mitb2_cond_mhiN vs production frozen/v1, same pre-declared rule): FAIL on ARCADE val (primary) -> no DeepCoro retrain under the rule; the only blocker is dist_rca.** Val: 5 target segments with CI > 0 (prox_lcx +.068, mid_lcx +.079, om1 +.148, om2 +.333, D1 +.097); dist_rca -.027 [-.084, +.024] (n 66) breaks the -.02 point-estimate gate. It comes from 2 images with no dist_rca box (val ids 159, 21; JEPA side/view correct); without them +.002. lvp FIXED: .736 -> .776 (+.040 [-.011, +.099]; v2 was .635), test .535 -> .639 (+.104 [+.027, +.190]). ARCADE test (secondary): all 9 targets CI > 0, no losses -> would PASS. Native crops.py geometry: same val verdict. Reproduced: v4 test macro Dice .6612 (README .661), pixel-identical to saved preds; v2 table recomputed exactly. Evaluation only (GPU 0 about 1 min). Files: experiments/nb3_arcade_pilot/crop_coverage_v4/{REPORT.md,results.json,crop_coverage.py}. Decision for Robert: keep the rule (no retrain) or review images 159 / 21 first.
- 2026-12-14 19:10 ET v4 crop coverage dist_rca failure = crop-builder artifact: integrated_model._tracked_boxes line 197 drops long straight components (catheter filter); v4 draws the full straight distal RCA in val 159/21. Sensitivity with the filter disabled for ALL models (crop_coverage_v4_nofilter/): primary 224 verdict PASS (5 targets CI>0, no loss >.02; dist_rca .977->.965, -.012); native-geometry still flags dist_rca. Awaiting Robert: launch FFR retrain with v4 teacher.
- 2026-12-14 7:50 PM ET **v4-teacher FFR retrain prep (step3/v4teacher_prep/; nothing launched, pushed or deployed) -> gate FAIL, arms BLOCKED.** GPU 0 was taken at ~7:19 PM ET by a foreign job (kev.train Qwen 4B, ~21 GB), so all prep GPU work ran on GPU 2 (~0.35 GPU-h, 7:22-7:44 PM ET; tmux v4t_prep / v4t_inmodel, both finished). Rules pre-declared in PREDECLARATION.md (7:20 / 7:35 PM ET) before any number.
  - Step 1 patched catheter filter (src/integrated_model.py copy): a straight component is dropped only if not part of the coronary-labelled tree (its connected all-coronary-class structure is isolated or itself a line); labels=None = original (unit tests logs/test_patched_filter.json, 200/200 identical).
  - Step 2 cache integrated_mixed_cache_v4teacher = mixed_v1's exact samples (ARCADE 1,000+200 + MHI pilot 868 studies x 3 frames = 2,604; NOT 16 raw_clip_indices / 2,000-study set as the draft said - that set is VSeg clips_train_v1, never used by mixed_v1), v4 soft targets (view/angles from 2017-2025 VIDEO_LEVEL parquet, side from main_structure_name; 0 fallbacks), tokens/images copied from v1.
  - Step 3 integrated_decoder_mixed_v2 (mixed_v1 recipe, epoch 12; distal Dice .4587 vs .4484); mixed_v1 rerun reproduces mixed_v1 (crop deltas <= .002).
  - Step 4 gate (ARCADE val, patched filter, mixed_v2 vs mixed_v1): wins prox_lcx +.025, om1 +.083, D1 +.024 (CI > 0); **pda -.037 [-.092, +.009] -> FAIL** (3 images with no pda box: val ids 4, 13, 99; without the worst -.020). Original filter would pass. v4 teacher vs frozen/v1 with the patched filter PASSES (dist_rca blocker gone). In-model check (NEW warm start vs v16 e2 through v16's encoder) also fails: prox_lcx +.051, D1 +.034 but mid_rca -.032 [-.065, -.007], om2 / bx down. gate/gate_table.md, gate/inmodel_table.md.
  - Step 5 prereg.md (physiology_crops_v4teacher_v1, status BLOCKED): NEW = v16 e2 + mixed_v2 body + v4 retention cache, CTL = v16 e2, both on patched src, seed 16, plan sha = v16's e09703f9; co-primaries P1 LAD (v16 .754) / P2 LCx+RCA (v16 .592), 2,000 patient bootstraps seed 0; G1-G7; CPU smoke PASS (smoke/smoke_cpu.json), scorer smoke reproduces v16 .754. Chain prep/chain_arms.sh refuses while the gate fails. ~25 GPU-h if ever run. Decision for Robert: keep the gate (no retrain) or overrule it in writing.
- 2026-12-14 9:37 PM ET Labelbox progress: phase 99/2,815 (Istok 99, +68 since 12:37 PM), TIMI v2 0/942, reader study 18/400; Nidal 0 everywhere (her first every-2-day reminder, cron 8571a853, runs Dec 15 ~5:30 PM ET).
- 2026-12-14 23:29 ET v21 hill-climb GOAL.md + PLAN.md (start v19.2 = PACS-AI 2.2.0; lever = v4 seg teacher for the JEPA mask decoder, then mask geometry for FFR/stenosis; targets stenosis bin+cont, FFR/iFR bin+cont, CTO, calcification) committed locally: worktree /volume/wt/DeepCoro-jepa-v21 branch feat/ra-jepa-v21-seg-hillclimb, experiments/jepa_v21_seg/. Nothing launched or pushed. Open for Robert: v4-teacher crop gate (PDA/mid RCA), score weights, continuous FFR as release target.
- 2026-12-14 23:33 ET Robert decisions for v21 plan (branch feat/ra-jepa-v21-seg-hillclimb, commit 535f633): fix PDA/mid RCA crop gate (keep gate), equal weights, FFR and iFR binary+continuous release targets, ALL 2025 (6,426 studies, 2025-2025 parquets) to train/val by patient; temporal_test_2025_v1 to be retired as test; lock temporal_test_2026_v1 when 2026 videos arrive. WARNING: Split column on 2025 rows of the 2017-2025 merged parquet ignores the lock; do not use it. Nothing launched; temporal_test_2025_v1 LOCK files not yet edited.
- 2026-12-14 23:54 ET v21 step 1 DONE (score_v21.py reproduces all released v16/v19.2 test numbers; new: continuous FFR r ~0 (v16 .04, v19 -.03, n 76), iFR r .47/.42). Step 6 PASS: F1 soft-fallback crops (mixed_v2 decoder, segment prob >= .15 when argmax < 20 px) pass the unchanged v4teacher gate (cached) and in-model through v19 e2 (PDA +.008, mid RCA -.010; wins prox LCx/OM2/D1/D2); ARCADE test descriptive agrees. Files worktree /volume/wt/DeepCoro-jepa-v21 experiments/jepa_v21_seg/diag/STEP6_RESULT.md. Running: tmux v21scoreval (val baselines), v21crops (GPU0, 1,000 val studies crop diagnostic); background agent building cohorts/curated_v21.
- 2026-12-15 00:00 ET v21 prereg APPROVED by Robert ("Gooo"); GO file step3/v21_prep/GO (prereg sha a6b58a95...). Launcher step3/v21_prep/launch_v21.sh ARM DEVICE (NEW/CTL/DESC; refuses without cohort curated_v21 + canonical, needs 22 GB free). NEW warm start step3/v21_prep/warmstart/v19e2_decoder_mixed_v2.pt (sha d1cb0304...). Waiting for: curated_v21 (background agent), GPU 0 (diag_crops) and GPU 2 (S2 screen). Then smoke + launch NEW and CTL, DESC after.
- 2026-12-15 00:16 ET v21 step 3 cohort BUILT (not trained): /volume/DeepCoro/experiments/cohorts/curated_v21/ = curated_v16 rows unchanged + 2025 by patient (Robert 2026-12-15). Train 39,371 rows (2025: 4,139 studies / 3,822 patients + 213 ::pressure + 536 ::lesion, no ::post); val = curated_v16 val unchanged (4,647); 2025 val-split 766 studies / 708 patients HELD OUT in val_2025_heldout_studies.parquet because all 2025 videos are EchoJEPA-SSL-exposed and the canonical policy forbids SSL-exposed val (needs Robert's OK + canonical_v3 to use them). Excluded: 134 returning-test, 5 reserved-ledger, 1 identity, 1,381 no curated video. canonical_v2.parquet (canonical_v1 + 2025, validates with load_canonical_cohort; frozen_rows CPU dry run keeps all 4,888 2025 train rows) sha c868a56c...d3435; train_studies c12b41ad...436ec; val_studies eb6faea3...bb09027 (= v16); checks.json all pass except inherited 2017-2024 val single-class cells (2018 iFR 9/0, 2023 FFR 2/0); temporal_test_2025_v1 bags reproduced 4,110/4,110 and RETIRED_20261215.md added. Train with side_source=curated_v21/side_lookup_v21.parquet. Notion: https://app.notion.com/p/4370855e87b68140a203cabbaf2ddbc6
- 2026-12-15 00:23 ET v21 NEW TRAINING on cuda:0, tmux v21new, run dir /volume/DeepCoro/experiments/step3/integrated_v21_NEW_run1 (W&B mhi_ai/deepcoro-segmentation 336b4755; launcher-spawned worker died silently, restarted same config with --resume auto in tmux). CTL queued: tmux v21ctl_wait launches launch_v21.sh CTL cuda:2 when the S2 screen ends. DESC waits for the next free GPU. curated_v21 built by subagent (canonical_v2 sha c868a56c...; 2025 val patients held out because SSL-exposed, see curated_v21/manifest.json). Step 5 crop coverage (300 val studies, stopped to free GPU 0): jepa_v21_seg/diag/STEP5_crops.md.
- 00:36 ET v21 NEW OOM'd at study 125 (manual restart lacked launcher env: expandable_segments); restarted from resume_state_0 via step3/v21_prep/run_worker.sh in tmux v21new. CTL fallback uses the same wrapper.
- 03:02 ET S2 screen scored (jepa_v21_seg/results/screen_s2_val.md): v19.2 + new masks without retraining = no change (all paired CIs include 0; iFR r -.039 [-.085,+.010], occluded AUPRC -.015 [-.032,+.002]). CTL launched on cuda:2, tmux v21ctl (duplicate-guard bug fixed: it matched the wait script itself).
- 07:05 ET cleanup: NEW stale failure.json archived as failure_20261215_0036ET_oom_fixed.json (trainer never reads it). Watchdog tmux v21watch (step3/v21_prep/watchdog_v21.sh, log v21_prep/watchdog.log): restarts a dead NEW/CTL/DESC worker from its resume state with run_worker.sh (max 3, then STOPPED_NEEDS_HUMAN), launches DESC on first GPU with >=22 GB free. DESC launched 07:03 ET on cuda:2 next to CTL (W&B 58b77a14). Leftover tmux sessions v21crops, v21s2, v21ctl_wait already gone.
- 2026-12-15 09:24 ET v21 no-2025 (DESC) first worker (PID 2001739, started 07:03 ET by launch_v21.sh) died before writing any output (no traceback, no W&B run; a normal start writes within ~20 s). Most likely a kernel OOM kill: host swap full, container memory.events oom_kill=4 (kills are not timestamped, kernel log not readable here). Same pattern as NEW's first worker (PID 1668191). The 07:05 "alive" report was wrong: pgrep matched my own check command. Watchdog restarted it 07:18 ET (PID 2009838), one copy running. Watchdog now logs the container OOM-kill counter every 5 min and on each restart (old version kept as v21_prep/watchdog_v21_prev.sh; tmux v21watch restarted).
- 2026-12-15 09:33 ET v21 control epoch-0 full val scored (results/val_CTL_e0.json, figure v21_status_e0.png): all CIs include 0 except stenosis % r -.006 [-.009,-.002]. NEW e0 val 3300/4647, CTL in epoch 1 training, DESC epoch 0 study 1900.
- 2026-12-15 10:22 ET v21 NEW e0 full val scored with CTL e0 (results/val_e0.json, v21_status_e0.png): NEW vs v19.2 stenosis AUROC -.002 [-.004,+.001], r -.005 [-.009,-.000], calcif micro AUPRC +.011 [+.001,+.021], occluded AUROC +.004 [+.000,+.008]; FFR/iFR/CTO CIs include 0. Interim only; selection after epoch 3.
- 2026-12-15 12:07 ET Robert: always report distal vessels, D1/D2, OM1/OM2, PDA, LVP per segment. score_v21.py now emits seg_auroc_/seg_r_ with CIs; figure results/v21_segments_e0.png. Epoch-0 NEW vs v19.2: distal RCA r -.025 [-.043,-.007], PDA AUROC -.011 [-.023,-.000]; CTL: OM2 r -.024 [-.039,-.008], PDA r -.017 [-.031,-.004]. Robert proposed restarting from the original EchoJEPA (v1); asked whether he means the v1 bundle or the plain encoder; plan: pre-register v22 rebuild tonight, launch after OK when GPUs free.
- 2026-12-15 13:28 ET v21 (other session, +2025 data) epoch-0 interim FFR (val, LAD head): LAD pooled .764 (v16 .754, v17 .794), iFR .776; LCx .443 (6 abn), RCA .671 (9), LCx+RCA .576, LM .579. Progressing (epoch 1 val).
- 2026-12-15 16:50 ET heartwise-figures skill (style from DeepECG-SL/SSL, DeepCORO-CLIP, CathAI) written at ~/.claude/skills/heartwise-figures and published to Notion HeartWise AI Skills (Robert OK): https://app.notion.com/p/4370855e87b6816ca240ed59ec09d8b5
- 2026-12-15 17:18 ET Robert: always validate separately on Stanford FAME 3 FFR (overrides goal.md 'only after LAD .75'). Prereg amended (descriptive only). Local = 50 error-enriched cases; full ~680 needs Jimmy.
- 2026-12-15 17:27 ET Robert: v22 = restart from plain EchoJEPA (ej_ft_ep15 encoder) with new heads. Lineage tree page: https://app.notion.com/p/4370855e87b6815793e5f47bac25cc54 (under DeepCORO Home / Multiview research and plan). Next: check ej_ft_ep15 training config + patient overlap, write v22 prereg for approval.
- 2026-12-15 17:49 ET: headline metric card (14 numbers) for every lineage version v3..v21 on validation; on Notion lineage page with graph; results/lineage_card.*
- 2026-12-15 9:37 PM ET (Labelbox check): Nidal started phase v1 — 157 labels tonight (phase total 256/2815: Nidal 157, Istok 99). TIMI v2 0/942; reader study 18/400 unchanged. Nidal replied 6:48 PM ET: late start due to laptop battery; on call Dec 24–26 and on vacation the last week of December (conflicts with the stenosis week of Dec 28), plans to push hard before then. Plan change needs Robert's decision.
- 2026-12-16 00:39 ET: NEW final (epoch_02) scored on val: flat/worse vs v19.2 (distal r .494, FFR r .412); DESC e1 scored; CTL final val running (~02:00 ET)
- 2026-12-16 00:58 ET v21 epoch 2 (final; other session's run, +2025 data) FFR on val via LAD head: LAD pooled .756 (v16 .754, +.001 [-.019,+.022]; v17 .794), iFR .768; LCx .486 (6 abn), RCA .685 (9), LCx+RCA .596 (+.004), LM .619. No FFR gain from the 2025 pressure data. FFR hill climb: no adopted model.
- 2026-12-16 01:23 ET: NEW done (EXIT 0); CTL final val 3900/4647; selection chain b349d13qb (score all epochs -> select_v21.py -> results/selection_evidence_v21.json)
- 2026-12-16 02:05 ET: SELECTION (prereg §3): NEW_e0 (score -0.274, sha ad70a2d4e709), CTL_e1 (+0.172, sha 3c9bb17ad997); all 6 epochs pass gate; evidence results/selection_evidence_v21.json. Test NOT read; awaiting Robert.
- 2026-12-16 02:07 ET: ej_ft_ep15 exposure check: 0/4700 val, 0/4642 test (supervised, ancestor, SSL). v22 prereg DRAFT at experiments/jepa_v22_rebuild/prereg_v22.md awaiting Robert (2 open questions). v21 test read awaiting Robert.
- 2026-12-16 02:23 ET: CTL final added to card (worse than CTL epoch 2: stenosis AUROC .862, calcif macro .854); DESC last epoch 2275/4000; Stanford FAME v21 inference running (tmux v21fame2)
- 2026-12-16 02:35 ET: Stanford FAME 3 (50, descriptive): FFR r v16.1 .19, v19.2 .09, CTL_e1 .27, NEW_e0 .23 (all CIs include 0); abs err .10-.11. Code copy parity 0.0. Files step3/v21_stanford_fame.
- 2026-12-16 02:39 ET: v21 test entrypoint fixed (crop settings from run_config) + 20-study val equivalence 0.0 for NEW_e0 and CTL_e1. Test not read; awaiting Robert.
- 2026-12-16 02:51 ET: v21 TEST READ running (pre-registered; Robert informed of selection first): tmux v21test_NEW, v21test_CTL (predict, cuda:0), v21les (lesions NEW then CTL). First 8 GiB attempt OOM'd, kept as *_aborted_8gib. Waiter bfyvuanm5. ETA predict ~07:00 ET, lesions ~11:00 ET.
- 2026-12-16 05:34 ET: v21 without-2025 final epoch scored (validation, descriptive): stenosis r .531 vs .537 (CI below 0), distal r .506, FFR AUROC .725, iFR ICC +.049. All three v21 runs now fully scored. Card, hw_descfinal figure, Notion updated. Test read ongoing (predict NEW ~2,200, CTL ~2,700 of 3,321; lesions NEW 2,000).
- 2026-12-16 06:46 ET: v21 test: NEW/CTL predictions complete (3,321 each). DESC locked (epoch 2, sha abcc63e65ca2) and launched on cuda:2 (predict PID 3624007, tmux v21lesDESC). CTL lesions in tmux v21les. Waiters bdiremlo5 (NEW/CTL lesions), bq1g1gb32 (DESC). Pending: 2025 held-out descriptive row.
- 2026-12-16 09:37 ET: v21 TEST READ DONE (once): none of NEW (e1), CTL (e2), DESC (final) meets prereg section 4. NEW FFR AUROC -.048 [-.093,-.002]; stenosis AUROC unchanged; control val FFR r gain did not replicate. v19.2 stays. results/TEST_READ_RESULT.md. Open: 2025 held-out row; v22 needs Robert's approval (labels-only? 10 vs 6 epochs).
- 2026-12-16 09:59 ET: 2025 held-out row running: tmux heldout_v19, heldout_NEW (cuda:2), heldout_CTL_DESC (cuda:2, sequential; first GPU0 attempt OOM, GPU0 shared with another job). Out: step3/v21_heldout2025/out_*. Waiter brwuqbeah. Then score_heldout2025.py.

### 2026-12-17 10:55 ET — v23 drafted (direction approved by Robert "Yes ok"; launch NOT approved yet)
- Plan: worktree experiments/jepa_v23_fullpass/prereg_v23.md (commit 07cb8ed). v23 = v22 epoch_09.pt continued on curated_v21 train
  (39,034 studies, already incl. 4,139 from 2025) for 9 x 13,000 visits (~3 passes), warm-up 200 then cosine to 10%, seed 23; same
  selection/futility/release rules. ~6.7 days on GPU 2 after v22 ends (~Dec 19 -> ~Dec 26). Does not launch if v22 hits futility.
- Correction (my chat message 10:40 ET was wrong): 2025 data is already in training (Robert 2026-12-15, temporal_test_2025_v1 retired);
  there is no extra 2025 pool. "50k" = 52,053 studies with reports 2017-2025; 39,034 trainable after curation.
- Prep in /volume/DeepCoro/experiments/step3/v23_prep: src (v22 src + cosine_floor), v23_overrides.json, launch_v23.sh (refuses
  without GO, while v22 runs, or if epoch_09.pt sha256 not recorded in init_v23.sha256). Smoke test pending (needs GPU 2).

### 2026-12-17 09:55 ET — v22 epoch 3 scored (last non-candidate)
- Stenosis AUROC .847 (-.019), r .478 (-.059), distal r .442 (-.065), CTO .836 (+.003, level), calcif .849 (-.015), thrombus .874 (-.033), occlusion .933 (-.010), FFR AUROC .660 / r .329 (recovered; output SD .042), iFR AUROC .761 (-.014) / r .450. Score z -3.14 (e2 -4.58, e1 -6.07). Gate FAIL.
- Distal/branch AUROC: dist LAD .834, dist LCx .821, dist RCA .910, D1 .797, D2 .729, OM1 .826, OM2 .816, PDA .825, PL .806, LVP .696.
- W&B loss comparison vs v21 arms: results/wandb_loss_v22_vs_v21.png (v22 epoch loss 1.92 -> 1.77 -> ~1.70, v21 flat ~1.70). All four W&B runs share the stale display name integrated_multilayer_v2_3x3000_raw_canonical; v22 = bb854387 (not renamed; shared project).
- Next: epoch 4 (first candidate) ~17:30 ET Dec 17.

### 2026-12-17 02:25 ET — v22 epoch 2 scored (not a candidate)
- Better than epoch 1 on most targets, still below v19.2: stenosis AUROC .844 (-.022), r .455 (-.082), distal r .428 (-.079), CTO .804 (-.029), calcif .849 (-.015), thrombus .869 (-.039), occlusion .931 (-.012), iFR AUROC .738 (-.036). Score z -4.58 (epoch 1: -6.07). Gate FAIL.
- FFR regressed: AUROC .633, r -.099 [-.34, .10] (n=75). Diagnosis: continuous FFR output nearly constant (SD .008 vs .060 v19.2; epoch 1 .018) -> r is noise. Watch in epochs 3-5; no mid-run change (prereg).
- Distal/branch AUROC: dist LAD .820, dist LCx .825, dist RCA .907, D1 .792, D2 .705, OM1 .811, OM2 .816, PDA .824, PL .828, LVP .742.
- Every-epoch all-models table: results/epochs_all_models.md + Notion 4390855e-87b6-817e-9056-f452c34b88f9 (Robert 2026-12-16: save every epoch of every model to Notion vs v21 epochs). Hourly cron now 839a7f15.

### 2026-12-16 18:45 ET — v22 epoch 1 scored (warm-up epoch, not a candidate)
- Validation 4,647 studies / 4,052 patients, paired patient bootstrap (500) vs v19.2. Table: worktree experiments/jepa_v22_rebuild/results/v22_epochs.md; figure v22_epochs.png; raw epoch_scores/V22_e0.json.
- Everything below v19.2 (CI excludes 0 for nearly all): stenosis macro AUROC .833 (-.033), r .410 (-.127), distal r .352 (-.155); CTO .803 (-.030), thrombus .771 (-.137), calcification .828 (-.037), occlusion .910 (-.034); FFR AUROC .659 (-.099, n=75), iFR .733 (-.041, n=220). Gate FAIL, score z -6.07 (monitoring only).
- Distal/branch AUROC: dist LAD .818 (-.060), dist LCx .794 (-.044), dist RCA .897 (-.024), D1 .778 (-.042), D2 .731 (-.016, ns), OM1 .805 (-.028), OM2 .789 (-.033), PDA .786 (-.072), posterolateral .796 (-.051), LVP .610 (-.305, few positives).
- Expected for epoch 1: fresh heads, LR still warming up for all 500 updates of this epoch. Candidates are epochs 4-10; futility check after epoch 7.
- Timing: ~4.8 h train + ~2.7 h validation per epoch => end ~Dec 19 afternoon ET; epoch 2 score ~02:15 ET Dec 17.

### 2026-12-16 11:15 ET — 2025 held-out row done; v22 RUNNING
- 2025 held-out (descriptive, 766 studies/708 patients): no v21 model differs meaningfully from v19.2 on stenosis AUROC
  (NEW +.006 [-.001,+.012], CTL +.002, DESC -.001). Occlusion AUROC NEW +.016 / CTL +.020 (CI >0); OM1 AUROC -.023 NEW/CTL.
  FFR n=6, iFR n=35 -> pressure uninterpretable. `experiments/jepa_v21_seg/results/heldout2025_v21.json`, `hw_heldout2025.png` (commit on branch).
- v22 (approved by Robert 10:15 ET: labels only, 10 epochs, per-epoch logging) launched 11:14 ET:
  run dir step3/integrated_v22_run1, PID 3994915, GPU 2 (cuda:2), memory cap 26 GB, W&B bb854387.
  Init step3/v22_prep/init_v22.pt (sha c66858fa52d1; EchoJEPA ej_ft_ep15 encoder + v4-recipe decoder retrained on EchoJEPA tokens,
  amendment A1 — the v4 decoder as planned lost D1 crop recall .947->.252 under this encoder; crop gate passed after retraining).
  Launcher v22_prep/launch_v22.sh; source patch (LLRD .8, 500-update warm-up) v22_prep/src.
  Per-epoch scorer: tmux `v22log` (epoch_logger.sh) -> jepa_v22_rebuild/results/epoch_scores/V22_eN.json, v22_epochs.md/.png, epoch_log.txt.
  ~4.5 h/epoch expected -> epoch 1 ~15:45 ET today; run end ~Fri 2026-12-18 morning. Futility check after epoch 6 (prereg §3).
- 2026-12-16 12:37 PM ET (Labelbox check): phase 367/2815 (Nidal 268 [+111 since 9:37 PM ET Dec 15], Istok 99); TIMI v2 0/942; reader 18/400 unchanged. No new reader emails.
- 2026-12-16 9:37 PM ET (Labelbox check): phase 535/2815 (Nidal 436 [+168 since 12:37 PM], Istok 99); TIMI v2 0/942; reader 18/400 unchanged. No new reader emails.

## 2026-12-17 17:15 ET — v22 epoch 4 scored; v22 stopped; v23 being launched from v22 epoch 4 (prereg_v23 amendment B1)
- v22 e4 (val 4,647): sten AUROC .860 (v19.2 .866), r .486, distal r .453, CTO .847, calcif .856, thromb .870, occl .949, FFR .666/.377, iFR .740/.441; gate pass, score z −2.50. Distal/branch: dLAD .850 dLCx .838 dRCA .917 D1 .800 D2 .754 OM1 .826 OM2 .828 PDA .842 PL .839 LVP .710.
- Robert "Ok" (~16:15 ET) to: stop v22 after e4, v23 from v22 e4, single GPU, batch speed test (amendment B1 in experiments/jepa_v23_fullpass/prereg_v23.md; approval verbatim in step3/v23_prep/GO).
- v22 PID 3994915 stopped (SIGTERM) ~17:15 ET; integrated_v22_run1/STOPPED written (v22log scorer exits on it). Init integrated_v22_run1/epoch_03.pt sha256 6c38215eaba4e1caf0006f55153507c7fa18facebcdbcc94774f4f19f24540e8 -> v23_prep/init_v23.sha256.
- Speed test: tmux v23speed (bs2) then v23speed4 (bs4), smoke dirs step3/integrated_v23_smoke_bs{2,4}; timing by v23_prep/speed_measure.sh -> v23_prep/speed_bs{2,4}.txt (studies 100->400, then stops the smoke run by PID). launch_v23.sh got a 3rd arg BATCH (backup launch_v23.sh.bak_b1).
- Next: launch v23 (tmux v23, cuda:2) + tmux v23log running experiments/jepa_v23_fullpass/epoch_logger_v23.sh; scores -> jepa_v22_rebuild/results/epoch_scores/V23_e*.json; tables v23_epochs.md, epochs_all_models.md, scaling_curve.
- GPU 0: ~9.9 GB held by an invisible process in another container. Asked 10 sessions (DAISEAECG KEV, Deepecg-Tokenizer-Kev, EchoJEPA, DeepCoro-FFR, DEEPCORO_SEGMENT_V2, 2x DEEPECG-STR, DEEPECG_DOCKER, DeepECG_STROKE, pacs-ai): all "not mine"; all agreed to keep off GPU 0/2. Needs host-level nvidia-smi/docker to clear.

## 2026-12-17 20:00 ET — v23 RUNNING
- Speed test: batch 2 4.15 s/study (24.6 GB), batch 4 3.95 s/study (39.3 GB) -> +4.8% < 15% bar -> batch 2 kept.
- v23 launched 19:58 ET: tmux v23 (launcher) / trainer PID 1301515 on cuda:2, run dir step3/integrated_v23_run1, W&B e71ce0e3.
  Init v22 epoch_03.pt (sha 6c38215e...). 9 x 13,000 visits, cosine floor .1, seed 23. ~17.7 h/epoch; epoch 1 score ~Dec 18 13:45 ET; end ~Dec 24.
- Scorer: tmux v23log (experiments/jepa_v23_fullpass/epoch_logger_v23.sh) -> jepa_v22_rebuild/results/epoch_scores/V23_e*.json, log jepa_v23_fullpass/results/epoch_log.txt.
- Cron: hourly v23 check replaces the v22 check; 8-hourly scaling figure continues. Futility after v23 epoch 5 (prereg_v23).
- GPU 0: DAISEA Kev v42 (~11 h) by Robert's OK. Smoke dirs integrated_v23_smoke_bs{2,4} can be deleted later (ask).
- 2026-12-17 9:37 PM ET (Labelbox check): phase 762/2815 (Nidal 663 [+227 since Dec 16 9:37 PM], Istok 99); TIMI v2 0/942; reader 18/400 unchanged. Nidal reminder #2 held (plan conflict with her Dec 24-26 on-call + last-week vacation, awaiting Robert).
- 2026-12-18 ET: speed-test dirs step3/integrated_v23_smoke_bs{2,4} deleted (Robert OK; 4.8 GB). 16 before/after seg examples re-sent (figures_mhi/mhi25_badclasses_seed0_{1,2}.png); verdict still pending.
- 2026-12-18 12:37 PM ET (Labelbox check): phase 994/2815 (Nidal 895 [+232 since Dec 17 9:37 PM], Istok 99); TIMI v2 0/942; reader 18/400. Nidal asked 11:18 AM ET (reply to Robert's 10:58 AM 'procedure phase: first results' email) whether she's in the right project: she sees ~2,500 cines (not 2,077) and no pre-fill. Unanswered; Robert to reply. Robert's email makes next week = phase training cines (pre-filled), superseding TIMI week in the reminder plan.

## 2026-12-18 13:33 ET — v23 epoch 1 scored
- val: sten AUROC .855 (v19.2 .866), r .495, distal r .461, CTO .842, calcif .858, thromb .887, occl .948, FFR .676/.405, iFR .765/.530; gate pass, z −1.60 (v22 e4 −2.50). Not a candidate (selection epochs 2–9). Distal/branch: dLAD .831 dLCx .851 dRCA .923 D1 .789 D2 .737 OM1 .822 OM2 .835 PDA .839 PL .834 LVP .677.
- Run healthy (PID 1301515, cuda:2). Next score ~Dec 19 07:30 ET. Notion per-epoch table + lineage updated.
- Pending Robert: re-score v4 seg with official ARCADE 25-class script? (Research summary 2026-12-18: challenge top .450, HeartWise 2023 entry .417; our 13-class .661 not directly comparable.)
- 2026-12-18 15:10 ET Stanford FAME 3 (50 error-enriched, descriptive; Robert asked): v22 e4 r .12 (left) / err .106, abnormal called 7/27, normal 19/23; v23 e1 r .10 / err .115, 6/27, 20/23 (v19.2 .09/.108, 15/27, 14/23; v21 CTL .27). v22/v23 predictions shifted up (mean pred .809/.834 vs v19.2 .801; measured .744), so fewer <= .80 calls. Files step3/v23_stanford_fame/ (fame_v23.py/.md/.json/.png, run.sh). Re-run for each new v23 epoch.
- 2026-12-18 9:37 PM ET (Labelbox check): phase 1017/2815 (Nidal 918 [+23 since 12:37 PM], Istok 99); TIMI v2 0/942; reader 18/400. Nidal's 11:18 AM pre-fill/right-project question still unanswered.
- 2026-12-18 23:00 ET Official ARCADE syntax metric (Robert asked): code experiments/nb3_arcade_pilot/seg_train/official_arcade/ (arcade_official_eval.py = copy of cmctec/ARCADE evaluate_segmentation.py, paths only; score_official.py; run_grid.log; official_scores_{val,test}.json). GT-as-prediction = 1.0 on val and test. Official script zeroes an image's classes if any predicted class is absent from its GT -> raw v4 test .126. Class-drop size cut-off chosen on ARCADE val (T=800 px for both arms) -> TEST v4 .297, previous best mitb2_26c_v2 .315 (challenge 2023: winner .450, HeartWise entry .417). Not adopted/changed anything; v4 stays the research seg model.
- 2026-12-19 ET ARCADE official metric, steps 1+2 (Robert "try 1 then 2"): per-class largest-piece cut-offs tuned on ARCADE val (perclass.py; fast scorer = official to 4 decimals) -> TEST v4 .410 (prev seg .415); presence classifier (presence_feats.py + presence_clf.py: HistGB on 9 softmax/size features + class id, fit on val, threshold from 5-fold CV on val, .89) -> TEST v4 .436 (prev seg .415). Leaderboard 2023: .450/.445/.429, HeartWise .417. Figure official_arcade/official_arcade.png. Test read once per arm; nothing adopted into DeepCoro.
- 2026-12-19 07:02 ET v23 epoch 2 scored (V23_e1.json): sten AUROC .856, r .506, distal r .465, CTO .830, calc .861, thromb .892, occl .956, FFR .701/.462, iFR .742/.437; gate pass, z -1.72. Distal/branch: dLAD .837 dLCx .834 dRCA .919 D1 .800 D2 .758 OM1 .828 OM2 .835 PDA .837 PL .817 LVP .615. Notion per-epoch + lineage pages updated. FAME 50 on epoch 2 running (v23_stanford_fame, w_v23_e1). Epoch 3 score ~2026-12-20 00:45 ET.
- 2026-12-19 07:50 ET FAME 50 on v23 epoch 2: r -0.12 (left), abs err .115, abnormal called 0/27, normal 22/23. FFR outputs compressed to .797-.894 (mean .834; measured mean .744): the model sits above the .80 cut on every case. Validation FFR AUROC .701 ranks better, so this is a level/spread problem on Stanford, not only ranking.
- 2026-12-19 ET v24 DRAFT prereg (experiments/jepa_v24_decoder/prereg_v24_DRAFT.md): NB3 scale-up -> seg teacher v5 -> branch-weighted decoder at scale -> v24 from selected v23. Waiting for Robert: N frames, NB3 cap, GPU.
- 2026-12-19 ET v24 STAGE A RUNNING (Robert "Run no 1 now"; draft values N=6,000 kept / cap $330 used, GO in experiments/v24_prep/GO_stageA). tmux mhiv3 = nb3_mhi/export_v3.py 6600 -> /media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3 (new curated-train patients only, 17,305 eligible; branch views x2; mapping private/ 700). tmux mhiv3chain = nb3_arcade_pilot/chain_mhiv3.sh (log chain_mhiv3.log): keep filter -> side/dominance (cuda:2) -> NB3 one run prompt_side (run25_mhi_v3.py, cap $330, +$15 retry) -> clean_mhi_v4_v3.py write 64 -> STAGEA_LABELS_DONE. Then gate A: QC sheet + independent review.
- 2026-12-19 ET stage A frame filter (Robert agreed): nb3_mhi/filter_collim.py -> v3/collim.csv; drop if (inner_flat > .6 and dark_vessel < 15) or dark_vessel < 11 = 6.5% of the first 2,783 frames (faint / washed-out; review sheet v3/review/collim_rule.png). Collimated frames with good dye are kept. Chain PAUSED for the NB3 conditioning pilot (maskcond/pilot_maskcond.py, arms P, M=+v4 draft, A=+ARCADE example, MA, X=+anatomy atlas, MX; 50 ARCADE test images).
- 2026-12-19 ET NB3 conditioning pilot DONE (maskcond/pilot_maskcond.py, pilot_score.json, pilot_maskcond.png; 50 ARCADE TEST images, 300 calls ~$16): Dice all/branch: prompt only .274/.135; +ARCADE example .276/.189; +atlas .352/.258; +v4 mask .391/.258; +v4+example .431/.287; +v4+atlas (MX) .413/.314; v4 alone .458/.289. Pre-set rule winner = MX (branch +.178 [.108,.269] vs prompt only, all +.139). No arm beats v4 alone on all segments; MX branches +.025 over v4 (n=50, not tested). Chain still PAUSED; decision with Robert (NB3-MX on 6,000 frames vs v4 labels directly).
- 2026-12-19 ET Robert chose option 3: confirmation of NB3 v4-mask+atlas (MX) vs v4 alone on ARCADE VAL 200 (SPLIT=val N=200 maskcond/pilot_maskcond.py run MX; ~$11). Rule (before calls): MHI $330 run only if MX branch Dice - v4 > 0 with paired bootstrap CI > 0. Output maskcond/val/.
- 2026-12-19 ET ARCADE VAL confirmation (200 images, ~$11): NB3 v4-mask+atlas all .443 / branch .381 vs v4 alone .471 / .404; MX - v4 branch -.023 [-.058, +.012], all -.028 [-.046, -.008] -> rule NOT met: no $330 MHI NB3 run. Caveat: v4 checkpoints were selected on ARCADE val (v4 slightly optimistic there); test50 had MX branch +.025 (n=50). Conclusion: NB3 conditioned on v4 ~ v4, not better. Next (pending Robert): v4 labels MHI frames locally for the decoder (stage C), stage B skipped.
- 2026-12-19 ET naming-vs-geometry scoring (maskcond/naming_score.py, 6 px tolerance): test50 hybrid v4+X (v4 where v4 draws, NB3 prompt+atlas fills the rest) branch naming +.060 [+.004,+.129] vs v4, coverage .874 vs .767, Dice all .463 vs .458 (found post hoc on test50). Confirmation on ARCADE VAL 200 running (arm X, ~$11). Rule set before calls: adopt hybrid v4+X if branch naming - v4 > 0 with CI > 0 and all-class Dice >= v4 - .01.
- 2026-12-19 ET VAL 200 hybrid check (pre-set rule): NB3 prompt+atlas (X) naming all/branch .427/.336 vs v4 .565/.514; hybrid v4+X .556/.509 (branch -.005 [-.037,+.032]), coverage .969 vs .884, Dice all .463 vs .471 -> rule NOT met. v4geo/X (v4 vessels, NB3 names) worse (-.162 branch). Conclusion: on ARCADE hand labels no NB3 variant beats v4; NB3 adds vessel coverage only. NB3 MHI spend stays at 0 beyond pilots (~$40 total today). Next: v4 labels MHI frames locally (pending Robert), optional blind read v4 vs NB3+atlas on MHI frames.
- 2026-12-19 12:37 PM ET (Labelbox check): no new labels since Dec 18 9:37 PM (phase 1017/2815: Nidal 918, Istok 99; TIMI 0/942; reader 18/400). Robert replied to Nidal's pre-fill question at 9:13 AM ET Dec 19.
- 2026-12-19 ET Robert: blind read on Labelbox (v4 vs NB3+atlas). Project https://app.labelbox.com/projects/cmxuq3omy4aw0072ia5z90v7o ('DeepCORO segmentation blind read v1 (2026-12)'), 30 anonymized v3 frames x 2 methods = 60 rows, editable pre-filled raster masks (MAL import FINISHED, 0 errors), batches round1/round2 (30 each, one method per frame per round). Code + pre-set read-out rule: nb3_arcade_pilot/blind_read/labelbox_blind.py; IDs project_ids.json; blind key map work/key_map.csv (600; do not show Robert before he finishes). NB3 cost ~$0.80 (16 new frames). Faint-frame filter now on all 6,600 v3 frames: v3/collim.csv (drop 379 = 5.7%; first-2,783 copy collim_first2783.csv). Next: analysis_blind.py after Robert's read.
- 2026-12-20 00:32 ET v23 epoch 3 scored (V23_e2.json): sten AUROC .860, r .502, distal r .469, CTO .845, calc .861, thromb .908, occl .957, FFR .718/.463, iFR .776/.510; gate pass, z -1.29 (best so far; e1 -1.60, e2 -1.72). Distal/branch: dLAD .834 dLCx .844 dRCA .917 D1 .807 D2 .763 OM1 .846 OM2 .825 PDA .831 PL .830 LVP .645. Figures sent; Notion per-epoch page updated. FAME 50 on epoch 3 (w_v23_e2; first launch failed: export_weights run from code_v21new symlink wrote to v21_stanford_fame/, moved). Epoch 4 score ~2026-12-20 18:00 ET.
- 2026-12-20 ET Hospitalisation admission columns (DeepCORO_Hospitalization, /volume/wt/DeepCORO_Hospitalization-admission, branch feat/ra-admission-presentation, 0bb6a9c, not pushed): Robert "use agy". Gemini carbon-medium, 10 de-identified letters per agy call (batch agreed with single-letter on pilot 46-49/50), tmux admall, log .../processed_dataset_2026/admission_presentation_work/run_all.log, resumes after quota waits.
- 2026-12-20 00:56 ET FAME 50 on v23 epoch 3: left r .07 [-.24,.41], abs err .108, abnormal called 10/27, normal 14/23 (all cines r .06, 10/27, 19/23); epoch 2 was 0/27. Commit f3613ee (worktree, branch feat/ra-jepa-v21-seg-hillclimb). Watcher bihqb3o2g waits for EPOCH_SCORED 4.
- 2026-12-20 02:17 ET Admission columns: Claude Sonnet 5.5 via agy added (Robert), tmux admclaude, REVERSE order, results_claude.jsonl, log run_all_claude.log; Gemini run (admall) at 5,100/27,279 at 02:15 ET. Commit 1a8b31e.
- 2026-12-20 04:50 ET Claude weekly agy quota exhausted after 5,850 letters (resets 2026-12-27 00:31 ET); admclaude stopped by PID. Gemini (admall) continues; 13,170/27,279 letters ok.

### 2026-12-20 10:20 ET — admission extraction: duplicate-work fix
- Gemini pass 1 (PID 3341579, started 2026-12-19 23:36 ET) ran code from before the skip-other-file check in group(), so from ~09:00 ET it re-extracted 2,489 letters the Claude run had already finished (wasted quota, no data harm). Killed it by PID at 10:14 ET; run_all.sh started pass 2 with current code: 190 new, 0 duplicates in the first 5 min.
- Progress 10:20 ET: 18,391 / 27,279 unique letters done (67%). ~2,100 letters/h when the Gemini 5-hour quota is available; failures come in bursts when it runs out and are retried in later passes.
- Hourly cron now also reports admission progress (scratchpad adm_status.sh).
- Boris (bleeding after coronary angiography): Gmail reply DRAFTED (not sent) in thread "Projet de recherche". Aggregates from merged_df_2019to2026_processed_v2_withXA.parquet (15,207 admissions, 13,958 patients), keyword search of complications_en: any bleeding 1,099 (7.2%); hematoma 404 (2.7%); tamponade 104; pseudoaneurysm 78; transfusion 61; GI 59; retroperitoneal 42; intracranial 16. Not validated, not BARC, timing/procedure link unknown.

### 2026-12-20 ~10:50 ET — bleeding-after-angiography case table for Cardioagent
- Robert: predict right after the angiogram (admission info + angiography/PCI + antiplatelet added); expose it to the Cardioagent session so students can prompt it and get estimates.
- Built /media/data1/datasets/CardioAgent/bleeding_after_angio/ (cases_v1, labels_v1, README, SHA256SUMS; 640, group 1008): 13,373 admissions 2019-2025 linked to the first cath report of the stay (MRN + date within stay ±1 d); keyword bleeding label 955 (7.1%). Code: DeepCORO_Hospitalization feat/ra-admission-presentation 87fc46f, pipeline_2026/bleeding_pilot/build_cases.py (not pushed). Key case_id→episode in admission_presentation_work (600).
- Gaps: no 2026 cath reports in DeepCoro yet; antiplatelet only from discharge meds (leakage caveat); v3 presentation columns to be joined. Not yet registered in Notion Original Datasets.
- Cardioagent session (bridge session_01PfCBUxL4iKZPKG9PY5F3Qv) told; it is waiting on Robert for API spend, primary outcome (BARC ≥2), ethics approval incl. Boris, RAMQ-derived sex, and a PHI audit read on MHI servers only.

### 2026-12-20 17:25 ET: admission extraction finished, hospitalisation v3 and bleeding cases_v3 built
- All 27,279 admissions extracted (Gemini 21,429, Claude 5,850; 0 de-id failures). The run_all.sh driver ended with a bash syntax error in its stopping check after the last pass (harmless; the count is 27,279 of 27,279). tmux admall can be closed.
- merged_df_2019to2026_processed_v3.parquet (27,279 × 80, sha256 760c3903…): v2 + adm_* letter extraction + lab_*_adm Softlab. Registered on Notion "Hospitalization Summaries" (a1357ee3-d2e7-4e42-9ce1-b938ade9a29b). Code: DeepCORO_Hospitalization feat/ra-admission-presentation build_v3.py (bca27f3).
- Bleeding cases_v3.parquet (13,373 × 78, sha256 7f11d2d9…) in /media/data1/datasets/CardioAgent/bleeding_after_angio: Softlab labs only if drawn before the angiogram day (pre-registered leakage rule). build_cases_v3.py (053fe02). Cardioagent told. Not pushed.
- Open: Notion entry for the bleeding dataset itself; adding adm_* to the bleedcalc baseline card.
- 17:35 ET Cardioagent review of cases_v3: adm_symptom_onset contains month+year dates (152 rows) that check() lets through; 33 adm_* strings mention bleeding/hematoma/tamponade or post-procedure timing (prompt rule only, no hard guarantee). Recommended (pending Robert): keep adm_symptom_onset off cards, flag/mask those rows in a v4, add month+year and "Examen N°" to deid.check(). Pilot stays on v2 cards.
- 17:55 ET Robert decided: month+year not an identifier; build v4; presenting bleeding counts if after the procedure date. Built cases_v4 / labels_v4 (build_cases_v4.py): 41 cases masked (33 angio before admission, 8 text-anchored, all read), 38 presenting bleeds before the procedure -> predictor + bleeding_label_uncertain (11 keyword-positive); outcome 955 (7.1%). First draft over-matched earlier procedures (CABG/TAVI months ago); deleted unread after 3 min and rebuilt.
- 2026-12-20 17:52 ET v23 epoch 4 scored (V23_e3.json): sten AUROC .855, r .502, distal r .449, CTO .810, calc .849, thromb .880, occl .956, FFR .739/.388, iFR .757/.447; gate pass, z -2.00 (best stays epoch 3, -1.29). Distal/branch: dLAD .812 dLCx .822 dRCA .917 D1 .805 D2 .770 OM1 .837 OM2 .814 PDA .816 PL .834 LVP .687. Figures sent; Notion per-epoch + lineage pages updated. FAME 50 on epoch 4 (w_v23_e3, export to absolute path OK): left r .14, err .105, abnormal 11/27, normal 17/23. Watcher bbxlp6zcu (scratchpad/w5.sh) waits for EPOCH_SCORED 5 (~2026-12-21 11:30 ET) -> apply prereg_v23 §5 futility.
- 2026-12-20 ~18:15 ET Robert asked whether the v4 seg teacher may be wrong / how to test NB3+ARCADE separately. Answer: teacher already tested independently (ARCADE TEST: dLAD .659 vs v1 .597, PDA .648 vs .541; v21 NEW vs CTL same on test). Open, pending Robert: Labelbox blind read (reader?), MHI-val crop-coverage check for dLAD/PDA/LVP (v4 vs v1, no training, GPU 3).

### 2026-12-20 21:30 ET: admission branch pushed, draft PR open
- Robert approved the push in this session. `feat/ra-admission-presentation` (head d37d9b7) is pushed to HeartWise-AI/DeepCORO_Hospitalization, and draft PR #6 is open: https://github.com/HeartWise-AI/DeepCORO_Hospitalization/pull/6.
- CardioAgent will port deid.py and check() from this branch. It was sent the PR number.
- deid.py and check() still have three gaps, listed in the PR: street addresses and cities, names written without a title, and partial dates.
- Two answers passed on by CardioAgent are not yet confirmed by Robert in this session: (1) the Anthropic API relay is OK for text that has passed check(), under his clearance of 2026-11-23, with a notice to the CER later; (2) the 2025 admissions are covered.

### 2026-12-20 22:50 ET: v24 stage C step 1, v4 labels on the MHI v3 frames (Robert "Ok")
- Robert approved having v4 label the hospital frames locally (no Nano Banana spend).
- Script: `experiments/nb3_mhi/v4_label_v3.py`.
  - Frames: the 6,600 v3 frames minus the faint-frame filter, leaving 6,221.
  - Side and projection: pvc2 view classifier (p_left ≥ .8 left, ≤ .2 right; uncertain frames are not labelled).
  - Model: v4 = mitb2_cond_mhiN seeds 0–2, mean of softmax, with the side rule.
- Outputs, a new folder `/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3/v4_teacher_v1/`:
  - `masks/*.png`: class ids at 512 px;
  - `soft224_uint8.npy`: soft labels;
  - `side_view.csv`;
  - `DONE`, written last.
- Running in tmux v4lab on cuda:0 (GPU 0 had the most free memory; GPU 3 was 41 of 49 GB used). Log `nb3_mhi/v4_label_v3.log`.
- Smoke test of 40 frames passed: 38 labelled, soft labels sum to 255, overlays looked right.
- Next: QC sheet, register the dataset version, then the stage C decoder (needs a GPU slot and the prereg_v24 DRAFT made final by Robert).

### 2026-12-20 23:40 ET: de-identification gaps found, local audit of the letters already sent
- **Trigger:** CardioAgent's port of deid.py (cardio-agent #1088) found gaps beyond the 3 known ones. check() re-tests only RAMQ numbers, 6+ digit numbers and dates.
- **Sending is paused:** no more letter text goes out until Robert decides.
- **Sends:** 2026-12-19 17:47 to 2026-12-20 16:36 ET, deid at d37d9b7.
  - Gemini: 24,554 distinct letters.
  - Claude: 9,834 distinct letters, through agy (Google's command-line tool), NOT the Anthropic relay.
  - 7,109 letters went to both.
- **Audit scripts:** pipeline_2026/admission_presentation/audit_sent.py and audit_sent_precision.py (not committed yet).
- **Outputs**, in the work folder (owner-only, 600), aggregate counts only:
  - audit_sent_v1.json;
  - audit_sent_v1_per_letter.parquet;
  - audit_sent_v1_precision.json.
- **Results, Gemini / Claude:**
  - Record numbers and exact RAMQ numbers: 0 / 0.
  - Patient-name part that is not a common word: 104 / 53. Patient's name right after a title: 55 / 42.
  - Phone-like numbers: 3,046 / 1,252 letters, 362 distinct values. Most are repeated clinic numbers; 137 values appear in only one letter.
  - Raw any-class letters: 8,556 / 3,426. These are upper bounds.
- **Open for Robert:** privacy-office reporting; a 600 file of the high-risk hits for a person to review on the server; bringing CardioAgent's fix PR (feat/ra-deid-gaps) into PR #6.

### 2026-12-21 00:30 ET: v4 masks on the MHI v3 frames are done, but v4 doesn't name some left branches on MHI frames
- **Run:** v4_teacher_v1 labelled 6,056 of 6,600 frames, 7.5 GB (`/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3/v4_teacher_v1/`, including qc40.png). It is NOT registered and NOT for training yet.
- **Finding:** on MHI frames v4 almost never outputs these classes:
  - first diagonal (cat 9): 7 of 4,291 left frames;
  - first OM (12a): 57;
  - distal LCx (13): 20;
  - left posterolateral (14): 2;
  - second OM (12b): 49.

  It uses 9a ("first diagonal a") and 12 ("intermediate") instead, in nearly every left frame.
  - On ARCADE test, v4 does output them: 9 in 159 of 300 images, 12a in 196, 13 in 154 (official_arcade/v4_raw26_test.npy).
  - On 40 of its own MHI v2 TRAINING frames it outputs 0 of 9, 12a, 13 and 14, while their NB3 labels have them in about 60%.
- **Cause:** train_seg26_cond.py (mhiN) turns the MHI NB3 labels of classes [9, 10, 12, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25] into vessel-only/ignore. This is the BAD list: per-class NB3 Dice < .20 on out25_view train_check. So the MHI domain never taught v4 those names, and on MHI-looking frames it falls back to 9a/10/11/12.
- **What it does to scoring:**
  - The 13-segment collapse hides most of it: d1 = 9 + 9a, om = 12 + 12a + 12b.
  - Distal LCx (13) is not hidden: it is essentially absent on MHI frames.
- **Implication, a hypothesis not yet checked:** the v22/v23 decoder copies v4 on MHI studies. If those MHI teacher masks also lack 13/12a/9, that may be part of why distal LCx and the branch crops are weak.
- **Next, pending Robert:** check the v22/v23 MHI teacher masks; fix the teacher (v5: keep the MHI branch names, or remap 9a→9 and 12→12a on MHI) before stage C.
