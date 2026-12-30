"""NAS release dossier of DeepCORO-JEPA v26. Copies evidence, recomputes nothing. Usage: build_dossier.py [IMAGE_JSON]"""
import json, shutil, hashlib, subprocess, sys
from pathlib import Path
N=Path("/media/data1/models/DeepCoro_Integrated"); D=N/"v26"; E=Path(__file__).resolve().parents[1]; S=Path("/volume/DeepCoro/experiments/step3"); O=S/"release_v26"; M=E/"jepa_merge_v1"; X=Path("/tmp/claude-0/s/636639300746/scratchpad")
def cp(dst, *src):
    (D/dst).mkdir(parents=True, exist_ok=True)
    for s in src:
        s=Path(s); assert s.exists(), s; shutil.copy2(s, D/dst/s.name)
hf=json.load(open(O/"hf.json")); wb=json.load(open(O/"wandb.json")); fit=json.load(open(O/"fit_v26/fit.json")); t=json.load(open(M/"result_test_crops_only.json")); th=json.load(open(D/"thresholds.json")); num=json.load(open(E/"release_v26/report_numbers.json"))
cp("decision", M/"prereg_merge.md", M/"prereg_test_read.md", M/"decision_masks_20261228.md", M/"mask_head/prereg_mask_head.md", M/"mask_head/prereg_mask_reading.md", M/"result_test_crops_only.json", M/"test_read_crops_only_20261229.png", E/"release_v26/occlusion_thrombus_menu.json", E/"release_v26/occlusion_thrombus_menu_20261229.png")
(D/"decision/release_decision_v26.md").write_text("""# Release decision, DeepCORO-JEPA v26

- Rule written and locked before the test read: `prereg_test_read.md`. One test read, 2026-12-29 (2,148 studies, 2,048 patients): **PASS** (`result_test_crops_only.json`).
- Approved by Robert Avram (PI), in the chat, all times ET: 2026-12-28 lab storage, private Hugging Face and PACS-AI if the test passes; 2026-12-29 release to PACS-AI and Hugging Face after seeing the results.
- 2026-12-29, after the test read, on validation figures only (`occlusion_thrombus_menu.json`): 100% (occluded) from 0.45 (was 0.50) and thrombus from 0.25 (was 0.40). These two cuts have no test figure.
- 2026-12-29: pull request 945 admin-merged without a code-owner review, on the PI's instruction, for that pull request only.
""")
for v,r in (("v16","integrated_v16_distill_run1"),("v17","integrated_v17_labelrepair_run1"),("v19.2","integrated_v19_occluded_v16e2_run1")): cp(f"training/parent_{v}", *(S/r/f for f in ("history.csv","run_config.json","manifest.json","training_timings.csv")))
cp("training", M/"build_merge.py", M/"build_crops_only.py", *(p for p in (M/"mask_head").iterdir() if p.suffix in (".py",".sh")))
src={v:str(S/r/"epoch_02.pt") for v,r in (("v16","integrated_v16_distill_run1"),("v17","integrated_v17_labelrepair_run1"),("v19.2","integrated_v19_occluded_v16e2_run1"))}
json.dump({"method":"no training run of its own: equal-weight average of three trained checkpoints; mask_decoder replaced by one trained on 9,590 images, the averaged one kept as mask_decoder_views","parents":src,"merged_checkpoint":str(S/"merge_v1/merge_A_crops_only.pt"),"merged_checkpoint_sha256":"222c68a31d3260002d765b1375e0dcf94a73371d4f28e3812aed6a638230a737","parent_training":"parent_*/history.csv; full records in ../v16/training and ../v19/training; v17 in its run folder"}, open(D/"training/merge.json","w"), indent=1)
(D/"data").mkdir(exist_ok=True); (D/"data/README_v26.md").write_text(f"""# Data of v26

- Parents: v16 and v19.2 trained on curated_v16 (34,146 studies in the frozen list), v17 on its label-repaired version; see `../v16/data`, `../v19/data`.
- New mask decoder: 9,590 training images (`../decision/prereg_mask_head.md`).
- Validation: 4,647 studies, 4,052 patients. Post-PCI validation: {fit['stent']['n']:,} segments, {fit['stent']['treated']:,} treated (possible stent only).
- Test: {t['n_studies']:,} studies, {t['n_patients']:,} patients, read once (`build_test_cohort.py`). Smaller than the 3,194 studies quoted for v19: compare only within this dossier.
- Labels: angiography report, as v19. FFR {t['FFR']}, iFR {t['iFR']} measurements on test.
"""); cp("data", M/"build_test_cohort.py")
cp("performance", M/"result_validation.json", M/"result_test_crops_only.json", E/"release_v26/report_numbers.json"); json.dump({v:f"training/parent_{v}/history.csv" for v in src}, open(D/"performance/train_summary.json","w"), indent=1)
K=[("Stenosis macro AUROC (17)","T1_macro_auroc17"),("Mean r (17)","T2_r17_imaged"),("Mean ICC (17)","T2_icc17_imaged"),("Distal r (3)","T2_r_distal3_imaged"),("FFR/iFR AUROC","T3T4_pressure_pooled_auroc"),("Calcification AUPRC","calcif_auprc_micro"),("Thrombus AUPRC","thrombus_auprc_micro"),("CTO AUPRC","cto_auprc_micro"),("Occluded AUPRC","T6_occluded_auprc")]
f=lambda m,k:f"{m[k]:.3f} [{m[k+'_ci95'][0]:.3f}, {m[k+'_ci95'][1]:.3f}]"
seg="".join(f"| {g} | {t['metrics']['seg_auroc_'+g]['v19']:.3f} | {t['metrics']['seg_auroc_'+g]['A']:.3f} | {t['metrics']['seg_r_'+g]['v19']:.3f} | {t['metrics']['seg_r_'+g]['A']:.3f} |\n" for g in fit["severe"])
(D/"performance/comparison.md").write_text("# v26 against v19.2, test read of 2026-12-29 (2,148 studies)\n\n| Measure | v19.2 | v26 | Difference |\n|---|---|---|---|\n"+"".join(f"| {a} | {f(t['metrics'][k],'v19')} | {f(t['metrics'][k],'A')} | {t['metrics'][k]['diff']:+.3f} [{t['metrics'][k]['ci95'][0]:+.3f}, {t['metrics'][k]['ci95'][1]:+.3f}] |\n" for a,k in K)+"\n## Per segment\n\n| Segment | AUROC v19.2 | AUROC v26 | r v19.2 | r v26 |\n|---|---|---|---|---|\n"+seg)
cp("thresholds", D/"thresholds.json", D/"display_mapping.json", O/"fit_v26/fit.json", E/"release_v26/occlusion_thrombus_menu.json"); C=Path("/volume/wt/pab-jepa-two-mask/inference-models/DeepCORO-JEPA/data"); cp("thresholds/container_data", *(C/f"{n}.json" for n in ("stenosis_display","severe_display_thresholds","severe_chance_calibration")))
w=num["v26"]; (D/"explainability").mkdir(exist_ok=True); cp("explainability", M/"why_masks/examples_old_new_arcade_20261229.png", M/"why_masks/modelA_four_versions_20261229.png", M/"mask_head/modelA_old_vs_new_masks_full_validation_20261228.png")
(D/"explainability/OUTPUT_GUIDE.md").write_text("""# What each output means and when not to trust it (v26)

Outputs and their meaning are those of v19 (`../../v19/explainability/OUTPUT_GUIDE.md`). What changes:

- The new mask decoder places the crops; the averaged one weights the full views and feeds the occluded head.
- 100% (occluded) from 0.45: half of the displays are segments reported 100%, a third are reported below 70% (validation). Distal occlusions are mostly missed.
- Thrombus from 0.25: three flags in four are false (validation).
- Severe is displayed only above a cut where at least half were severe on validation; never for D2, distal LCx, OM1 and ramus.

Pictures: masks of the old and new decoder on public ARCADE images, and the comparison of the mask choices on validation and test.
**Not made for v26:** crop galleries per finding and top false positives / negatives; those of v19 are in `../../v19/explainability/`.
""")
cp("exports", O/"v26_val_predictions.parquet", O/"v26_val_post_predictions.parquet"); (D/"exports/README.md").write_text("Validation only, container code and released weights. `v26_val_predictions.parquet`: 4,647 diagnostic studies. `v26_val_post_predictions.parquet`: 1,519 post-PCI groups (possible stent). Raw outputs; thresholds in `../thresholds.json`. Report labels of the same studies: `../../v19/exports/v19e2_val_segment_predictions_with_probs.parquet`. No test rows. Patient-level: stays on the NAS.\n")
R=E/"release_v26"; cp("evaluation", *(p for p in R.iterdir() if p.suffix in (".py",".sh")), M/"eval_test_crops.py", M/"score_test.py", M/"run_test_crops.sh", M/"score_merge.py", M/"crosscheck_test.py")
cp("deployment", N/"code_v26/Dockerfile", N/"code_v26/requirements.txt", X/"verify_pin.json", X/"dicom_e2e.py"); p=json.load(open(X/"parity.json")); p["fresh_huggingface_download"]="output file identical byte for byte"; p["container_code_vs_research_code"]="4,647 validation studies, 112 shared columns, largest difference 0.0"; json.dump(p, open(D/"deployment/parity.json","w"), indent=1)
image=json.load(open(sys.argv[1])) if len(sys.argv)>1 else {"repository":"heartwisehub/deepcoro-jepa","tag":"2.3.0","digest":None,"source_revision":"68e9233de8d1f3f1d30980823290e945e12e94fa (pacs-ai-backend master, PR 945)","deployed":"not yet: the PACS-AI session builds and switches"}
(D/"deployment/post_deploy.md").write_text("Rollback: container 2.2.14 (model v19.2), HF revision 6e192ebdee3b968ad29cb45332fd7eabac7689ba.\n\nState: "+str(image["deployed"])+"\n")
h=lambda k:[t["metrics"][k]["A"],*t["metrics"][k]["A_ci95"]]; commit=subprocess.check_output(["git","-C",str(E),"rev-parse","HEAD"],text=True).strip()
rel={"model":"DeepCORO_JEPA","version":"v26","container_version":"2.3.0","released_at":"2026-12-29 ET","release_status":"pre-registered release rule met on the single test read","checkpoint":{"file":"model.safetensors","sha256":hf["lfs_sha256"],"source_checkpoint":"merge_v1/merge_A_crops_only.pt","source_checkpoint_sha256":"222c68a31d3260002d765b1375e0dcf94a73371d4f28e3812aed6a638230a737"},"parent":{"averaged":src,"replaces_deployed":"v19.2 (container 2.2.14)"},
 "code":{"git_repo":"HeartWise-AI/DeepCoro, branch feat/ra-jepa-v21-seg-hillclimb (local commits, not pushed)","commit":commit,"inference_code":str(N/"code_v26")},"huggingface":{"repo":"heartwise/DeepCORO_JEPA","private":True,"branch":"v26","tag":"v26.1","revision":hf["revision"],"lfs_sha256_verified":True},"image":image,"wandb":{"entity":"mhi_ai","project":"deepcoro-segmentation","run_ids":[wb["id"]],"urls":[wb["url"]],"parent_training_run_v19":"78768630"},
 "decision":{"rule_file":"decision/prereg_test_read.md","rule_result":"PASS","approved_by":"Robert Avram (PI)","approved_at":"2026-12-28 (release if the test passes) and 2026-12-29 (after the result), ET","decision_record":"decision/release_decision_v26.md"},
 "data":{"readme":"data/README_v26.md","splits":{"val":{"studies":4647,"patients":4052},"test":{"studies":t["n_studies"],"patients":t["n_patients"]}}},"performance":{"train":"performance/train_summary.json","validation":"performance/result_validation.json","test":"performance/result_test_crops_only.json","comparison_table":"performance/comparison.md"},"headline_test":{k:h(k) for _,k in K},
 "thresholds":{"file":"thresholds/thresholds.json","fitted_on":"validation","display_mapping":"thresholds/display_mapping.json","occluded":0.45,"thrombus":0.25,"possible_stent":fit["stent"]["threshold"],"note":"occluded and thrombus chosen by the PI on validation after the test read; no test figure"},"explainability":"explainability/OUTPUT_GUIDE.md","exports":"exports/README.md","evaluation":"evaluation/","deployment":"deployment/",
 "limitations":["FFR/iFR, CTO and thrombus gains not significant","occluded at 0.45: PPV .50, a false display in 5.7% of validation studies (v19.2: 3.2%)","D1/D2, OM, ramus and distal LCx agree less with the report","CTO / acute tag weak","peak GPU memory about 1.6 GB above v19","no crop galleries made for v26","validated at MHI only"]}
json.dump(rel, open(D/"release.json","w"), indent=1)
(D/"README_NAS.md").write_text(f"""# DeepCORO-JEPA v26 (container 2.3.0)

Average of v16, v17 and v19.2 with two mask decoders. Pre-registered rule met on the single test read of 2026-12-29. Replaces v19.2.

- Weights: `model.safetensors`, sha256 `{hf['lfs_sha256']}`
- Hugging Face (private): `heartwise/DeepCORO_JEPA@{hf['revision'][:7]}`, tag `v26.1`. Code: `../code_v26/`
- W&B: {wb['url']}
- Container: HeartWise-AI/pacs-ai-backend PR 945
- Results: `performance/comparison.md`. Decision: `decision/release_decision_v26.md`. Limits: `release.json`.
- `exports/` is patient-level: keep it on the NAS.

Deployment state: `deployment/post_deploy.md`.
""")
fs=sorted(p for p in D.rglob("*") if p.is_file() and p.name!="SHA256SUMS"); (D/"SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(D)}\n" for p in fs)); print("DOSSIER_DONE", len(fs))
