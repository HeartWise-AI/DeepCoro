"""Prepare/estimate/run patient-grouped CV of raw integrated physiology training.

Five outer patient folds are evaluation-only. Each outer training set has its
own patient-disjoint inner checkpoint-selection set. Every fold resets the
physiology head and starts from the SAME physiology-untrained integrated base.
Fold models provide OOF evidence, never an inference ensemble. Deployment uses
a separate single model selected on the supplied train/validation split.

The common all18 base was pretrained on stenosis, potentially including outer
fold patients' images/stenosis. This conditional pretraining limitation remains
explicit; the base itself is not retrained five times from its original data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import shlex

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import torch

from integrated_data import sha256_file
from physiology_finetune import physiology_metrics, plot_pressure, prepare_studies
from integrated_inputs import with_authoritative_diagnostic_inputs


SEED = 20261029


def uidhash(rows):
    return hashlib.sha256("\n".join(sorted(rows.uid)).encode()).hexdigest()


def prepare(args):
    root = Path(args.out); root.mkdir(parents=True, exist_ok=True)
    if (root/"cv_manifest.json").exists():
        raise ValueError("CV membership is already frozen here. Use a new output version instead of overwriting its folds.")
    audit=json.loads((Path(args.cohort)/"audit.json").read_text())
    canonical=bool(audit.get("canonical_identity_verified") and audit.get("approved_evaluation_cohort"))
    if not canonical and not args.engineering_only:
        raise ValueError("Freeze real folds only after root approves the canonical identity/exposure cohort; use --engineering-only for timing preparation")
    studies, labels = prepare_studies(args.cohort)
    dev = studies[studies.Split.ne("test")].reset_index(drop=True)
    fixed_test = studies[studies.Split.eq("test")]
    raw_dev,raw_input_audit=with_authoritative_diagnostic_inputs(dev,require_all=True)
    raw_files=raw_dev.set_index("uid").files
    assert not set(dev.patient_id_anon) & set(fixed_test.patient_id_anon)
    target = dev.uid.map(labels.groupby("StudyInstanceUID").abnormal.max()).to_numpy()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = []
    for fold, (outer_train, evaluate) in enumerate(outer.split(dev, target, dev.patient_id_anon)):
        pool = dev.iloc[outer_train].reset_index(drop=True)
        pool_target = target[outer_train]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + fold + 1)
        train, select = next(inner.split(pool, pool_target, pool.patient_id_anon))
        rows = dict(train=pool.iloc[train], select=pool.iloc[select], evaluate=dev.iloc[evaluate])
        # Curation is allowed for training. Inner selection and outer scoring
        # use all authoritative diagnostic videos, with no classifier gate.
        for name in ("select","evaluate"):
            rows[name]=rows[name].copy();rows[name]["files"]=rows[name].uid.map(raw_files)
        patients = {name:set(frame.patient_id_anon) for name,frame in rows.items()}
        assert not patients["train"] & patients["select"]
        assert not (patients["train"] | patients["select"]) & patients["evaluate"]
        assert not (patients["train"] | patients["select"] | patients["evaluate"]) & set(fixed_test.patient_id_anon)
        folder = root / f"fold_{fold}"; folder.mkdir(exist_ok=True)
        for name, frame in rows.items():
            frame.to_parquet(folder / f"{name}_studies.parquet", index=False)
        info = dict(fold=fold, **{f"n_{name}_studies":len(frame) for name,frame in rows.items()},
                    **{f"n_{name}_patients":frame.patient_id_anon.nunique() for name,frame in rows.items()},
                    **{f"{name}_uid_sha256":uidhash(frame) for name,frame in rows.items()}, patient_overlap=0)
        input_protocol=dict(protocol="canonical_raw_diagnostic_cv",training_input="curated diagnostic coronary videos",
                            selection_and_evaluation_input="all authoritative diagnostic videos; filename sort then max_views",
                            max_views=args.max_views,predicted_view_contrast_stent_gates_used=False,
                            same_fixed_fold_study_ids=True,raw_input_audit=raw_input_audit,
                            canonical_identity_manifest_sha256=audit["identity_manifest_sha256"],
                            strict_labels_sha256=sha256_file(Path(args.cohort)/"strict_labels.parquet"))
        (folder/"raw_input_protocol.json").write_text(json.dumps(input_protocol,indent=2)+"\n")
        info["frozen_files_sha256"]={name:sha256_file(folder/name) for name in
                ("train_studies.parquet","select_studies.parquet","evaluate_studies.parquet","raw_input_protocol.json")}
        (folder/"split_manifest.json").write_text(json.dumps(info,indent=2)+"\n")
        folds.append(info|dict(split_manifest_sha256=sha256_file(folder/"split_manifest.json")))
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if bundle["lineage"].get("physiology_training"):
        raise ValueError("Common CV base has already trained on physiology. Use the physiology-untrained all18 integrated export.")
    manifest = dict(seed=SEED, n_outer_folds=5, inner_selection_folds=5,
                    common_checkpoint=str(Path(args.checkpoint).resolve()), common_checkpoint_sha256=sha256_file(args.checkpoint),
                    strict_labels_sha256=sha256_file(Path(args.cohort) / "strict_labels.parquet"),
                    cohort=str(Path(args.cohort).resolve()), n_development_studies=len(dev), n_fixed_test_studies=len(fixed_test),
                    n_development_pressure_rows=int(labels.StudyInstanceUID.isin(dev.uid).sum()),
                    fixed_test_used_for_selection=False, folds_are_ensembled=False,
                    canonical_identity_verified=canonical, engineering_only=not canonical,
                    training_input_protocol="curated",selection_and_outer_evaluation_input_protocol="all authoritative diagnostic; no predicted gates",
                    raw_input_audit=raw_input_audit,
                    training_protocol=dict(epochs=args.epochs,steps_per_epoch=args.steps_per_epoch,train_blocks=args.train_blocks,
                        max_views=args.max_views,crops_per_group=args.crops_per_group,full_res=args.full_res,crop_res=args.crop_res,
                        geometry_dim=args.geometry_dim,geometry_calibration_studies=args.geometry_calibration_studies,
                        head_lr=1e-4,pool_lr=1e-5,encoder_lr=1e-6,gradient_accumulation=8,ccc_max_batch_views=12),
                    training_code_sha256={name:sha256_file(Path(__file__).resolve().parent/name) for name in
                        ("physiology_finetune.py","physiology_finetune_v2.py","physiology_head.py","physiology_mask_geometry.py","measurements_centreline.py",
                         "integrated_model.py","integrated_losses.py","integrated_data.py","integrated_inputs.py")},
                    common_base_refit_per_fold=False,
                    common_base_limitation="Fixed all18 stenosis-pretrained base may have seen outer evaluation patients' images/stenosis; physiology labels are trained only within each fold.",
                    pressure_timing_verified=False, wire_position_verified=False, folds=folds)
    (root / "cv_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    command=[sys.executable,"physiology_cv_orchestrator.py","run","--out",str(root.resolve()),
             "--checkpoint",str(Path(args.checkpoint).resolve()),"--cohort",str(Path(args.cohort).resolve()),
             "--device",args.device,"--memory-gb",str(args.memory_gb),"--epochs",str(args.epochs),
             "--steps-per-epoch",str(args.steps_per_epoch),"--max-views",str(args.max_views),"--crops-per-group",str(args.crops_per_group),
             "--full-res",str(args.full_res),"--crop-res",str(args.crop_res),"--geometry-dim",str(args.geometry_dim),
             "--train-blocks",str(args.train_blocks),"--geometry-calibration-studies",str(args.geometry_calibration_studies),
             "--workers",str(args.workers),"--resume","--wandb"]
    launcher=root/"physiology_run_sequential.sh"
    launcher.write_text("#!/usr/bin/env bash\nset -euo pipefail\ncd "+shlex.quote(str(Path(__file__).resolve().parent))+"\nsource cpu_limits.sh\nexec "+" ".join(map(shlex.quote,command))+"\n")
    launcher.chmod(0o755)
    print(json.dumps(manifest, indent=2), flush=True)


def estimate(args):
    root = Path(args.out); manifest = json.loads((root / "cv_manifest.json").read_text())
    timing = json.loads(Path(args.timing).read_text())
    train_s, val_s = timing.get("train_step_mean_seconds",timing["train_step_median_seconds"]), timing["validation_step_mean_seconds"]
    estimates = []
    for fold in manifest["folds"]:
        steps = min(fold["n_train_studies"], args.steps_per_epoch) if args.steps_per_epoch else fold["n_train_studies"]
        train_seconds = args.epochs * steps * train_s
        calibration_seconds = min(fold["n_train_studies"], args.geometry_calibration_studies) * val_s
        select_seconds = args.epochs * fold["n_select_studies"] * val_s
        outer_seconds = fold["n_evaluate_studies"] * val_s
        estimates.append(dict(fold=fold["fold"], train_steps_per_epoch=steps,
                              total_seconds=train_seconds+calibration_seconds+select_seconds+outer_seconds,
                              train_seconds=train_seconds, calibration_seconds=calibration_seconds,
                              selection_seconds=select_seconds, outer_evaluation_seconds=outer_seconds))
    result = dict(timing_source=str(args.timing), observed_peak_gib=timing["peak_allocated_gib"], epochs=args.epochs,
                  single_gpu_cv_hours=sum(x["total_seconds"] for x in estimates)/3600,
                  assumptions="Same view/crop budget and similar mask crop counts as smoke; excludes decoder changes/startup/checkpoint IO",
                  folds=estimates)
    (root / "cost_estimate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def run(args):
    root = Path(args.out); manifest = json.loads((root / "cv_manifest.json").read_text())
    if not manifest.get("canonical_identity_verified"):
        raise ValueError("Cannot run real CV using unverified canonical patient identities")
    for name,expected in manifest.get("training_code_sha256",{}).items():
        if sha256_file(Path(__file__).resolve().parent/name)!=expected:
            raise ValueError(f"Training code changed after CV freeze: {name}; prepare a new version")
    for name,value in manifest.get("training_protocol",{}).items():
        if hasattr(args,name) and getattr(args,name)!=value:
            raise ValueError(f"CV runtime {name} differs from its frozen protocol")
    assert sha256_file(args.checkpoint) == manifest["common_checkpoint_sha256"]
    assert sha256_file(Path(args.cohort)/"strict_labels.parquet") == manifest["strict_labels_sha256"]
    for fold in [int(x) for x in args.folds.split(",")]:
        folder=root/f"fold_{fold}"; train_out=folder/"train"; eval_out=folder/"outer_evaluation"
        frozen=next(x for x in manifest["folds"] if x["fold"]==fold)
        for name,expected in frozen.get("frozen_files_sha256",{}).items():
            if sha256_file(folder/name)!=expected:raise ValueError(f"Fold{fold} membership/input manifest changed: {name}")
        if sha256_file(folder/"split_manifest.json")!=frozen["split_manifest_sha256"]:
            raise ValueError(f"Fold{fold} split manifest changed")
        shared=["--cohort",args.cohort,"--device",args.device,"--memory-gb",str(args.memory_gb),
                "--max-views",str(args.max_views),"--crops-per-group",str(args.crops_per_group),
                "--full-res",str(args.full_res),"--crop-res",str(args.crop_res),"--geometry-dim",str(args.geometry_dim),
                "--workers",str(args.workers),"--seed",str(SEED+fold)]
        train=[sys.executable,"physiology_finetune_v2.py","train","--checkpoint",args.checkpoint,
               "--split-dir",str(folder),"--out",str(train_out),"--epochs",str(args.epochs),
               "--input-protocol-manifest",str(folder/"raw_input_protocol.json"),
               "--steps-per-epoch",str(args.steps_per_epoch),"--train-blocks",str(args.train_blocks),
               "--geometry-calibration-studies",str(args.geometry_calibration_studies),*shared]
        evaluate=[sys.executable,"physiology_finetune_v2.py","evaluate","--checkpoint",str(train_out/"best.pt"),
                  "--out",str(eval_out),"--evaluate-studies",str(folder/"evaluate_studies.parquet"),
                  "--input-protocol-manifest",str(folder/"raw_input_protocol.json"),
                  "--evaluate-prefix","outer","--train-blocks","0",*shared]
        if args.wandb:
            train.append("--wandb");evaluate.append("--wandb")
        for phase,cmd in (("train",train),("outer_evaluation",evaluate)):
            complete=(train_out/"training_complete.json").exists() if phase=="train" else (eval_out/"outer_complete.json").exists()
            if complete and args.resume:
                continue
            folder.mkdir(parents=True,exist_ok=True)
            status=dict(fold=fold,phase=phase,status="running",started_unix=time.time(),command=cmd)
            (folder/"process.json").write_text(json.dumps(status,indent=2)+"\n")
            print(f"Fold {fold} {phase}: {' '.join(cmd)}",flush=True)
            with (folder/f"{phase}.log").open("w") as stream:
                proc=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
            status.update(status="complete" if proc.returncode==0 else "failed",exit_code=proc.returncode,ended_unix=time.time())
            (folder/"process.json").write_text(json.dumps(status,indent=2)+"\n")
            if proc.returncode:
                raise RuntimeError(f"Fold{fold} {phase} failed; inspect {folder/phase}.log")


def summarize(args):
    root=Path(args.out);manifest=json.loads((root/"cv_manifest.json").read_text());tables=[];complete=[]
    for fold in range(5):
        p=root/f"fold_{fold}"/"outer_evaluation"/"outer_pressure_predictions.parquet"
        if p.exists():
            table=pd.read_parquet(p);table["outer_fold"]=fold;tables.append(table);complete.append(fold)
    if len(complete)!=5 and not args.allow_partial:
        raise ValueError(f"Only folds{complete} complete; full-CV metrics require all5 folds")
    if not tables: raise ValueError("No completed outer folds")
    rows=pd.concat(tables,ignore_index=True)
    assert rows.groupby("patient_id_anon").outer_fold.nunique().max()==1
    assert not rows.duplicated(["StudyInstanceUID","kind"]).any()
    metrics=physiology_metrics(rows,bootstrap=1000)
    rows.to_parquet(root/"out_of_fold_pressure_predictions.parquet",index=False);metrics.to_csv(root/"cv_metrics.csv",index=False)
    plot_pressure(rows,root,"outer_cv")
    summary=dict(completed_folds=complete,full_fivefold_cv=len(complete)==5,n_rows=len(rows),
                 n_patients=rows.patient_id_anon.nunique(),pooled_auroc=float(metrics.loc[metrics.subset.eq("all"),"auroc"].iloc[0]),
                 common_base_limitation=manifest["common_base_limitation"],target_gate_claimed=False,ensemble_inference=False)
    (root/"cv_summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps(summary,indent=2),flush=True)
    if args.wandb:
        import wandb
        run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step5-physiology",name=root.name+"-aggregate",config=manifest,dir=str(root))
        run.log({"results":wandb.Table(dataframe=metrics),"physiology":wandb.Image(str(root/"outer_cv_physiology.png"))})
        run.summary.update(summary);(root/"wandb_url.txt").write_text(run.url+"\n");run.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","estimate","run","summarize"));p.add_argument("--out",default="physiology_integrated_cv")
    p.add_argument("--cohort",default="physiology_geometry_v1");p.add_argument("--checkpoint",default="integrated_bundle_v1/model.pt")
    p.add_argument("--timing");p.add_argument("--device",default="cuda:2");p.add_argument("--memory-gb",type=float,default=8)
    p.add_argument("--epochs",type=int,default=3);p.add_argument("--steps-per-epoch",type=int,default=0)
    p.add_argument("--geometry-calibration-studies",type=int,default=32);p.add_argument("--max-views",type=int,default=12)
    p.add_argument("--crops-per-group",type=int,default=1);p.add_argument("--full-res",type=int,default=224);p.add_argument("--crop-res",type=int,default=224)
    p.add_argument("--geometry-dim",type=int,default=38);p.add_argument("--train-blocks",type=int,default=1);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--folds",default="0,1,2,3,4");p.add_argument("--resume",action="store_true");p.add_argument("--allow-partial",action="store_true");p.add_argument("--engineering-only",action="store_true");p.add_argument("--wandb",action="store_true")
    a=p.parse_args();{"prepare":prepare,"estimate":estimate,"run":run,"summarize":summarize}[a.command](a)
