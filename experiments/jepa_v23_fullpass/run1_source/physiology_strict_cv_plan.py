"""Data-only strict-CV plan with original-train pressure cases retained.

Outer evaluation is restricted to canonical original-val patients excluded from
documented SSL/supervised ancestry. A fresh fixed-epoch SSL base, fresh ARCADE
decoder and fresh task heads are required; the selected all18 base is NOT an
acceptable initializer. This script creates memberships and costs, never GPU
training, and never uses the reserved fixed test for fitting or tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


SEED=20261029


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",default="physiology_canonical_geometry_v1");p.add_argument("--canonical",default="../cohorts/canonical_v1.parquet")
    p.add_argument("--timing",default="physiology_integrated_representative_smoke/timing_summary.json")
    p.add_argument("--out",default="physiology_strict_cv_plan_v1")
    a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True)
    if (out/"strict_membership_manifest.json").exists():raise ValueError("Strict memberships already frozen; use a new version")
    labels=pd.read_parquet(Path(a.cohort)/"strict_labels.parquet")
    canonical=pd.read_parquet(a.canonical).set_index("StudyInstanceUID")
    studies=labels.drop_duplicates("StudyInstanceUID")[["StudyInstanceUID","patient_id_anon","Split"]].copy()
    common_train=studies[studies.Split.eq("train")].reset_index(drop=True)
    strict_val=studies[studies.Split.eq("val")].reset_index(drop=True)
    reserved_test=studies[studies.Split.eq("test")]
    z=canonical.reindex(strict_val.StudyInstanceUID)
    assert not z[["ssl_exposed","supervised_exposed"]].any().any()
    assert not set(common_train.patient_id_anon)&set(strict_val.patient_id_anon)
    assert not (set(common_train.patient_id_anon)|set(strict_val.patient_id_anon))&set(reserved_test.patient_id_anon)
    target=strict_val.StudyInstanceUID.map(labels.groupby("StudyInstanceUID").abnormal.max()).to_numpy()
    timing=json.loads(Path(a.timing).read_text());train_s=timing.get("train_step_mean_seconds",timing["train_step_median_seconds"]);eval_s=timing["validation_step_mean_seconds"]
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=SEED);folds=[]
    for fold,(outer_train,outer_evaluate) in enumerate(outer.split(strict_val,target,strict_val.patient_id_anon)):
        pool=strict_val.iloc[outer_train].reset_index(drop=True)
        inner=StratifiedGroupKFold(5,shuffle=True,random_state=SEED+fold+1)
        fit,select=next(inner.split(pool,target[outer_train],pool.patient_id_anon))
        train=pd.concat((common_train,pool.iloc[fit]),ignore_index=True)
        inner_select=pool.iloc[select];evaluate=strict_val.iloc[outer_evaluate]
        assert not set(train.patient_id_anon)&set(inner_select.patient_id_anon)
        assert not (set(train.patient_id_anon)|set(inner_select.patient_id_anon))&set(evaluate.patient_id_anon)
        folder=out/f"fold_{fold}";folder.mkdir(exist_ok=True)
        rows=dict(train=train,inner_select=inner_select,outer_evaluate=evaluate)
        for name,frame in rows.items():frame.to_parquet(folder/f"{name}_study_ids.parquet",index=False)
        cost=3*len(train)*train_s+(3*len(inner_select)+len(evaluate)+32)*eval_s
        info=dict(fold=fold,common_original_train_studies=len(common_train),added_original_val_train_studies=len(pool.iloc[fit]),
                  **{f"{name}_studies":len(frame) for name,frame in rows.items()},
                  **{f"{name}_patients":frame.patient_id_anon.nunique() for name,frame in rows.items()},
                  member_file_sha256={name:sha(folder/f"{name}_study_ids.parquet") for name in rows},
                  estimated_pressure_stage_seconds=cost)
        folds.append(info);(folder/"membership.json").write_text(json.dumps(info,indent=2)+"\n")
    protected=set(strict_val.patient_id_anon)
    nonpressure_val=canonical[canonical.eligible_corrected_val&~canonical.canonical_patient_hash.isin(protected)].copy()
    nonpressure_val[["canonical_patient_hash","Split"]].to_parquet(out/"nonphysiology_val_for_all18_warm_selection.parquet")
    protected_all_val=canonical[canonical.Split.eq("val")&canonical.canonical_patient_hash.isin(protected)]
    result=dict(state="membership_and_cost_plan_only_no_training_launched",canonical_manifest_sha256=sha(a.canonical),
        pressure_labels_sha256=sha(Path(a.cohort)/"strict_labels.parquet"),seed=SEED,epochs_per_fold=3,
        required_initializer=dict(path="/media/data1/models/EchoJEPA/encoders/echojepa-vitl-coro-cooldown-ep60/checkpoint.pt",
            catalog_sha256="a0303cae6e271363a3a57a6fd94f1b6d8a3c59a70f14fe7f9e71255e61ee6861",checkpoint_key="target_encoder",
            observed_prefix="backbone.",prefix_removal_in_order=["module.","backbone."],
            hash_verified=True,verification_audit="../audit_20261029/coronary_ssl_initialization_audit.json",
            selection="fixed epoch60; no original-val selection branch",
            fresh_arcade_decoder_required=True,fresh_task_heads_required=True,current_all18_weights_allowed=False),
        common_original_train_studies=len(common_train),outer_original_val_studies=len(strict_val),outer_original_val_patients=len(protected),
        reserved_test_studies=len(reserved_test),fixed_test_used_for_fit_or_tuning=False,
        all18_optional_warm_selection=dict(eligible_nonphysiology_val_studies=len(nonpressure_val),
            eligible_nonphysiology_val_patients=nonpressure_val.canonical_patient_hash.nunique(),
            excluded_pressure_val_patients=len(protected),all_source_val_studies_of_protected_patients=len(protected_all_val),
            rule="Exclude EVERY study of pressure-val patients; train on original train only and select warm adaptation using these remaining val patients"),
        pressure_stage_serial_gpu_hours=sum(f["estimated_pressure_stage_seconds"] for f in folds)/3600,
        cost_excludes_fresh_arcade_decoder_and_optional_all18_warm_adaptation=True,
        timing_caveat="Measured with current architecture under existing GPU contention; a fresh SSL decoder may change crop counts/runtime",
        ancestry_audit_incomplete_unknown_ssl_paths=24,physical_readability_bag_freeze_pending=True,folds=folds)
    (out/"strict_membership_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
