"""Audit patient ancestry of pressure-CV folds without outcomes/predictions.

Distinguishes documented ancestor training exposure, reconstructed all18
stenosis training exposure, and all18 validation/checkpoint-selection exposure.
This audit does not alter immutable fold memberships or claim that pressure
label isolation implies the common encoder never saw an evaluated patient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cached_patients(video_files,token_dirs,canonical,split):
    videos=pd.concat([pd.read_parquet(p,columns=["StudyInstanceUID","FileName"]) for p in video_files],ignore_index=True).drop_duplicates("FileName")
    stems={p.stem for directory in token_dirs for p in (Path(directory)/"tok").glob("*.npz")}
    videos=videos[videos.FileName.map(lambda f:Path(f).name.replace(".dcm.avi","")).isin(stems)]
    meta=canonical.reindex(videos.StudyInstanceUID.unique())
    meta=meta[meta.Split.eq(split)&meta.identity_known]
    return set(meta.canonical_patient_hash.dropna()),dict(video_manifests={str(p):digest(p) for p in video_files},
            token_cache_directories=token_dirs,token_filename_inventory_sha256=hashlib.sha256("\n".join(sorted(stems)).encode()).hexdigest(),
            reconstructed_studies=len(meta),reconstructed_patients=meta.canonical_patient_hash.nunique())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cv",default="physiology_integrated_canonical_raw_cv_frozen_v1")
    p.add_argument("--cohort",default="physiology_canonical_geometry_v1")
    p.add_argument("--canonical",default="../cohorts/canonical_v1.parquet")
    p.add_argument("--timing",default="physiology_integrated_representative_smoke/timing_summary.json")
    a=p.parse_args();root=Path(a.cv);canonical=pd.read_parquet(a.canonical).set_index("StudyInstanceUID")
    pressure=pd.read_parquet(Path(a.cohort)/"strict_labels.parquet")
    train_patients,train_provenance=cached_patients(
        ["train_extra_videos.parquet","../step2/pilot_videos.parquet","phys_trainval_videos.parquet","train_y_videos.parquet"],
        ["tok_v1_trainx","tok_v1_pilot","tok_v1_phys","tok_v1_trainy"],canonical,"train")
    selection_patients,selection_provenance=cached_patients(["val_videos.parquet"],["tok_v1_val"],canonical,"val")
    canonical["current_all18_stenosis_training_exposed"]=canonical.canonical_patient_hash.isin(train_patients)
    canonical["current_all18_checkpoint_selection_exposed"]=canonical.canonical_patient_hash.isin(selection_patients)
    gradient_flags=["supervised_exposed","ssl_exposed","current_all18_stenosis_training_exposed"]
    canonical["documented_gradient_or_ssl_exposed"]=canonical[gradient_flags].any(axis=1)
    canonical["documented_training_or_selection_exposed"]=canonical.documented_gradient_or_ssl_exposed|canonical.current_all18_checkpoint_selection_exposed
    records=[]
    flags=gradient_flags+["current_all18_checkpoint_selection_exposed","documented_gradient_or_ssl_exposed","documented_training_or_selection_exposed"]
    for fold in range(5):
        rows=pd.read_parquet(root/f"fold_{fold}"/"evaluate_studies.parquet")
        z=canonical.reindex(rows.uid).copy();z["group"]=rows.patient_id_anon.to_numpy()
        assert z.canonical_patient_hash.eq(z.group).all()
        record=dict(fold=fold,studies=len(rows),patients=rows.patient_id_anon.nunique())
        for flag in flags:
            record[flag+"_studies"]=int(z[flag].sum())
            record[flag+"_patients"]=z.loc[z[flag],"group"].nunique()
        records.append(record)
    pd.DataFrame(records).to_csv(root/"physiology_outer_fold_ancestry.csv",index=False)
    pressure_meta=pressure.merge(canonical.reset_index()[["StudyInstanceUID",*flags]],on="StudyInstanceUID",validate="many_to_one")
    options={}
    timing=json.loads(Path(a.timing).read_text());train_s=timing.get("train_step_mean_seconds",timing["train_step_median_seconds"]);val_s=timing["validation_step_mean_seconds"]
    for name,scope in (("source_val_only",pressure_meta.Split.eq("val")),("reserved_source_test_only",pressure_meta.Split.eq("test"))):
        labels=pressure_meta[scope&~pressure_meta.documented_gradient_or_ssl_exposed]
        studies=labels.drop_duplicates("StudyInstanceUID")
        selection_seen=int(studies.current_all18_checkpoint_selection_exposed.sum())
        n=len(studies)
        # Five outer folds; ~64% train,16% inner selection,20% outer evaluation.
        cost=(5*3*.64*n*train_s+5*3*.16*n*val_s+n*val_s+5*min(32,int(.64*n))*val_s)/3600
        options[name]=dict(studies=n,pressure_rows=len(labels),patients=labels.patient_id_anon.nunique(),
                base_validation_selection_exposed_studies=selection_seen,
                truly_unseen_under_documented_training_AND_selection=int((~studies.documented_training_or_selection_exposed).sum()),
                estimated_5fold_pressure_stage_gpu_hours=cost,epochs=3,
                extra_train_only_base_preparation_cost_included=False,
                fixed_test_would_be_consumed_for_cv=name.startswith("reserved_source_test"))
    result=dict(canonical_manifest_sha256=digest(a.canonical),folds=records,
        existing_cv_interpretation="pressure fine-tuning CV conditional on a fixed supervised/SSL-exposed all18 base; not wholly unseen-patient evaluation",
        current_all18_training_reconstruction=train_provenance,current_all18_validation_selection_reconstruction=selection_provenance,
        reconstruction_limitation="Reconstructed from historical build() input manifests and current token filename inventories; conservative exposure evidence, not a fresh encoder training experiment",
        ssl_exposure_audit_complete=False,unknown_ssl_paths=24,strict_alternatives=options,
        recommendation="Keep the fixed test completely outside CV training/tuning. Val-only ancestry-screened CV remains conditional on the current base's validation-selection exposure. A wholly unseen val-only CV needs a base chosen without these patients (for example audited SSL-only initialization and external ARCADE-only decoder, with any supervised base fitted/selected on original train only).",
        test_reuse_caveat="Test-only or pooled val/test nested CV can be a separately frozen secondary analysis only after the primary model/protocol is irreversibly locked and evaluated; it consumes the fixed test as development data and cannot support subsequent test-driven model tuning.")
    (root/"physiology_ancestry_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(pd.DataFrame(records).to_string(index=False),flush=True);print(json.dumps(options,indent=2),flush=True)


if __name__=="__main__":main()
