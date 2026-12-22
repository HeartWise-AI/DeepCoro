"""Apply a frozen outcome-free identity/exposure policy to continuous labels.

Raw identifiers and the HMAC secret are never read. This consumer uses the
audit's privacy-safe study-to-canonical-group manifest and explicit eligibility
flags. Original source splits and pressure values stay fixed. Known upstream
exposure is excluded from validation/test at PATIENT level by that manifest.
An incomplete SSL audit is recorded as residual uncertainty, not relabeled as
proof of no exposure. Real training remains guarded until root freezes policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from physiology_labels_audit import SOURCE


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(args):
    source=Path(args.source_cohort);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    labels=pd.read_parquet(source/"all_continuous_labels.parquet")
    identity=pd.read_parquet(args.identity_manifest)
    required={"StudyInstanceUID","canonical_patient_hash","Split","identity_known","original_anon_known",
              "supervised_exposed","ssl_exposed","ssl_exposure_audit_complete","canonical_patient_crosses_original_splits",
              "eligible_corrected_train","eligible_corrected_val","eligible_corrected_test"}
    if not required.issubset(identity):raise ValueError(f"Missing identity fields: {sorted(required-set(identity))}")
    assert not identity.StudyInstanceUID.duplicated().any()
    columns=[c for c in identity.columns if c not in ("patient_id_anon_original",)]
    labels=labels.drop(columns=["patient_id_anon"])
    labels=labels.merge(identity[columns].rename(columns={"Split":"canonical_source_split"}),on="StudyInstanceUID",how="left",validate="many_to_one")
    assert labels.Split.eq(labels.canonical_source_split).all(),"Canonical repair changed source study splits"
    eligible=pd.Series(False,index=labels.index)
    for split in ("train","val","test"):
        eligible|=labels.Split.eq(split)&labels[f"eligible_corrected_{split}"].fillna(False)
    eligible &= labels.n_diag_left_videos.gt(0)
    all_pairs=labels[eligible].copy()
    original_known=all_pairs[all_pairs.original_anon_known].copy()
    strict=(all_pairs if args.identity_scope=="all_stable_pairs" else original_known).copy()
    strict["patient_id_anon"]=strict.canonical_patient_hash
    assert strict.identity_known.all() and strict.patient_id_anon.notna().all()
    assert strict.groupby("patient_id_anon").Split.nunique().max()==1
    evaluation=strict.Split.isin(("val","test"))
    assert not strict.loc[evaluation,["ssl_exposed","supervised_exposed"]].any().any()
    assert not strict.canonical_patient_crosses_original_splits.any()
    manifest_sha=digest(args.identity_manifest)
    approved=False;policy=None
    if args.frozen_policy:
        policy=json.loads(Path(args.frozen_policy).read_text())
        assert policy["identity_manifest_sha256"]==manifest_sha
        assert policy["identity_scope"]==args.identity_scope
        assert policy["exclude_documented_ancestor_exposed_evaluation_patients"] is True
        approved=policy.get("approved_evaluation_cohort") is True
        if not approved:raise ValueError("Supplied frozen policy is not approved for evaluation")
    video_columns=["StudyInstanceUID","FileName","DICOMPath","status","main_structure_name","contrast_agent_class","stent_presence_class",
                   "ImagerPixelSpacing","DistanceSourceToPatient","DistanceSourceToDetector","Rows","Columns"]
    videos=pd.read_parquet(SOURCE,columns=video_columns)
    videos=videos[videos.StudyInstanceUID.isin(strict.StudyInstanceUID)&videos.status.eq("diagnostic")
                  &videos.main_structure_name.eq("Left Coronary")&videos.contrast_agent_class.eq(1)&videos.stent_presence_class.eq(0)].drop_duplicates("FileName")
    strict["n_diag_left_videos"]=strict.StudyInstanceUID.map(videos.groupby("StudyInstanceUID").size()).fillna(0).astype(int)
    assert strict.n_diag_left_videos.gt(0).all()
    def counts(frame):
        return {split:dict(rows=len(s),studies=s.StudyInstanceUID.nunique(),patients=s.canonical_patient_hash.nunique())
                for split,s in frame.groupby("Split")}
    audit=dict(source=str(SOURCE),source_label_sha256=digest(source/"all_continuous_labels.parquet"),
               identity_manifest=str(Path(args.identity_manifest).resolve()),identity_manifest_sha256=manifest_sha,
               canonical_identity_verified=True,approved_evaluation_cohort=approved,identity_scope=args.identity_scope,
               patient_grouping="canonical HMAC of two independently validated stable official record IDs",
               split_policy="Preserve original split. Exclude ambiguous/cross-split canonical identities. Exclude documented ancestor-supervised/SSL-exposed evaluation patients.",
               no_outcomes_or_predictions_used_for_cohort_inclusion=True,
               pressure_timing_verified=False,wire_position_verified=False,
               pressure_timing_limitation="Study-level pressure values lack pre/post-PCI measurement timestamps; diagnostic no-stent videos do not prove pressure timing.",
               position_resolution="reported LAD segment, not pressure-wire coordinates",
               ssl_exposure_audit_complete=bool(identity.ssl_exposure_audit_complete.all()),
               residual_exposure_uncertainty="No documented exposure in resolved manifest entries is not proof of no exposure for unresolved SSL paths.",
               all_stable_pairs_counts=counts(all_pairs),original_anonymous_known_counts=counts(original_known),selected_counts=counts(strict),
               recovered_anonymous_rows_selected=int((~strict.original_anon_known).sum()),
               excluded_documented_exposure_rows_by_split=labels[labels.Split.isin(("val","test"))&(labels.ssl_exposed|labels.supervised_exposed)&labels.n_diag_left_videos.gt(0)].groupby("Split").size().to_dict(),
               canonical_patient_split_overlap=0,report_stenosis_used_as_input=False,
               frozen_policy=policy)
    strict.to_parquet(out/"strict_labels.parquet",index=False)
    labels.to_parquet(out/"all_continuous_labels.parquet",index=False)
    videos.to_parquet(out/"diagnostic_left_videos.parquet",index=False)
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-cohort",default="physiology_geometry_v1")
    p.add_argument("--identity-manifest",default="../audit_20261029/canonical_study_cohort.parquet")
    p.add_argument("--identity-scope",required=True,choices=("all_stable_pairs","original_anonymous_known"))
    p.add_argument("--frozen-policy");p.add_argument("--out",default="physiology_canonical_geometry_v1")
    build(p.parse_args())
