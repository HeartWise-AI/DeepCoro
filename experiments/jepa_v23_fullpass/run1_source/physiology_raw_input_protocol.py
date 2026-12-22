"""Freeze unfiltered diagnostic physiology evaluation inputs and select epochs.

Training curation is kept as a separate protocol. The same canonical validation
and test STUDY IDs are expanded to all authoritative diagnostic videos, without
view, contrast or stent-classifier outputs. Raw validation evaluates every saved
epoch before final selection; this utility never runs the fixed test model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

from integrated_data import sha256_file
from integrated_inputs import with_authoritative_diagnostic_inputs


def text_hash(values):
    return hashlib.sha256("\n".join(sorted(map(str,values))).encode()).hexdigest()


def prepare(args):
    out=Path(args.protocol);out.mkdir(parents=True,exist_ok=True)
    cohort=Path(args.cohort);audit=json.loads((cohort/"audit.json").read_text())
    assert audit["canonical_identity_verified"] and audit["approved_evaluation_cohort"]
    labels=pd.read_parquet(cohort/"strict_labels.parquet")
    rows=labels.drop_duplicates("StudyInstanceUID")[["StudyInstanceUID","patient_id_anon","Split"]].copy()
    rows["uid"]=rows.StudyInstanceUID
    from fit_heads import labels as report_labels
    from integrated_model import ALL_SEGMENTS
    target_columns=[f"{g}_stenosis" for g in ALL_SEGMENTS]
    rows=rows.join(report_labels(rows.uid)[target_columns],on="uid")
    cohorts={};source_audits={};videos=[]
    for split in ("val","test"):
        fixed=rows[rows.Split.eq(split)].reset_index(drop=True)
        expanded,source_audit=with_authoritative_diagnostic_inputs(fixed,require_all=True)
        assert set(fixed.uid)==set(expanded.uid)
        assert expanded.patient_id_anon.equals(fixed.patient_id_anon)
        expanded.to_parquet(out/f"{split}_studies.parquet",index=False)
        source_audits[split]=source_audit
        available=expanded.files.map(len)
        selected=[f for fs in expanded.files for f in sorted(fs)[:args.max_views]]
        cohorts[split]=dict(studies=len(expanded),patients=expanded.patient_id_anon.nunique(),
                            uid_sha256=text_hash(expanded.uid),all_diagnostic_videos=int(available.sum()),
                            selected_videos=len(selected),selected_filename_sha256=text_hash(selected),
                            min_available_views=int(available.min()),median_available_views=float(available.median()),
                            max_available_views=int(available.max()),study_rows_sha256=sha256_file(out/f"{split}_studies.parquet"))
        videos.extend(dict(StudyInstanceUID=r.uid,FileName=f,Split=split,status="diagnostic")
                      for r in expanded.itertuples() for f in r.files)
    pd.DataFrame(videos).to_parquet(out/"all_authoritative_diagnostic_videos.parquet",index=False)
    manifest=dict(protocol="raw_authoritative_diagnostic_v1",scope="Additional final evaluation protocol; earlier curated results remain separate",
                   source_filter="authoritative status == diagnostic only",view_classifier_filter=False,
                   contrast_classifier_filter=False,stent_classifier_filter=False,external_model_calls=0,
                   video_selection="lexicographic filename sort then first max_views per study",max_views=args.max_views,
                   canonical_identity_manifest_sha256=audit["identity_manifest_sha256"],strict_labels_sha256=sha256_file(cohort/"strict_labels.parquet"),
                   same_fixed_canonical_study_ids=True,outcomes_used_for_inclusion=False,cohorts=cohorts,
                   source_audits=source_audits,ssl_exposure_audit_complete=audit["ssl_exposure_audit_complete"],
                   residual_exposure_uncertainty=audit["residual_exposure_uncertainty"],
                   latest_ancestry_evidence=audit.get("latest_ancestry_evidence"))
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n");print(json.dumps(manifest,indent=2),flush=True)


def evaluate(args):
    protocol=Path(args.protocol);manifest=json.loads((protocol/"manifest.json").read_text())
    training=Path(args.training_out);runtime=json.loads((training/"manifest.json").read_text())["args"]
    assert runtime["max_views"]==manifest["max_views"]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    for epoch in [int(x) for x in args.epochs.split(",")]:
        checkpoint=training/f"epoch_{epoch:02d}.pt"
        if not checkpoint.exists():raise ValueError(f"Saved epoch checkpoint not ready: {checkpoint}")
        folder=out/f"epoch_{epoch:02d}";folder.mkdir(exist_ok=True)
        if args.resume and (folder/"raw_val_complete.json").exists():continue
        frozen=dict(epoch=epoch,checkpoint_sha256=sha256_file(checkpoint),input_protocol_sha256=sha256_file(protocol/"manifest.json"),
                    validation_rows_sha256=sha256_file(protocol/"val_studies.parquet"),test_inference=False)
        previous=folder/"frozen_evaluation.json"
        if previous.exists() and json.loads(previous.read_text())!=frozen:
            raise ValueError("Evaluation inputs/weights changed; preserve this output and create a new evaluation version")
        previous.write_text(json.dumps(frozen,indent=2)+"\n")
        cmd=[sys.executable,"physiology_finetune_v2.py","evaluate","--checkpoint",str(checkpoint),"--out",str(folder),
             "--cohort",args.cohort,"--evaluate-studies",str(protocol/"val_studies.parquet"),"--evaluate-prefix","raw_val",
             "--input-protocol-manifest",str(protocol/"manifest.json"),"--device",args.device,"--memory-gb",str(args.memory_gb),
             "--train-blocks","0","--workers",str(args.workers),"--bootstrap","1000"]
        for name in ("max_views","crops_per_group","full_res","crop_res","geometry_dim"):
            cmd.extend(["--"+name.replace("_","-"),str(runtime[name])])
        if args.wandb:cmd.append("--wandb")
        print("Raw validation epoch",epoch,"command",cmd,flush=True)
        with (folder/"process.log").open("w") as stream:
            result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f"Raw validation epoch{epoch} failed: {folder/'process.log'}")


def select(args):
    protocol=Path(args.protocol);manifest=json.loads((protocol/"manifest.json").read_text());out=Path(args.out)
    expected=set(pd.read_parquet(protocol/"val_studies.parquet").uid)
    records=[]
    for epoch in [int(x) for x in args.epochs.split(",")]:
        folder=out/f"epoch_{epoch:02d}"
        assert (folder/"raw_val_complete.json").exists(),f"Raw validation epoch{epoch} is incomplete"
        pred=pd.read_parquet(folder/"raw_val_pressure_predictions.parquet")
        assert set(pred.StudyInstanceUID)==expected
        metrics=pd.read_csv(folder/"raw_val_metrics.csv")
        score=float(metrics.loc[metrics.subset.eq("all"),"auroc"].iloc[0])
        records.append(dict(epoch=epoch,raw_validation_auroc=score,pressure_rows=len(pred),patients=pred.patient_id_anon.nunique(),
                            checkpoint=str(Path(args.training_out)/f"epoch_{epoch:02d}.pt"),
                            checkpoint_sha256=sha256_file(Path(args.training_out)/f"epoch_{epoch:02d}.pt")))
    # Prespecified tie-break: earlier epoch. No fixed-test inference is performed.
    records=sorted(records,key=lambda r:(-r["raw_validation_auroc"],r["epoch"]))
    selected=records[0];target=out/"raw_selected.pt";temporary=Path(str(target)+".tmp")
    shutil.copy2(selected["checkpoint"],temporary);temporary.replace(target)
    assert sha256_file(target)==selected["checkpoint_sha256"]
    result=dict(selection_criterion="maximum pooled raw-input validation FFR/iFR AUROC; earliest epoch breaks ties",
                input_protocol_sha256=sha256_file(protocol/"manifest.json"),same_fixed_validation_studies=True,
                curated_training_allowed=True,curated_validation_not_final_selection=True,
                test_used_for_selection=False,test_inference_performed=False,ensemble=False,
                selected=selected,all_epochs=records,selected_checkpoint=str(target),
                target_gate_claimed=False,ssl_exposure_audit_complete=manifest["ssl_exposure_audit_complete"])
    (out/"raw_selection_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    pd.DataFrame(records).to_csv(out/"raw_epoch_comparison.csv",index=False)
    print(json.dumps(result,indent=2),flush=True)
    if args.wandb:
        import wandb
        run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step5-physiology",name=out.name+"-raw-selection",config=result,dir=str(out))
        media=out/f"epoch_{selected['epoch']:02d}"
        run.log({"epochs":wandb.Table(dataframe=pd.DataFrame(records)),"raw_masks":wandb.Image(str(media/"raw_val_masks.png")),
                 "raw_physiology":wandb.Image(str(media/"raw_val_physiology.png"))})
        run.summary.update(result);(out/"wandb_url.txt").write_text(run.url+"\n");run.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","evaluate","select"));p.add_argument("--cohort",default="physiology_canonical_geometry_v1")
    p.add_argument("--protocol",default="physiology_raw_input_protocol_v1");p.add_argument("--max-views",type=int,default=12)
    p.add_argument("--training-out",default="physiology_integrated_canonical_mixed_v1");p.add_argument("--out",default="physiology_raw_validation_v1")
    p.add_argument("--epochs",default="0,1,2");p.add_argument("--device",default="cuda:2");p.add_argument("--memory-gb",type=float,default=8)
    p.add_argument("--workers",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--wandb",action="store_true")
    a=p.parse_args();{"prepare":prepare,"evaluate":evaluate,"select":select}[a.command](a)
