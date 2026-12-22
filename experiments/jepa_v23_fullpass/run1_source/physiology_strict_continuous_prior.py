"""CPU-only fold-training regression priors after complete strict CV reporting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from physiology_continuous_prior import sha,correlation,paired_mae_delta,LABEL_SHA

CV_SHA="8c24e11a55009d3a73b350fa9ba8c1954da270986bdb92ed9daf9bd256dbbdd2"


def assign_fold_reference(scored,means):
    if scored.groupby("patient_id_anon").fold.nunique().max()!=1:
        raise ValueError("A canonical outer patient appears in multiple CV folds")
    values=[]
    for row in scored.itertuples():
        try:values.append(float(means[int(row.fold)][row.kind]))
        except KeyError as exc:raise ValueError("An outer endpoint lacks its own fold-training reference") from exc
    return np.asarray(values,float)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cv",required=True);p.add_argument("--cohort",required=True)
    p.add_argument("--out",required=True);p.add_argument("--wait",action="store_true");a=p.parse_args()
    root=Path(a.cv);cohort=Path(a.cohort)
    while True:
        if sha(root/"manifest.json")!=CV_SHA:raise ValueError("Frozen strict-CV protocol changed")
        marker=root/"summary_watch.json"
        if marker.exists() and json.loads(marker.read_text())["status"]=="complete":break
        if not a.wait:raise RuntimeError("All five CV fits, outer evaluations and original summary must finish first")
        time.sleep(30)
    process=json.loads((root/"process.json").read_text());complete=json.loads((root/"complete.json").read_text())
    if process["status"]!="complete" or complete["fixed_test_evaluated"]:raise ValueError("Strict CV is not completely committed")
    if sha(root/"oof_all18_and_dual_pressure.parquet")!=complete["oof_predictions_sha256"]:
        raise ValueError("Complete strict-CV output bytes changed")
    if sha(cohort/"strict_labels.parquet")!=LABEL_SHA:raise ValueError("Fixed label source changed")
    protocol=json.loads((root/"manifest.json").read_text());scored=pd.read_parquet(root/"oof_pressure_predictions.parquet")
    if len(scored)!=302 or scored.patient_id_anon.nunique()!=266 or set(scored.fold)!=set(range(5)):
        raise ValueError("Complete outer-CV measurement/patient/fold coverage changed")
    means={};fold_audit=[]
    for item in protocol["folds"]:
        i=item["fold"];folder=root/f"fold_{i}"
        for split in ("train","select","outer"):
            if sha(folder/f"{split}_studies.parquet")!=item["membership_sha256"][split]:
                raise ValueError("Fixed fold membership changed")
        train_rows=pd.read_parquet(folder/"train_studies.parquet",columns=["uid","patient_id_anon"])
        outer=pd.read_parquet(folder/"outer_studies.parquet",columns=["uid","patient_id_anon"])
        if set(train_rows.patient_id_anon)&set(outer.patient_id_anon):raise ValueError("Fold-training and outer patients overlap")
        fit=json.loads((folder/"fit/manifest.json").read_text())
        if hashlib.sha256("\n".join(train_rows.uid).encode()).hexdigest()!=fit["train_uids_sha256"]:
            raise ValueError("Regression reference is not bound to actual fold fitting")
        labels=pd.read_parquet(cohort/"strict_labels.parquet",columns=["StudyInstanceUID","kind","value"],
                               filters=[("StudyInstanceUID","in",train_rows.uid.tolist())])
        if len(labels)!=fit["train_pressure_rows"]:raise ValueError("Actual fold pressure fitting rows changed")
        if set(scored.loc[scored.fold.eq(i),"StudyInstanceUID"])!=set(outer.uid):raise ValueError("Outer outputs were reduced or reassigned")
        means[i]=labels.groupby("kind").value.mean().to_dict()
        fold_audit.append(dict(fold=i,training_endpoint_means=means[i],training_measurements=len(labels),training_membership_sha256=item["membership_sha256"]["train"]))
    scored["fold_training_endpoint_mean"]=assign_fold_reference(scored,means)
    rows=[]
    for name,q in (("all",scored),("FFR",scored[scored.kind.eq("FFR")]),("iFR",scored[scored.kind.eq("iFR")])):
        value=q.value.to_numpy();pred=q.predicted_value.to_numpy();prior=q.fold_training_endpoint_mean.to_numpy()
        low,high=paired_mae_delta(value,pred,prior,q.patient_id_anon.to_numpy())
        model_mae=float(np.mean(np.abs(value-pred)));prior_mae=float(np.mean(np.abs(value-prior)))
        rows.append(dict(subset=name,measurements=len(q),patients=q.patient_id_anon.nunique(),model_r=correlation(value,pred),
                         fold_training_mean_r=correlation(value,prior),model_mae=model_mae,fold_training_mean_mae=prior_mae,
                         model_minus_prior_mae=model_mae-prior_mae,paired_delta_ci_low=low,paired_delta_ci_high=high))
    table=pd.DataFrame(rows);out=Path(a.out);out.mkdir()
    table.to_csv(out/"continuous_prior_comparison.csv",index=False)
    scored.to_parquet(out/"oof_pressure_with_regression_reference.parquet",index=False)
    shutil.copy2(__file__,out/"physiology_strict_continuous_prior_source.py")
    audit=dict(state="complete",cv_manifest_sha256=CV_SHA,source_sha256=sha(__file__),fold_training_priors=fold_audit,
               source_oof_pressure_sha256=sha(root/"oof_pressure_predictions.parquet"),prior_fit_uses_outer_labels=False,
               outer_patients_disjoint_from_fold_fit=True,model_or_selection_changed=False,fixed_test_evaluated=False,
               one_model_per_outer_fold_not_ensemble=True,clinical_gates_claimed=False)
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4));pos=np.arange(3)
    ax.vlines(pos,table.paired_delta_ci_low,table.paired_delta_ci_high);ax.scatter(pos,table.model_minus_prior_mae)
    ax.axhline(0,color="gray",linestyle="--",linewidth=.8);ax.set(xticks=pos,xticklabels=table.subset,
             ylabel="Model MAE − fold-training-mean MAE",title="Strict OOF control; 95% paired patient-bootstrap intervals")
    fig.tight_layout();fig.savefig(out/"continuous_prior_mae.png",dpi=150);plt.close(fig)
    import wandb
    url=(root/"summary_wandb_url.txt").read_text().strip();run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",id=url.rsplit("/",1)[-1],resume="must")
    run.log({"continuous_prior/comparison":wandb.Table(dataframe=table),"continuous_prior/mae":wandb.Image(str(out/"continuous_prior_mae.png"))})
    run.summary.update(dict(continuous_fold_training_prior_control=True,clinical_gates_claimed=False));run.finish()
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":main()
