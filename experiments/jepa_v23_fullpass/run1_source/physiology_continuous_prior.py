"""Training-only endpoint-mean regression reference; postprocessing only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

LABEL_SHA="967eb6a20424932bfaca3611654206db22d8216288a09bf4d9acb0e33ca19171"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""):h.update(block)
    return h.hexdigest()


def correlation(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    return float(np.corrcoef(x,y)[0,1]) if np.ptp(x)>1e-12 and np.ptp(y)>1e-12 else np.nan


def paired_mae_delta(value,prediction,reference,patient,repeats=1000):
    """Rows of each sampled patient remain together, including paired modalities."""
    value,prediction,reference=np.asarray(value,float),np.asarray(prediction,float),np.asarray(reference,float)
    groups,index=np.unique(np.asarray(patient),return_inverse=True)
    sums=np.bincount(index,weights=np.abs(value-prediction)-np.abs(value-reference))
    counts=np.bincount(index)
    rng=np.random.default_rng(20261029)
    multiplicities=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=repeats)
    deltas=(multiplicities@sums)/(multiplicities@counts)
    return np.percentile(deltas,[2.5,97.5]).tolist()


def comparison_table(scored,means,repeats=1000):
    rows=[]
    for name,q in (("all",scored),("FFR",scored[scored.kind.eq("FFR")]),("iFR",scored[scored.kind.eq("iFR")])):
        prior=q.kind.map(means).to_numpy(float);value=q.value.to_numpy(float);pred=q.predicted_value.to_numpy(float)
        if not len(q) or not np.isfinite(np.r_[prior,value,pred]).all():raise ValueError("Missing or nonfinite fixed endpoint values")
        low,high=paired_mae_delta(value,pred,prior,q.patient_id_anon.to_numpy(),repeats)
        model_mae=float(np.mean(np.abs(value-pred)));prior_mae=float(np.mean(np.abs(value-prior)))
        rows.append(dict(subset=name,measurements=len(q),patients=q.patient_id_anon.nunique(),model_r=correlation(value,pred),
                         training_endpoint_mean_r=correlation(value,prior),model_mae=model_mae,training_endpoint_mean_mae=prior_mae,
                         model_minus_prior_mae=model_mae-prior_mae,paired_patient_delta_ci_low=low,paired_patient_delta_ci_high=high))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--evaluation",required=True);p.add_argument("--prefix",default="raw_val")
    p.add_argument("--completion-marker");p.add_argument("--required-phase");p.add_argument("--out",required=True)
    p.add_argument("--training",default="physiology_integrated_canonical_mixed_v1");p.add_argument("--cohort",default="physiology_canonical_geometry_v1")
    p.add_argument("--train-study-manifest");p.add_argument("--wandb",action="store_true")
    a=p.parse_args();folder,cohort=Path(a.evaluation),Path(a.cohort)
    marker=Path(a.completion_marker) if a.completion_marker else folder/f"{a.prefix}_manifest.json"
    if json.loads(marker.read_text())["state"]!="complete":raise ValueError("Regression reference waits for complete fixed model outputs")
    if a.prefix=="test":
        if not a.required_phase:raise ValueError("Held-out postprocessing requires the producer/report terminal receipt")
        terminal=json.loads((Path(a.required_phase)/"terminal.json").read_text())
        if terminal["status"]!="complete" or terminal["exit_code"]!=0 or terminal["timed_out"]:raise ValueError("Held-out producer/report has not genuinely succeeded")
    labels=cohort/"strict_labels.parquet"
    if sha(labels)!=LABEL_SHA:raise ValueError("Fixed continuous label bytes changed")
    training=json.loads((Path(a.training)/"manifest.json").read_text())
    train_rows=(pd.read_parquet(a.train_study_manifest,columns=["uid"]) if a.train_study_manifest else
                pd.read_parquet(cohort/"raw_study_rows.parquet",columns=["uid"],filters=[("Split","=","train")]))
    if hashlib.sha256("\n".join(train_rows.uid).encode()).hexdigest()!=training["train_uids_sha256"]:raise ValueError("Prior fitting rows differ from actual model training")
    # Predicate-filter before materializing a pandas table; validation/test
    # outcomes cannot contribute to the reference means.
    train=pd.read_parquet(labels,columns=["StudyInstanceUID","kind","value"],filters=[("StudyInstanceUID","in",train_rows.uid.tolist())])
    if len(train)!=training["train_pressure_rows"]:raise ValueError("Actual fixed training pressure rows changed")
    means=train.groupby("kind").value.mean().to_dict()
    scored=pd.read_parquet(folder/f"{a.prefix}_pressure_predictions.parquet")
    table=comparison_table(scored,means)
    out=Path(a.out);out.mkdir();table.to_csv(out/"continuous_prior_comparison.csv",index=False)
    shutil.copy2(__file__,out/"physiology_continuous_prior_source.py")
    audit=dict(state="complete",training_endpoint_means=means,training_rows=len(train),fixed_labels_sha256=LABEL_SHA,
               prediction_rows_sha256=sha(folder/f"{a.prefix}_pressure_predictions.parquet"),source_sha256=sha(__file__),
               both_endpoint_constants_defined_without_measured_modality=True,observed_endpoint_only_selects_scoring_output=True,
               prior_fit_uses_training_only=True,model_or_cohort_or_threshold_or_selection_changed=False,
               interpretation="Pooled r includes endpoint mean separation; assess FFR/iFR separately. Negative paired MAE delta favors the model.",
               constant_within_endpoint_prior_r_undefined=True,clinical_gates_claimed=False)
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(10,4))
    pos=np.arange(3);axes[0].bar(pos-.18,table.model_mae,.36,label="Image model");axes[0].bar(pos+.18,table.training_endpoint_mean_mae,.36,label="Training endpoint mean")
    axes[0].set(xticks=pos,xticklabels=table.subset,ylabel="Continuous pressure mean absolute error",title="Fixed model versus training-only reference");axes[0].legend(fontsize=8)
    axes[1].errorbar(pos,table.model_minus_prior_mae,yerr=[table.model_minus_prior_mae-table.paired_patient_delta_ci_low,table.paired_patient_delta_ci_high-table.model_minus_prior_mae],fmt="o",capsize=4)
    axes[1].axhline(0,color="gray",linestyle="--",linewidth=.8);axes[1].set(xticks=pos,xticklabels=table.subset,ylabel="Model MAE − reference MAE",title="95% paired patient-bootstrap intervals")
    figure.tight_layout();figure.savefig(out/"continuous_prior_mae.png",dpi=150);plt.close(figure)
    if a.wandb:
        import wandb
        url=(folder/"wandb_url.txt").read_text().strip();run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",id=url.rsplit("/",1)[-1],resume="must")
        run.log({"continuous_prior/comparison":wandb.Table(dataframe=table),"continuous_prior/mae":wandb.Image(str(out/"continuous_prior_mae.png"))})
        run.summary.update(dict(continuous_training_prior_control=True,continuous_prior_fit_on_training_only=True))
        artifact=wandb.Artifact(out.name+"-source",type="audit")
        for path in (out/"audit.json",out/"physiology_continuous_prior_source.py",out/"continuous_prior_comparison.csv"):artifact.add_file(str(path))
        run.log_artifact(artifact);run.finish()
    print(table.to_string(index=False))


if __name__=="__main__":main()
