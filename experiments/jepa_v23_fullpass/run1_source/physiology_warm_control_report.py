"""Score the single locked warm control only after exact full inference succeeds.

All pressure rows remain fixed. The measured endpoint selects one of two scores
already emitted for every study. Results cannot reselect a checkpoint/cohort.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

import physiology_warm_control as control

LABEL_SHA="967eb6a20424932bfaca3611654206db22d8216288a09bf4d9acb0e33ca19171"


def validated_outputs(evaluation,phase,protocol):
    root=Path(evaluation);terminal=json.loads((Path(phase)/"terminal.json").read_text())
    if terminal["status"]!="complete" or terminal["exit_code"]!=0 or terminal["timed_out"]:
        raise ValueError("The independent child.wait receipt must confirm terminal success before scoring")
    manifest=json.loads((root/"manifest.json").read_text())
    if (manifest["state"]!="complete" or manifest["engineering_smoke_only"]
            or manifest["protocol_sha256"]!=protocol["protocol_sha256"]
            or manifest["model_source_sha256"]!=protocol["source_sha256"] or manifest["required_studies"]!=3322):
        raise ValueError("Only the complete exact warm fixed-control producer may be scored")
    _,cases=control.shared.read_bags(protocol["raw_bags"],protocol["raw_bags_sha256"],3322)
    if manifest["studies"]!=cases:
        raise ValueError("Actual ordered control inputs differ from the fixed full3322union")
    path=root/"test_predictions.parquet"
    if control.sha(path)!=manifest["runtime"]["predictions_sha256"]:
        raise ValueError("Completed wide predictions changed")
    frame=pd.read_parquet(path);control.require_pressure(frame,protocol)
    if frame.index.astype(str).tolist()!=[str(c["StudyInstanceUID"]) for c in cases]:
        raise ValueError("Wide predictions changed fixed full-study coverage/order")
    audit=pd.read_csv(root/"pass_audit.csv")
    if (audit.StudyInstanceUID.astype(str).tolist()!=frame.index.astype(str).tolist()
            or audit.measured_encoder_calls.gt(2).any()):
        raise ValueError("Actual ordered study/call audit differs")
    return frame,manifest,cases


def score(a):
    protocol=control.read_protocol(a.protocol)
    frame,manifest,cases=validated_outputs(a.evaluation,a.phase,protocol)
    lock=json.loads(Path(a.selection_lock).read_text())
    if (lock["selection_lock_sha256"]!=manifest["selection_lock_sha256"]
            or lock["selected"]["checkpoint_sha256"]!=manifest["checkpoint_sha256"]):
        raise ValueError("Control checkpoint differs from the unchanged validation-only lock")
    cohort=Path(a.cohort);raw=Path(a.raw_protocol)
    raw_manifest=json.loads((raw/"manifest.json").read_text())
    if control.sha(cohort/"strict_labels.parquet")!=LABEL_SHA:
        raise ValueError("Canonical continuous pressure labels changed")
    if control.sha(raw/"test_studies.parquet")!=raw_manifest["cohorts"]["test"]["study_rows_sha256"]:
        raise ValueError("Fixed pressure-test membership changed")
    fixed=pd.read_parquet(raw/"test_studies.parquet",columns=["uid","patient_id_anon","files"])
    literal={str(c["StudyInstanceUID"]):c["FileNames"] for c in cases}
    if len(fixed)!=257 or fixed.patient_id_anon.nunique()!=254 or any(literal.get(str(r.uid))!=list(r.files) for r in fixed.itertuples()):
        raise ValueError("All257pressure test studies must retain their exact frozen videos")
    # No clinical label column is accessed before the full producer is verified.
    labels=pd.read_parquet(cohort/"strict_labels.parquet")
    test=labels[labels.Split.eq("test")].copy()
    if len(test)!=275 or set(test.StudyInstanceUID)!=set(fixed.uid) or test.patient_id_anon.nunique()!=254:
        raise ValueError("The complete fixed275measurements/257studies/254patients must be retained")
    training_manifest=json.loads((Path(a.training)/"manifest.json").read_text())
    train_rows=pd.read_parquet(cohort/"raw_study_rows.parquet",columns=["uid","Split"])
    train_uids=train_rows[train_rows.Split.eq("train")].uid
    import hashlib
    if hashlib.sha256("\n".join(train_uids).encode()).hexdigest()!=training_manifest["train_uids_sha256"]:
        raise ValueError("Modality-prior fitting is not bound to the original warm training cohort")
    training=labels[labels.StudyInstanceUID.isin(train_uids)]
    if len(training)!=1470:raise ValueError("Complete warm training pressure rows changed")
    probabilities=pd.DataFrame(dict(uid=frame.index,ffr=frame.ffr.to_numpy(),ifr=frame.ifr.to_numpy(),
                                    ffr_probability=expit(frame.ffr_logit.to_numpy()),ifr_probability=expit(frame.ifr_logit.to_numpy())))
    control.activate_runtime(protocol)
    from physiology_finetune_v2 import endpoint_rows,physiology_metrics,plot_pressure
    from physiology_geometry_cv import cluster_ci
    scored=endpoint_rows(probabilities,test)
    if len(scored)!=len(test):raise ValueError("Observed endpoint lookup silently removed a fixed measurement")
    expected=np.where(scored.kind.eq("FFR"),scored.value.le(.80),scored.value.le(.89))
    if not np.array_equal(expected,scored.abnormal.to_numpy()):raise ValueError("Pressure classification threshold changed")
    priors=training.groupby("kind").abnormal.mean().to_dict();scored["training_modality_prior"]=scored.kind.map(priors)
    metrics=physiology_metrics(scored,1000)
    rows=[]
    for name,q in (("all",scored),("FFR",scored[scored.kind.eq("FFR")]),("iFR",scored[scored.kind.eq("iFR")])):
        low,high=cluster_ci(q.abnormal.to_numpy(),q.pred.to_numpy(),q.patient_id_anon.to_numpy(),comparator=q.training_modality_prior.to_numpy())
        model_auc=float(roc_auc_score(q.abnormal,q.pred));prior_auc=float(roc_auc_score(q.abnormal,q.training_modality_prior))
        rows.append(dict(subset=name,measurements=len(q),patients=q.patient_id_anon.nunique(),model_auroc=model_auc,
                         modality_prior_auroc=prior_auc,model_minus_prior=model_auc-prior_auc,paired_delta_ci_low=low,paired_delta_ci_high=high))
    comparison=pd.DataFrame(rows)
    out=Path(a.out);out.mkdir()
    shutil.copy2(__file__,out/"physiology_warm_control_report_source.py")
    probabilities.to_parquet(out/"all3322_pressure_outputs.parquet",index=False)
    scored.to_parquet(out/"test_pressure_predictions.parquet",index=False)
    metrics.to_csv(out/"test_pressure_metrics.csv",index=False)
    comparison.to_csv(out/"test_modality_prior_comparison.csv",index=False)
    plot_pressure(scored,out,"test")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from physiology_raw_result_audit import patient_roc_band
    figure,axes=plt.subplots(1,3,figsize=(14,4.2))
    for ax,name in zip(axes,("all","FFR","iFR"),strict=True):
        q=scored if name=="all" else scored[scored.kind.eq(name)]
        x,y,_=roc_curve(q.abnormal,q.pred);grid,band,valid=patient_roc_band(q)
        m=metrics.set_index("subset").loc[name]
        ax.plot(x,y,label=f"AUC {m.auroc:.3f} ({m.ci_low:.3f}–{m.ci_high:.3f})")
        ax.fill_between(grid,band[0],band[1],alpha=.16);ax.plot([0,1],[0,1],"--",color="gray",linewidth=.7)
        ax.set(title=f"{name}: {len(q)} measurements / {q.patient_id_anon.nunique()} patients",xlabel="False positive rate",ylabel="True positive rate")
        ax.legend(fontsize=8);ax.text(.02,.97,f"{valid} canonical-patient bootstrap samples",transform=ax.transAxes,va="top",fontsize=8)
    figure.suptitle("Fixed warm-model control; selected only on raw validation")
    figure.tight_layout();figure.savefig(out/"test_roc_cis.png",dpi=150);plt.close(figure)
    report=dict(state="complete",experiment_role="predeclared_warm_model_control",producer_predictions_sha256=manifest["runtime"]["predictions_sha256"],
                producer_manifest_sha256=control.sha(Path(a.evaluation)/"manifest.json"),terminal_receipt_sha256=control.sha(Path(a.phase)/"terminal.json"),
                protocol_sha256=protocol["protocol_sha256"],checkpoint_sha256=manifest["checkpoint_sha256"],
                source_sha256=control.sha(__file__),all3322_both_endpoints_emitted=True,
                measurements=275,pressure_studies=257,pressure_patients=254,no_cohort_reduction=True,
                thresholds=dict(FFR=.80,iFR=.89),training_endpoint_priors=priors,
                selection_uses_raw_validation_only=True,no_checkpoint_or_eligibility_change_after_test=True,
                no_recorded_lad_pci_subset_secondary=True,verified_pre_pci_timing=False,wire_position_verified=False,
                strict_cv_scientifically_separate=True,ancestry_audit_complete=False,unresolved_ssl_videos=24,
                historical_ffr_0656_paired_baseline_available=False,combined_goal_certified=False,target_gates_claimed=False)
    control.write(out/"report_manifest.json",report)
    import wandb
    run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step5-physiology",job_type="fixed-warm-control-report",name=out.name,dir=str(out),config=report)
    run.log({"pressure/test_metrics":wandb.Table(dataframe=metrics),"pressure/training_modality_prior":wandb.Table(dataframe=comparison),
             "pressure/test_scatter":wandb.Image(str(out/"test_physiology.png")),"pressure/test_roc_cis":wandb.Image(str(out/"test_roc_cis.png"))})
    run.summary.update(report);(out/"wandb_url.txt").write_text(run.url+"\n");run.finish()
    print(metrics.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",required=True);p.add_argument("--selection-lock",required=True)
    p.add_argument("--evaluation",required=True);p.add_argument("--phase",required=True);p.add_argument("--out",required=True)
    p.add_argument("--cohort",default="physiology_canonical_geometry_v1");p.add_argument("--raw-protocol",default="physiology_raw_input_protocol_v2")
    p.add_argument("--training",default="physiology_integrated_canonical_mixed_v1");p.add_argument("--wait",action="store_true")
    a=p.parse_args()
    if a.wait:
        while True:
            path=Path(a.phase)/"terminal.json"
            if path.exists():
                terminal=json.loads(path.read_text())
                if terminal["status"]=="failed":raise RuntimeError("Warm producer failed; no clinical test scoring was performed")
                if terminal["status"]=="complete":break
            time.sleep(15)
    score(a)


if __name__=="__main__":main()
