"""CPU-only committed strict-CV summary, figures and W&B after all folds finish."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve

from physiology_raw_protocol_v2 import sha,write_json
from physiology_geometry_cv import cluster_ci
from physiology_raw_result_audit import patient_roc_band


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cv",default="physiology_strict_cv_resumable_v3")
    a=p.parse_args();out=Path(a.cv).resolve()
    lock=open(out/"summary_watch.lock","w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    expected=sha(out/"manifest.json")
    state=dict(status="waiting_for_complete_cv",pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
               manifest_sha256=expected,gpu_used=False)
    write_json(out/"summary_watch.json",state)
    while True:
        assert sha(out/"manifest.json")==expected
        process=json.loads((out/"process.json").read_text())
        if process["status"]=="complete" and (out/"complete.json").exists():break
        if process["status"] in ("failed_resumable","interrupted_resumable"):
            state["status"]="waiting_for_immutable_cv_recovery";write_json(out/"summary_watch.json",state)
        time.sleep(30)
    complete=json.loads((out/"complete.json").read_text())
    assert sha(out/"oof_all18_and_dual_pressure.parquet")==complete["oof_predictions_sha256"]
    q=pd.read_parquet(out/"oof_pressure_predictions.parquet")
    wide=pd.read_parquet(out/"oof_all18_and_dual_pressure.parquet")
    assert len(q)==302 and q.patient_id_anon.nunique()==266 and wide.index.is_unique and len(wide)==283
    for i in range(5):
        for phase in ("fit","outer","endpoint_audit"):
            records=sorted((out/f"phase_records/fold{i}_{phase}").glob("attempt_*_terminal.json"))
            terminal=json.loads(records[-1].read_text());assert terminal["status"]=="complete" and terminal["exit_code"]==0
    metrics=pd.read_csv(out/"oof_metrics.csv");comparison=[]
    for kind in ("all","FFR","iFR"):
        z=q if kind=="all" else q[q.kind.eq(kind)]
        y,s,b,pid=z.abnormal.to_numpy(),z.pred.to_numpy(),z.modality_prior.to_numpy(),z.patient_id_anon.to_numpy()
        low,high=cluster_ci(y,s,pid,comparator=b)
        comparison.append(dict(endpoint=kind,measurements=len(z),patients=z.patient_id_anon.nunique(),
                               model_auroc=roc_auc_score(y,s),fold_training_modality_prior_auroc=roc_auc_score(y,b),
                               paired_model_minus_prior=roc_auc_score(y,s)-roc_auc_score(y,b),delta_low=low,delta_high=high))
    comparison=pd.DataFrame(comparison);comparison.to_csv(out/"oof_modality_prior_comparison.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.3))
    for ax,kind in zip(axes,("all","FFR","iFR")):
        z=q if kind=="all" else q[q.kind.eq(kind)];m=metrics[metrics.subset.eq(kind)].iloc[0]
        x,y,_=roc_curve(z.abnormal,z.pred);grid,band,n=patient_roc_band(z)
        ax.plot(x,y,label=f"AUC{m.auroc:.3f} (95% CI{m.ci_low:.3f}–{m.ci_high:.3f})")
        ax.fill_between(grid,band[0],band[1],alpha=.15);ax.plot([0,1],[0,1],"--",color="gray",lw=.7)
        ax.set(title=f"{kind}: {len(z)} measurements",xlabel="False positive rate",ylabel="True positive rate");ax.legend(fontsize=8)
    fig.suptitle("Patient-grouped strict control: out-of-fold ROC and pointwise 95% patient-bootstrap bands")
    fig.tight_layout();fig.savefig(out/"oof_roc_cis.png",dpi=150);plt.close(fig)
    # All18 outputs come from the same fold-specific checkpoint as pressure.
    from integrated_study import metrics as stenosis_metrics
    from integrated_model import ALL_SEGMENTS
    cases=pd.concat([pd.read_parquet(out/f"fold_{i}/outer_studies.parquet") for i in range(5)],ignore_index=True)
    sm=stenosis_metrics(wide,cases,ALL_SEGMENTS,bootstraps=1000,seed=20261029)
    pd.DataFrame(sm).to_csv(out/"oof_all18_metrics.csv",index=False)
    aucs=sm.auroc.to_numpy(float);macro=float(aucs.mean()) if np.isfinite(aucs).all() else None
    summary=dict(state="complete",control_only=True,outer_studies=283,outer_patients=266,pressure_rows=302,
                 fixed_test_evaluated=False,inference_ensemble=False,one_selected_checkpoint_per_outer_fold=True,
                 one_common_checkpoint_for_all_oof_patients=False,pooled_auroc_selects_inner_epoch=True,
                 historical_ffr_baseline_direct_replication=False,ffr_gate_certified=False,
                 combined_final_model_gate_certified=False,all18_macro_auroc=macro,
                 all18_macro_missing_support=int((~np.isfinite(aucs)).sum()),pressure_timing_verified=False,
                 wire_position_verified=False,ancestry_audit_complete=False,unresolved_ssl_videos=24,
                 input_manifest_sha256=expected,wide_predictions_sha256=sha(out/"oof_all18_and_dual_pressure.parquet"))
    write_json(out/"summary.json",summary)
    import wandb
    run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step5-physiology",name=out.name+"-oof-summary",config=summary)
    run.log({"pressure/metrics":wandb.Table(dataframe=metrics),"pressure/prior_control":wandb.Table(dataframe=comparison),
             "pressure/roc_cis":wandb.Image(str(out/"oof_roc_cis.png")),"pressure/scatter":wandb.Image(str(out/"oof_physiology.png")),
             "stenosis/all18_metrics":wandb.Table(dataframe=pd.DataFrame(sm))})
    run.summary.update(summary);(out/"summary_wandb_url.txt").write_text(run.url+"\n");run.finish()
    state.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),wandb=run.url)
    write_json(out/"summary_watch.json",state);print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
