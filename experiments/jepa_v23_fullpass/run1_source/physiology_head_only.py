"""Later controlled pressure adaptation of a completed selected v2 body.

Only this new pressure head is fitted. Cached features/geometry are a training
optimization; the exported model contains the unchanged image/segmentation/all18
body and a new head, and deployment recomputes its own features in <=2 passes.
No command selects a main-body checkpoint or evaluates reserved test studies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import random
import time

import numpy as np
import pandas as pd
import torch

from integrated_data import StudyClips,one_study,sha256_file
from integrated_inputs import with_frozen_input_bags
from integrated_model import ALL_SEGMENTS
from integrated_multilayer import BUNDLE_SCHEMA
from physiology_head import PhysiologyHead,physiology_loss
from physiology_mask_geometry import mask_geometry_vector
from physiology_multilayer import load_pressure_model
from physiology_finetune_v2 import endpoint_rows,physiology_metrics,plot_pressure
from physiology_raw_protocol_v2 import COHORT_SHA,write_json

SCHEMA="deepcoro.frozen_body_pressure_features.v1"


def body_fingerprint(payload):
    """Pressure tensors are excluded; every body tensor and architecture field binds."""
    h=hashlib.sha256(json.dumps({k:payload.get(k) for k in ("groups","decoder_width","bundle_schema","block_indices_zero_based")},sort_keys=True).encode())
    for key,value in sorted(payload["state_dict"].items()):
        if key.startswith("physiology_head."):continue
        x=value.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def selected_body(run):
    root=Path(run).resolve()
    observer=root/"finalization_observer_state.json"
    if not observer.exists() or json.loads(observer.read_text()).get("state")!="reporting_complete":
        raise RuntimeError("Main v2 body is not terminal and independently finalized; no extraction or body selection is permitted")
    from finish_integrated_resumable import verify_completed
    config,progress,manifest,failure=verify_completed(root)
    checkpoint=root/"best.pt"
    source=json.loads((root/"source/snapshot_manifest.json").read_text())["files"]
    # These actual imported inference implementations must equal the selected
    # body's immutable versions. A changed working tree cannot silently change
    # the promised unchanged stenosis outputs.
    here=Path(__file__).resolve().parent
    for name in ("integrated_data.py","integrated_model.py","integrated_multilayer.py","physiology_head.py",
                 "physiology_mask_geometry.py","measurements_centreline.py"):
        if source.get(name)!=sha256_file(here/name):raise ValueError(f"Selected-body inference source differs: {name}")
    frozen_echo=here.parent/"echojepa"
    for relative,expected in source.items():
        if relative.startswith("echojepa/"):
            path=frozen_echo/relative.removeprefix("echojepa/")
            if not path.exists() or sha256_file(path)!=expected:
                raise ValueError(f"Selected-body encoder implementation differs: {relative}")
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True)
    if payload.get("bundle_schema")!=BUNDLE_SCHEMA or tuple(payload["groups"])!=ALL_SEGMENTS:
        raise ValueError("This controlled option requires the selected all18 multi-layer body")
    return checkpoint,payload,dict(checkpoint_sha256=manifest["checkpoint_sha256"],
                body_fingerprint=body_fingerprint(payload),selected_epoch=progress["best_epoch"],
                body_selection_criterion="Parent's completed four-distal raw-validation criterion; never pressure outcomes",
                source_snapshot_sha256=config["source_snapshot_sha256"],main_run=str(root))


def plan(a):
    out=Path(a.out);out.mkdir()
    cohort=Path(a.cohort);labels=pd.read_parquet(cohort/"strict_labels.parquet")
    rows=pd.read_parquet(cohort/"raw_study_rows.parquet")
    counts={}
    for split in ("train","val"):
        q=rows[rows.Split.eq(split)].reset_index(drop=True)
        q,audit=with_frozen_input_bags(q,Path(a.raw_bags)/f"{split}_bags.json",12,COHORT_SHA)
        q.to_parquet(out/f"{split}_studies.parquet",index=False)
        counts[split]=dict(studies=len(q),patients=q.patient_id_anon.nunique(),videos=int(q.files.map(len).sum()),
                           rows_sha256=sha256_file(out/f"{split}_studies.parquet"),raw_bag_binding=audit)
    tr=pd.read_parquet(out/"train_studies.parquet");va=pd.read_parquet(out/"val_studies.parquet")
    assert not set(tr.patient_id_anon)&set(va.patient_id_anon)
    protocol=dict(state="prepared_no_gpu_or_body_selection",mode="pressure_head_only_frozen_selected_v2_body",
                  canonical_cohort_sha256=COHORT_SHA,pressure_labels_sha256=sha256_file(cohort/"strict_labels.parquet"),
                  cohorts=counts,geometry_dim=38,geometry_source_sha256=sha256_file(Path(__file__).parent/"physiology_mask_geometry.py"),
                  encoder_pass_limit=2,max_views=12,full_res=224,crop_res=224,crops_per_group=1,
                  feature_dtype="float32 storage of exact returned values; restore original feature dtype before the pressure head",
                  head=dict(feature_dim=6144,geometry_dim=38,hidden_dim=256,dropout=.35,group_indices=[5,6,7,8,9,10]),
                  training=dict(epochs=100,batch_size=64,lr=.001,weight_decay=.01,ffr_weight=1.,ifr_aux_weight=.25,seed=20261029),
                  threshold_ffr=.80,threshold_ifr=.89,selection="maximum pooled validation AUROC; earliest epoch tie-break",
                  pressure_endpoint_reports=["FFR","iFR","pooled","training modality-prior reference"],
                  normalization="All unique training-study own geometry only; never validation",
                  both_endpoints_emitted_without_measured_modality=True,body_trainable=False,
                  all36_stenosis_outputs_body_fingerprint_bound=True,strict_cv_scientifically_separate=True,
                  ancestry_limitation="Main body may have used pressure-val patients' stenosis in model selection; this is head-only conditional validation, not strict whole-model patient CV",
                  pressure_timing_verified=False,wire_position_verified=False,clinical_gates_claimed=False,
                  extraction_budget=dict(studies=counts["train"]["studies"]+counts["val"]["studies"],
                      estimated_gpu_minutes=65,proposed_memory_cap_gib=12,cache_megabytes_upper=200,
                      proposed_external_cumulative_wall_limit_seconds=3900),
                  head_training_budget=dict(estimated_gpu_minutes=5,proposed_memory_cap_gib=2,
                      proposed_external_cumulative_wall_limit_seconds=300,optimizer_resume="atomic epoch-boundary head/AdamW/Python/NumPy/CPU/CUDA RNG; replay only uncommitted epoch"),
                  body_checkpoint_chosen=False,reserved_test_evaluated=False)
    source=out/"source";step=source/"step3";step.mkdir(parents=True)
    for path in Path(__file__).resolve().parent.glob("*.py"):
        shutil.copy2(path,step/path.name)
    echo=Path("/volume/EchoJEPA")
    for path in (echo/"src").rglob("*.py"):
        dest=source/"echojepa"/path.relative_to(echo);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    source_hashes={str(p.relative_to(source)):sha256_file(p) for p in sorted(source.rglob("*.py"))}
    write_json(source/"source_manifest.json",source_hashes)
    protocol.update(source=str(source.resolve()),source_sha256=sha256_file(source/"source_manifest.json"),
                    entrypoint_sha256=sha256_file(step/"physiology_head_only.py"))
    write_json(out/"plan.json",protocol);print(json.dumps(protocol,indent=2))


def frozen_plan(root):
    root=Path(root);protocol=json.loads((root/"plan.json").read_text());source=Path(protocol["source"])
    if (sha256_file(source/"source_manifest.json")!=protocol["source_sha256"]
            or Path(__file__).resolve()!=source/"step3/physiology_head_only.py"
            or sha256_file(__file__)!=protocol["entrypoint_sha256"]):
        raise ValueError("Execute the immutable head-only plan source with its frozen PYTHONPATH")
    for rel,expected in json.loads((source/"source_manifest.json").read_text()).items():
        if sha256_file(source/rel)!=expected:raise ValueError(f"Frozen head-only source changed: {rel}")
    for name in ("integrated_model","integrated_multilayer","integrated_data","physiology_head","physiology_mask_geometry"):
        if Path(sys.modules[name].__file__).resolve().parent!=source/"step3":
            raise ValueError("A mutable-worktree inference module is already loaded")
    return protocol


def weighted_pressure_loss(outputs,value,is_ffr,ifr_weight=.25):
    total=sum(v.sum()*0 for v in outputs.values())
    for flag,weight in ((True,1.),(False,ifr_weight)):
        mask=is_ffr.eq(flag)
        if mask.any():total=total+weight*physiology_loss({k:v[mask] for k,v in outputs.items()},value[mask],is_ffr[mask])
    return total


def validate_cache_plan(train_rows,val_rows,cache,protocol,plan_root):
    root=Path(plan_root)
    if cache["plan_sha256"]!=sha256_file(root/"plan.json") or cache["geometry_source_sha256"]!=protocol["geometry_source_sha256"]:
        raise ValueError("Feature cache belongs to a different fixed data/geometry plan")
    for split,observed in (("train",train_rows),("val",val_rows)):
        path=root/f"{split}_studies.parquet"
        if sha256_file(path)!=protocol["cohorts"][split]["rows_sha256"]:
            raise ValueError("Fixed pressure-head cohort bytes changed")
        expected=pd.read_parquet(path)
        if (observed.uid.tolist()!=expected.uid.tolist()
                or observed.patient.tolist()!=expected.patient_id_anon.tolist()):
            raise ValueError("Feature cache lacks the exact complete fixed study/patient order")
    if set(train_rows.patient)&set(val_rows.patient):
        raise ValueError("Pressure-head fitting and validation share canonical patients")


@torch.inference_mode()
def extract(a):
    if not a.body_run:raise ValueError("A completed parent-selected --body-run is required")
    protocol=frozen_plan(a.plan)
    checkpoint,payload,body=selected_body(a.body_run)
    out=Path(a.out);out.mkdir(exist_ok=True);(out/"studies").mkdir(exist_ok=True)
    binding=dict(schema=SCHEMA,body=body,plan_sha256=sha256_file(Path(a.plan)/"plan.json"),geometry_source_sha256=protocol["geometry_source_sha256"])
    if (out/"binding.json").exists() and json.loads((out/"binding.json").read_text())!=binding:
        raise ValueError("Cache body/data/geometry changed; use a new cache directory")
    write_json(out/"binding.json",binding)
    import wandb
    run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step5-physiology",name=out.name,
                   job_type="frozen-body-own-feature-extraction",dir=str(out),
                   config=dict(binding=binding,body_frozen=True,reserved_test_evaluated=False))
    (out/"wandb_url.txt").write_text(run.url+"\n")
    from integrated_cache import memory_limit
    memory_limit(a.device,a.memory_gb);torch.set_num_threads(4)
    model,cfg,_=load_pressure_model(checkpoint,device=a.device,train_blocks=0,reset_pressure_head=True,geometry_dim=38,train_severity_heads=False)
    for p in model.parameters():p.requires_grad_(False)
    model.physiology_head=None;model.eval();start=time.monotonic();records=[]
    for split in ("train","val"):
        rows=pd.read_parquet(Path(a.plan)/f"{split}_studies.parquet")
        assert sha256_file(Path(a.plan)/f"{split}_studies.parquet")==protocol["cohorts"][split]["rows_sha256"]
        dataset=StudyClips(rows,ALL_SEGMENTS,max_views=12)
        for i in range(len(dataset)):
            row=rows.iloc[i];path=out/"studies"/(hashlib.sha256(str(row.uid).encode()).hexdigest()+".pt")
            if path.exists():
                saved=torch.load(path,map_location="cpu",weights_only=False)
                assert saved["uid"]==row.uid and saved["binding"]==binding and saved["files"]==list(row.files)
            else:
                sample=dataset[i];calls=[];hook=model.enc.register_forward_hook(lambda *_:calls.append(1))
                try:
                    with torch.autocast("cuda",dtype=torch.bfloat16) if a.device.startswith("cuda") else torch.no_grad():
                        result=model(sample["clips"],full_res=224,crop_res=224,max_full_views=12,crops_per_group=1)
                finally:hook.remove()
                assert len(calls)<=2 and len(calls)==result["encoder_passes"]
                geometry=mask_geometry_vector(result["mask_logits"]).cpu().float()[0]
                saved=dict(uid=row.uid,patient=row.patient_id_anon,Split=split,binding=binding,files=list(row.files),
                           features=result["study_features"].float().cpu(),feature_dtype=str(result["study_features"].dtype),geometry=geometry,
                           stenosis=torch.stack((result["severity"].float(),result["binary_probability"].float()),1).cpu(),
                           measured_encoder_calls=len(calls),video_provenance=sample["video_provenance"])
                tmp=Path(str(path)+".tmp");torch.save(saved,tmp);tmp.replace(path)
                if not (out/"own_masks.png").exists():
                    from integrated_study import study_mask_image
                    study_mask_image(result,sample["clips"][0],out/"own_masks.png")
                    run.log({"own_masks":wandb.Image(str(out/"own_masks.png"))})
            records.append(dict(uid=row.uid,Split=split,file=str(path.resolve()),sha256=sha256_file(path)))
            if i%25==0:print(json.dumps(dict(split=split,completed=i+1,studies=len(rows),seconds=time.monotonic()-start)),flush=True)
    manifest=dict(state="complete",**binding,records=records,geometry_dim=38,body_frozen=True,
                  no_inference_feature_cache_dependency=True,reserved_test_evaluated=False,seconds=time.monotonic()-start)
    write_json(out/"manifest.json",manifest)
    run.summary.update(dict(studies=len(records),body_frozen=True,seconds=manifest["seconds"],reserved_test_evaluated=False))
    run.finish()


def load_cache(cache,split):
    root=Path(cache);m=json.loads((root/"manifest.json").read_text());assert m["state"]=="complete" and m["schema"]==SCHEMA
    rows=[];features=[];geometry=[];dtypes=[]
    for r in m["records"]:
        if r["Split"]!=split:continue
        assert sha256_file(r["file"])==r["sha256"]
        q=torch.load(r["file"],map_location="cpu",weights_only=False)
        assert q["binding"]["body"]==m["body"] and q["uid"]==r["uid"] and q["Split"]==split
        assert q["binding"]["plan_sha256"]==m["plan_sha256"]
        rows.append(dict(uid=q["uid"],patient=q["patient"]));features.append(q["features"]);geometry.append(q["geometry"])
        dtypes.append(q["feature_dtype"])
    if len(set(dtypes))!=1 or dtypes[0] not in ("torch.float32","torch.bfloat16","torch.float16"):
        raise ValueError("Cached original model feature dtypes differ or are unsupported")
    dtype=getattr(torch,dtypes[0].split(".")[1])
    frame=pd.DataFrame(rows)
    if frame.uid.duplicated().any():raise ValueError("Duplicate cached study")
    return frame,torch.stack(features).to(dtype),torch.stack(geometry),m


@torch.inference_mode()
def head_predictions(head,features,geometry,rows,device):
    head.eval();records=[]
    for i,row in rows.iterrows():
        with torch.autocast("cuda",dtype=torch.bfloat16) if str(device).startswith("cuda") else torch.no_grad():
            q=head(features[i:i+1].to(device),geometry[i:i+1].to(device))
        records.append(dict(uid=row.uid,ffr=float(q["ffr"][0]),ifr=float(q["ifr"][0]),
                            ffr_probability=float(q["ffr_logit"][0].sigmoid()),ifr_probability=float(q["ifr_logit"][0].sigmoid())))
    return pd.DataFrame(records)


def train(a):
    protocol=frozen_plan(a.plan);tr,x,g,cache=load_cache(a.cache,"train");va,vx,vg,_=load_cache(a.cache,"val")
    validate_cache_plan(tr,va,cache,protocol,a.plan)
    labels=pd.read_parquet(Path(a.cohort)/"strict_labels.parquet");assert sha256_file(Path(a.cohort)/"strict_labels.parquet")==protocol["pressure_labels_sha256"]
    target=labels[labels.StudyInstanceUID.isin(tr.uid)].copy();validation=labels[labels.StudyInstanceUID.isin(va.uid)].copy()
    assert not set(tr.patient)&set(va.patient)
    cfg=protocol["head"];recipe=protocol["training"];torch.set_num_threads(4);torch.manual_seed(recipe["seed"])
    random.seed(recipe["seed"]);np.random.seed(recipe["seed"])
    from integrated_cache import memory_limit
    memory_limit(a.device,a.memory_gb)
    head=PhysiologyHead(**cfg).to(a.device);head.set_geometry_normalization(g)
    with torch.no_grad():
        head.net[-1].weight.zero_()
        for i,kind in enumerate(("FFR","iFR")):
            q=target[target.kind.eq(kind)];mean=np.clip(q.value.mean()/1.05,.01,.99);prior=np.clip(q.abnormal.mean(),.01,.99)
            head.net[-1].bias[i]=float(np.log(mean/(1-mean)));head.net[-1].bias[i+2]=float(np.log(prior/(1-prior)))
    indices=target.StudyInstanceUID.map({u:i for i,u in enumerate(tr.uid)}).to_numpy(int)
    values=torch.tensor(target.value.to_numpy(float),dtype=torch.float32,device=a.device);kind=torch.tensor(target.kind.eq("FFR").to_numpy(),device=a.device)
    x,g=x.to(a.device),g.to(a.device);optimizer=torch.optim.AdamW(head.parameters(),lr=recipe["lr"],weight_decay=recipe["weight_decay"])
    out=Path(a.out);out.mkdir(exist_ok=True);best=-np.inf;history=[]
    if (out/"head_only_manifest.json").exists():raise FileExistsError("Completed head-only output is immutable")
    binding=dict(plan_sha256=sha256_file(Path(a.plan)/"plan.json"),source_sha256=protocol["source_sha256"],
                 cache_manifest_sha256=sha256_file(Path(a.cache)/"manifest.json"),body=cache["body"],
                 strict_labels_sha256=protocol["pressure_labels_sha256"],head=cfg,training=recipe,
                 normalization="all unique training-study geometry only",body_parameters_optimized=False)
    if (out/"reproducibility_manifest.json").exists() and json.loads((out/"reproducibility_manifest.json").read_text())!=binding:
        raise ValueError("Head-only recovery source/body/cache/data/recipe changed")
    write_json(out/"reproducibility_manifest.json",binding)
    from physiology_head_only_state import save as save_state,restore as restore_state
    resume_path=out/"resume_state.pt"
    progress=dict(next_epoch=0,best_score=-np.inf,history=[],best_head=None,best_scored=None,best_metrics=None)
    if resume_path.with_suffix(".pt.json").exists():
        progress=restore_state(resume_path,head,optimizer,binding,a.device)
    best=progress["best_score"];history=progress["history"]
    import wandb
    prior_url=(out/"wandb_url.txt").read_text().strip() if (out/"wandb_url.txt").exists() else None
    run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step5-physiology",name=out.name,
                   id=prior_url.rsplit("/",1)[-1] if prior_url else None,resume="allow" if prior_url else None,
                   config=dict(protocol=protocol,body=cache["body"],head_only=True,body_updated=False,inference_feature_cache_required=False))
    (out/"wandb_url.txt").write_text(run.url+"\n")
    # Logging initialization can consume process RNG. Restore again immediately
    # before the next training phase, after that external bookkeeping.
    if resume_path.with_suffix(".pt.json").exists():
        progress=restore_state(resume_path,head,optimizer,binding,a.device)
        best=progress["best_score"];history=progress["history"]
    if not resume_path.with_suffix(".pt.json").exists():save_state(resume_path,head,optimizer,binding,progress,a.device)
    if progress["best_head"] is not None:
        torch.save(progress["best_head"],out/"selected_head.pt")
        progress["best_scored"].to_parquet(out/"selected_val_pressure.parquet",index=False)
        progress["best_metrics"].to_csv(out/"selected_val_metrics.csv",index=False)
    for epoch in range(progress["next_epoch"],recipe["epochs"]):
        head.train();order=torch.randperm(len(target));losses=[]
        for idx in order.split(recipe["batch_size"]):
            j=idx.to(a.device);study=torch.tensor(indices[idx.numpy()],device=a.device)
            with torch.autocast("cuda",dtype=torch.bfloat16) if a.device.startswith("cuda") else torch.enable_grad():
                pred=head(x[study],g[study]);loss=weighted_pressure_loss(pred,values[j],kind[j],recipe["ifr_aux_weight"])
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite head-only loss")
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
        pred=head_predictions(head,vx,vg,va,a.device);scored=endpoint_rows(pred,validation);metrics=physiology_metrics(scored)
        score=float(metrics.loc[metrics.subset.eq("all"),"auroc"].iloc[0]);history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),val_auroc=score))
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in head.state_dict().items()},config=cfg,epoch=epoch,cache_binding=cache["body"]),out/f"head_epoch_{epoch:03d}.pt")
        if score>best:
            best=score;best_head=dict(state_dict={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},config=cfg,epoch=epoch,cache_binding=cache["body"])
            torch.save(best_head,out/"selected_head.pt")
            scored.to_parquet(out/"selected_val_pressure.parquet",index=False);metrics.to_csv(out/"selected_val_metrics.csv",index=False)
            progress.update(best_head=best_head,best_scored=scored.copy(),best_metrics=metrics.copy())
        scored.to_parquet(out/f"head_epoch_{epoch:03d}_val_predictions.parquet",index=False)
        metrics.to_csv(out/f"head_epoch_{epoch:03d}_val_metrics.csv",index=False)
        pd.DataFrame(history).to_csv(out/"history.csv",index=False);run.log(history[-1])
        progress.update(next_epoch=epoch+1,best_score=best,history=history)
        save_state(resume_path,head,optimizer,binding,progress,a.device)
    selected=torch.load(out/"selected_head.pt",map_location="cpu",weights_only=False)
    _,payload,body=selected_body(cache["body"]["main_run"]);assert body==cache["body"]
    original=body_fingerprint(payload);state={k:v for k,v in payload["state_dict"].items() if not k.startswith("physiology_head.")}
    state.update({"physiology_head."+k:v for k,v in selected["state_dict"].items()})
    combined={**payload,"state_dict":state,"physiology":cfg,"target_gates_claimed":False,
              "pressure_head_only":dict(body=body,cache_manifest_sha256=sha256_file(Path(a.cache)/"manifest.json"),
                   protocol_sha256=sha256_file(Path(a.plan)/"plan.json"),selected_head_epoch=selected["epoch"],
                   body_frozen=True,train_only_geometry_normalization=True,reserved_test_evaluated=False,
                   inference_feature_cache_dependency=False,pressure_timing_verified=False)}
    assert body_fingerprint(combined)==original
    tmp=out/"combined_model.pt.tmp";torch.save(combined,tmp);tmp.replace(out/"combined_model.pt")
    scored=pd.read_parquet(out/"selected_val_pressure.parquet");metrics=physiology_metrics(scored,1000);metrics.to_csv(out/"selected_val_metrics_with_cis.csv",index=False)
    from physiology_geometry_cv import cluster_ci
    from sklearn.metrics import roc_auc_score
    priors=target.groupby("kind").abnormal.mean().to_dict();scored["training_modality_prior"]=scored.kind.map(priors)
    prior_rows=[]
    for name,q in (("all",scored),("FFR",scored[scored.kind.eq("FFR")]),("iFR",scored[scored.kind.eq("iFR")])):
        low,high=cluster_ci(q.abnormal.to_numpy(),q.pred.to_numpy(),q.patient_id_anon.to_numpy(),comparator=q.training_modality_prior.to_numpy())
        prior_rows.append(dict(subset=name,model_auc=roc_auc_score(q.abnormal,q.pred),prior_auc=roc_auc_score(q.abnormal,q.training_modality_prior),
                               delta_low=low,delta_high=high))
    prior_table=pd.DataFrame(prior_rows);prior_table.to_csv(out/"training_modality_prior_comparison.csv",index=False)
    plot_pressure(scored,out,"selected_val");run.log({"validation":wandb.Table(dataframe=metrics),"pressure":wandb.Image(str(out/"selected_val_physiology.png"))})
    run.log({"training_modality_prior_comparison":wandb.Table(dataframe=prior_table)})
    summary=dict(state="complete",body_fingerprint_unchanged=True,body_checkpoint_sha256=body["checkpoint_sha256"],
                 combined_model_sha256=sha256_file(out/"combined_model.pt"),selected_head_epoch=selected["epoch"],
                 body_updated=False,all36_stenosis_body_tensors_unchanged=True,validation_only_choice=True,
                 raw_36_output_bitwise_verification_pending=True,clinical_gate_claimed=False,reserved_test_evaluated=False)
    write_json(out/"head_only_manifest.json",summary);run.summary.update(summary);run.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("command",choices=("plan","extract","train"))
    p.add_argument("--out",required=True);p.add_argument("--plan",default="physiology_head_only_plan_v1");p.add_argument("--cache")
    p.add_argument("--body-run");p.add_argument("--cohort",default="physiology_canonical_geometry_v1")
    p.add_argument("--raw-bags",default="../cohorts/raw_trainval_readable_cap12_v3")
    p.add_argument("--device",default="cuda:2");p.add_argument("--memory-gb",type=float,default=12)
    a=p.parse_args();{"plan":plan,"extract":extract,"train":train}[a.command](a)
