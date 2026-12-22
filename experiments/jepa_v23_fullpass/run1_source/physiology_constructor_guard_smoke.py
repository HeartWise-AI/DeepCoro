"""TRAIN-only original/guarded full-study parity under an external 300s cap."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np
import torch

from physiology_constructor_guard import guarded_load,source_sha


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vector(result):
    return torch.cat([result["severity"].float(),result["binary_probability"].float(),
                      *[result["physiology"][k].reshape(-1).float() for k in ("ffr","ifr","ffr_logit","ifr_logit")]]).cpu()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot","checkpoint","bags","bags-sha256","cpu-checks","out"):p.add_argument("--"+name,required=True)
    p.add_argument("--device",default="cuda:1");a=p.parse_args()
    started=time.monotonic();out=Path(a.out);out.mkdir(exist_ok=False)
    snapshot=Path(a.snapshot).resolve();sys.path[:0]=[str(snapshot/"step3"),str(snapshot/"echojepa")]
    from physiology_strict_resumable import load_integrated,forward
    from integrated_data import load_video_clip
    from integrated_cache import memory_limit
    if sha(a.bags)!=a.bags_sha256:raise ValueError("Frozen TRAIN bag bytes changed")
    proof=json.loads(Path(a.cpu_checks).read_text())
    assert proof["passed"] and not proof["gpu_used"]
    payload=json.loads(Path(a.bags).read_text());assert payload["split"]=="train" and len(payload["studies"])==4
    cases=payload["studies"];assert [len(c["FileNames"]) for c in cases]==[1,3,6,12]
    torch.set_num_threads(4);torch.manual_seed(20261029);np.random.seed(20261029)
    # Original constructor executes before CUDA initialization; the new guarded
    # constructor will execute after CUDA initialization, the failing setting.
    if torch.cuda.is_initialized():raise RuntimeError("Reference constructor must precede CUDA initialization")
    reference,config,_=load_integrated(a.checkpoint,"cpu",train_blocks=0,reset_head=False,geometry_dim=38)
    reference.eval();memory_limit(a.device,16)
    clips=[[load_video_clip(f) for f in c["FileNames"]] for c in cases]
    args=SimpleNamespace(device=a.device,full_res=224,crop_res=224,max_views=12,crops_per_group=1)
    import wandb
    run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step5-physiology",name=out.name,
                  job_type="constructor-recovery-train-parity",dir=str(out),
                  config=dict(engineering_only=True,split="train",clinical_outcomes_read=False,
                              source_sha256=sha(__file__),guard_sha256=source_sha(),checkpoint_sha256=sha(a.checkpoint),
                              snapshot_manifest_sha256=sha(snapshot.parent/"execution_source_hashes.json"),
                              train_bags_sha256=sha(a.bags),cpu_equivalence_sha256=sha(a.cpu_checks),
                              external_budget_seconds=300,memory_cap_gib=16,original_learning_source_unchanged=True))
    (out/"wandb_url.txt").write_text(run.url+"\n")
    baseline=[];reference=reference.to(a.device)
    with torch.inference_mode():
        for x in clips:
            r=forward(reference,x,args);baseline.append((vector(r),int(r["actual_study_encoder_calls"])))
    reference=reference.cpu();del reference;gc.collect();torch.cuda.empty_cache()
    model,guard_config,bundle=guarded_load(load_integrated,a.checkpoint,a.device,train_blocks=0,reset_head=False,geometry_dim=38)
    model.eval();assert config==guard_config;records=[]
    with torch.inference_mode():
        for index,(case,x,(expected,old_calls)) in enumerate(zip(cases,clips,baseline,strict=True)):
            tick=time.monotonic();result=forward(model,x,args);actual=vector(result)
            exact=torch.equal(expected,actual);calls=int(result["actual_study_encoder_calls"])
            assert actual.shape==(40,) and bool(torch.isfinite(actual).all()) and exact and calls==old_calls and calls<=2
            records.append(dict(study_sha256=hashlib.sha256(case["StudyInstanceUID"].encode()).hexdigest(),
                                views=len(x),own_mask_crops=len(result["crop_specs"]),actual_encoder_calls=calls,
                                all40_outputs_bitwise_equal=exact,seconds=time.monotonic()-tick))
            frame=x[0][0].cpu().numpy();labels=result["mask_logits"][0,0].argmax(0).cpu().numpy()
            import cv2
            image=cv2.resize(frame,(labels.shape[1],labels.shape[0]))
            run.log({f"train_case_{index}":wandb.Image(image,masks={"own_anatomy":{"mask_data":labels}},caption=f"TRAIN engineering case {index}; {len(x)} views; {calls} encoder calls")})
    report=dict(state="complete",engineering_only=True,clinical_outcomes_read=False,split="train",required_cases=4,
                all40_outputs_bitwise_equal=True,actual_encoder_calls_max=max(r["actual_encoder_calls"] for r in records),
                guard_constructed_after_cuda_init=True,cpu_equivalence_sha256=sha(a.cpu_checks),guard_sha256=source_sha(),
                source_sha256=sha(__file__),checkpoint_sha256=sha(a.checkpoint),train_bags_sha256=sha(a.bags),
                constructor_guard=bundle["lineage"]["runtime_checkpoint_constructor_guard"],records=records,
                peak_allocated_gib=torch.cuda.max_memory_allocated(a.device)/1024**3,seconds=time.monotonic()-started,
                wandb_url=run.url)
    (out/"parity.json").write_text(json.dumps(report,indent=2)+"\n");run.summary.update(report);run.finish()
    print(json.dumps(report),flush=True)


if __name__=="__main__":main()
