"""CPU checks for cursor/optimizer/RNG recovery; synthetic data, no lineage claim."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch import nn

from physiology_resume import Checkpoints, augmentation_rng, study_order


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def model_optimizer():
    model=nn.Sequential(nn.Linear(3,8),nn.GELU(),nn.Dropout(.3),nn.Linear(8,1))
    return model,torch.optim.AdamW(model.parameters(),lr=.003)


def advance(model,optimizer,start,end):
    order=study_order(8,20261029,0)
    for cursor in range(start,end):
        uid=f"synthetic-{order[cursor]}"
        x=torch.tensor(augmentation_rng(20261029,0,uid).normal(size=3),dtype=torch.float32)
        x=x+float(np.random.normal(scale=.05))+random.random()*.01
        target=x.sum().detach()*.2
        loss=(model(x).squeeze()-target).square()/2
        loss.backward()
        if (cursor+1)%2==0:
            optimizer.step();optimizer.zero_grad(set_to_none=True)


def main():
    torch.set_num_threads(2)
    checks=[]
    seed(20261029)
    with tempfile.TemporaryDirectory(prefix="strict-pressure-resume-check-") as directory:
        expected={"dataset":"synthetic CPU fixture only","source":"resume helper check"}
        checkpoint=Checkpoints(directory,expected)
        model,optimizer=model_optimizer()
        advance(model,optimizer,0,4)
        checkpoint.save(model,optimizer,"cpu",0,4,{"notes":"synthetic checkpoint; no clinical/model-lineage assertion"})
        advance(model,optimizer,4,8)
        reference=copy.deepcopy(model.state_dict())
        reference_optimizer=copy.deepcopy(optimizer.state_dict())
        seed(887)
        recovered,opt=model_optimizer()
        state=checkpoint.load(recovered,opt,"cpu")
        assert state["epoch"]==0 and state["cursor"]==4
        advance(recovered,opt,4,8)
        assert all(torch.equal(reference[k],v) for k,v in recovered.state_dict().items())
        for param,values in reference_optimizer["state"].items():
            assert all(torch.equal(value,opt.state_dict()["state"][param][key]) for key,value in values.items())
        checks.append("Exact CPU model/AdamW recovery with dropout, NumPy and Python RNG after cursor4")
        mismatch=Checkpoints(directory,{"dataset":"changed synthetic fixture"})
        before=copy.deepcopy(recovered.state_dict())
        try:mismatch.load(recovered,opt,"cpu")
        except ValueError:pass
        else:raise AssertionError("Changed data fingerprint was accepted")
        assert all(torch.equal(before[k],v) for k,v in recovered.state_dict().items())
        checks.append("Data/source fingerprint mismatch rejected before changing model")
        checkpoint.save(recovered,opt,"cpu",0,6,{})
        checkpoint.save(recovered,opt,"cpu",1,0,{})
        assert len(list(checkpoint.root.glob("*.pt")))==2
        checks.append("Atomic pointer and two retained intermediate states")
        pointer=json.loads(checkpoint.pointer.read_text())
        path=checkpoint.root/pointer["checkpoint"]
        content=bytearray(path.read_bytes());content[0]^=1;path.write_bytes(content)
        try:checkpoint.load(recovered,opt,"cpu")
        except ValueError:pass
        else:raise AssertionError("Corrupt bytes passed committed SHA")
        checks.append("Corrupt checkpoint rejected by SHA before deserialization")
    a=augmentation_rng(42,3,"synthetic-case").normal(size=20)
    seed(8)
    b=augmentation_rng(42,3,"synthetic-case").normal(size=20)
    assert np.array_equal(a,b)
    assert study_order(25,42,3)==study_order(25,42,3)
    assert study_order(25,42,3)!=study_order(25,42,4)
    checks.append("Stateless augmentation and epoch sampler independent of worker/global RNG")
    result=dict(status="passed",checks=checks,passed=len(checks),gpu_used=False,
                full_production_resume_gpu_smoke_performed=False)
    Path("physiology_resume_checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
