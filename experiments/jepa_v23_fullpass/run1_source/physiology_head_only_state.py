"""Atomic epoch-boundary recovery for the frozen-body pressure head only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""):h.update(block)
    return h.hexdigest()


def save(path,head,optimizer,bindings,progress,device):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(schema="deepcoro.frozen-body-head-resume.v1",bindings=bindings,progress=progress,
                 head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
                 optimizer=optimizer.state_dict(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                 torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None)
    committed=path.with_name(f"{path.stem}_epoch_{progress['next_epoch']:03d}_{time.time_ns()}{path.suffix}")
    temporary=committed.with_suffix(committed.suffix+".tmp");torch.save(payload,temporary);temporary.replace(committed)
    pointer=path.with_suffix(path.suffix+".json");value=dict(schema=payload["schema"],checkpoint=committed.name,sha256=sha(committed),next_epoch=progress["next_epoch"])
    temporary=pointer.with_suffix(pointer.suffix+".tmp");temporary.write_text(json.dumps(value,indent=2)+"\n");temporary.replace(pointer)
    for old in sorted(path.parent.glob(path.stem+"_epoch_*"+path.suffix))[:-2]:old.unlink()


def restore(path,head,optimizer,bindings,device):
    path=Path(path);pointer=json.loads(path.with_suffix(path.suffix+".json").read_text())
    committed=path.parent/pointer["checkpoint"]
    if committed.parent!=path.parent or sha(committed)!=pointer["sha256"]:
        raise ValueError("Head-only resume checkpoint is corrupt")
    state=torch.load(committed,map_location="cpu",weights_only=False)
    if state["schema"]!="deepcoro.frozen-body-head-resume.v1" or state["bindings"]!=bindings:
        raise ValueError("Head-only source/body/data/recipe changed")
    head.load_state_dict(state["head"],strict=True);optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"]);torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:torch.cuda.set_rng_state(state["cuda_rng"],device)
    return state["progress"]
