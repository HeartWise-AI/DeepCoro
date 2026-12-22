"""Skip discarded inverse-CDF initialization before a full checkpoint restore.

EchoJEPA's native CPU erfinv_ initializer has crashed before checkpoint loading.
The complete saved state replaces these temporary tensors. Retain precisely the
original uniform RNG draws, while omitting only the discarded deterministic
transform. Restore the original initializer before any model forward.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import math
from pathlib import Path
import hashlib

import torch


def source_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@contextmanager
def discarded_initializer_guard():
    module=importlib.import_module("src.utils.tensors")
    original=module._no_grad_trunc_normal_
    audit=dict(skipped_inverse_cdf_calls=0,uniform_elements_drawn=0,non_cpu_tensors_seen=False)
    def retain_uniform_draws(tensor,mean,std,a,b):
        if tensor.device.type!="cpu":
            audit["non_cpu_tensors_seen"]=True
            raise RuntimeError("The checkpoint constructor guard is restricted to temporary CPU tensors")
        lower=(1.+math.erf(((a-mean)/std)/math.sqrt(2.)))/2.
        upper=(1.+math.erf(((b-mean)/std)/math.sqrt(2.)))/2.
        with torch.no_grad():tensor.uniform_(2*lower-1,2*upper-1)
        audit["skipped_inverse_cdf_calls"]+=1;audit["uniform_elements_drawn"]+=tensor.numel()
        return tensor
    module._no_grad_trunc_normal_=retain_uniform_draws
    try:yield audit
    finally:module._no_grad_trunc_normal_=original


def guarded_load(loader,*args,**kwargs):
    if not args and not kwargs.get("checkpoint"):
        raise ValueError("A self-contained full checkpoint is required")
    with discarded_initializer_guard() as audit:
        model,config,payload=loader(*args,**kwargs)
    if not payload.get("state_dict") or not payload.get("groups"):
        raise ValueError("Constructor guard requires a complete study-model bundle")
    # The original loader performs strict=True state restoration before it
    # returns. Fresh pressure-head reinitialization remains original code and
    # consumes the unchanged RNG stream after the retained uniform draws.
    metadata=dict(source_sha256=source_sha(),mode="discarded_inverse_cdf_math_only",uniform_rng_draws_preserved=True,
                  original_initializer_restored_before_forward=True,full_checkpoint_strict_load_by_original_loader=True,**audit)
    payload={**payload,"lineage":{**payload["lineage"],"runtime_checkpoint_constructor_guard":metadata}}
    return model,config,payload
