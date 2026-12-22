"""Full real-bundle CPU equivalence of the discarded-initializer workaround."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from physiology_constructor_guard import guarded_load


def seed():
    torch.manual_seed(20261029);np.random.seed(20261029);random.seed(20261029)


def rng():
    return torch.get_rng_state().clone(),np.random.get_state(),random.getstate()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--snapshot",required=True);p.add_argument("--out",required=True)
    p.add_argument("--fresh",required=True);p.add_argument("--selected",required=True);a=p.parse_args()
    source=Path(a.snapshot);sys.path[:0]=[str(source/"step3"),str(source/"echojepa")]
    from physiology_strict_resumable import load_integrated
    from src.utils import tensors
    torch.set_num_threads(4);records=[];original=tensors._no_grad_trunc_normal_
    # First-use imports inside the real architecture may consume Python's RNG.
    # Warm both shared construction/import paths before controlled comparisons.
    warm,_,_=load_integrated(a.selected,"cpu",train_blocks=0,reset_head=False,geometry_dim=38)
    del warm;gc.collect()
    for reset,checkpoint in [(False,a.selected),(True,a.fresh)]:
        seed();start=time.monotonic();reference,cfg,_=load_integrated(checkpoint,"cpu",train_blocks=1 if reset else 0,reset_head=reset,geometry_dim=38);reference_rng=rng()
        seed();guarded,guarded_cfg,payload=guarded_load(load_integrated,checkpoint,"cpu",train_blocks=1 if reset else 0,reset_head=reset,geometry_dim=38);guarded_rng=rng()
        left,right=reference.state_dict(),guarded.state_dict();mismatches=[k for k,v in left.items() if not torch.equal(v,right[k])]
        cpu_rng_equal=torch.equal(reference_rng[0],guarded_rng[0]);numpy_equal=(reference_rng[1][0]==guarded_rng[1][0] and np.array_equal(reference_rng[1][1],guarded_rng[1][1]) and reference_rng[1][2:]==guarded_rng[1][2:]);python_equal=reference_rng[2]==guarded_rng[2]
        diagnostic=dict(reset_fresh_pressure_head=reset,mismatched_tensors=mismatches,config_equal=cfg==guarded_cfg,torch_cpu_rng_equal=cpu_rng_equal,numpy_rng_equal=numpy_equal,python_rng_equal=python_equal,guard_audit=payload["lineage"]["runtime_checkpoint_constructor_guard"])
        print(json.dumps(diagnostic),flush=True)
        assert not mismatches and cfg==guarded_cfg and cpu_rng_equal and numpy_equal and python_equal
        assert tensors._no_grad_trunc_normal_ is original
        record=dict(reset_fresh_pressure_head=reset,full_real_bundle_tensors_compared=len(left),all_model_tensors_bitwise_equal=True,
                    torch_cpu_rng_equal=cpu_rng_equal,numpy_rng_equal=numpy_equal,python_rng_equal=python_equal,
                    original_initializer_restored=True,guard_calls=payload["lineage"]["runtime_checkpoint_constructor_guard"],seconds=time.monotonic()-start)
        if not reset:
            reference.eval();guarded.eval();clip=torch.linspace(0,1,16*64*64).reshape(16,64,64)
            outputs=[];calls=[]
            with torch.inference_mode():
                for model in [reference,guarded]:
                    measured=[];handle=model.enc.register_forward_hook(lambda *_:measured.append(1))
                    result=model([clip],full_res=32,crop_res=32,max_full_views=12,crops_per_group=1);handle.remove()
                    vector=torch.cat([result["severity"].float(),result["binary_probability"].float(),*[v.reshape(-1).float() for v in result["physiology"].values()]])
                    outputs.append(vector);calls.append(len(measured))
            assert torch.equal(outputs[0],outputs[1]) and max(calls)<=2
            record.update(tiny_raw_study_all40_outputs_bitwise_equal=True,actual_encoder_calls=calls)
        records.append(record);print(json.dumps(record),flush=True);del reference,guarded,left,right;gc.collect()
    out=Path(a.out);out.mkdir();(out/"checks.json").write_text(json.dumps(dict(passed=True,gpu_used=False,records=records),indent=2)+"\n")


if __name__=="__main__":main()
