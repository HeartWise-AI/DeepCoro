"""Reuse the existing physiology GPU allocation for raw validation after train.

This watcher is CPU-only while the current training process is active. It never
launches CV or test inference. Once training completes, it validates every saved
epoch on the frozen classifier-free raw input manifest and records one selected
model. An earlier separately allocated raw-val result is reused via --resume.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-out",default="physiology_integrated_canonical_mixed_v1")
    p.add_argument("--cohort",default="physiology_canonical_geometry_v1")
    p.add_argument("--protocol",default="physiology_raw_input_protocol_v1")
    p.add_argument("--out",default="physiology_raw_validation_v1")
    p.add_argument("--device",default="cuda:2");p.add_argument("--memory-gb",type=float,default=8)
    args=p.parse_args();out=Path(args.out);out.mkdir(exist_ok=True)
    state=dict(status="waiting_for_existing_training_allocation",started_utc=now(),device=args.device,memory_gb=args.memory_gb,
               training_out=args.training_out,protocol=args.protocol,test_inference=False,full_cv_launch=False)
    (out/"watcher_state.json").write_text(json.dumps(state,indent=2)+"\n")
    while True:
        path=Path(args.training_out)/"process.json"
        if path.exists():
            training=json.loads(path.read_text())
            if training["status"]=="failed":
                state.update(status="blocked_by_training_failure",training_process=training);break
            if training["status"]=="complete":
                state.update(status="raw_validation_running",training_completed_utc=now())
                (out/"watcher_state.json").write_text(json.dumps(state,indent=2)+"\n")
                shared=["--training-out",args.training_out,"--cohort",args.cohort,"--protocol",args.protocol,
                        "--out",args.out,"--epochs","0,1,2","--device",args.device,"--memory-gb",str(args.memory_gb),"--wandb"]
                for phase in ("evaluate","select"):
                    cmd=[sys.executable,"physiology_raw_input_protocol.py",phase,*shared]
                    if phase=="evaluate":cmd.append("--resume")
                    with (out/f"{phase}_watch.log").open("w") as stream:
                        result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
                    if result.returncode:
                        state.update(status="failed",phase=phase,exit_code=result.returncode,ended_utc=now());break
                else:
                    state.update(status="complete",ended_utc=now(),selected_checkpoint=str(out/"raw_selected.pt"))
                break
        time.sleep(30)
    (out/"watcher_state.json").write_text(json.dumps(state,indent=2)+"\n")
    print(json.dumps(state,indent=2),flush=True)
    if state["status"]!="complete":sys.exit(1)


if __name__=="__main__":main()
