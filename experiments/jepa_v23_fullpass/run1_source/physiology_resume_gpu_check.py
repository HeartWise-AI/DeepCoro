"""Bounded real-trainer interruption/recovery check on frozen smoke cases."""
from __future__ import annotations

from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from physiology_raw_protocol_v2 import make_execution_snapshot,sha,write_json


def main():
    out=Path("physiology_strict_resume_integration_v1").resolve();out.mkdir()
    prior=Path("physiology_strict_smoke_v1").resolve()
    shutil.copytree(prior/"inputs",out/"inputs")
    shutil.copy2(prior/"input_protocol.json",out/"input_protocol.json")
    old=json.loads((prior/"launch_plan.json").read_text())
    snapshot,_=make_execution_snapshot(out)
    argv=old["command"].copy();argv[1]=str(snapshot/"step3/physiology_strict_resumable.py")
    for flag,value in [("--out",str(out/"fit")),("--split-dir",str(out/"inputs")),("--input-protocol-manifest",str(out/"input_protocol.json"))]:
        argv[argv.index(flag)+1]=value
    argv += ["--checkpoint-every-updates","1"]
    free=int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
    if free<18*1024:raise RuntimeError("Insufficient immediate capacity for cap16")
    env=os.environ.copy();env["PYTHONPATH"]=os.pathsep.join([str(snapshot/"step3"),str(snapshot/"echojepa")])
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):env[key]="4"
    state=dict(status="running",started_utc=datetime.now(timezone.utc).isoformat(),supervisor_pid=os.getpid(),
               argv=argv,source_hashes_sha256=sha(out/"execution_source_hashes.json"),wall_budget_seconds=300,
               initial_free_mib=free,reserved_test_used=False,outer_patients_used=False)
    write_json(out/"process.json",state);start=time.monotonic()
    child=None
    try:
        with open(out/"interrupted_phase.log","w") as log:
            child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            state["first_pid"]=child.pid;write_json(out/"process.json",state)
            pointer=out/"fit/resume_states/latest.json"
            while child.poll() is None:
                if time.monotonic()-start>150:raise RuntimeError("No committed first-update checkpoint within bounded check")
                if pointer.exists():
                    mark=json.loads(pointer.read_text())
                    if mark["epoch"]==0 and mark["cursor"]==4:
                        state["interrupted_checkpoint"]=mark
                        os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=15);break
                time.sleep(.05)
            else:raise RuntimeError("Trainer exited before the controlled interruption")
        remaining=300-(time.monotonic()-start)
        with open(out/"resumed_phase.log","w") as log:
            child=subprocess.Popen(argv+["--resume-latest"],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            state["resumed_pid"]=child.pid;write_json(out/"process.json",state)
            code=child.wait(timeout=remaining)
        if code:raise RuntimeError(f"Real trainer resume exited{code}")
        recovery=json.loads((out/"fit/resume_states/last_recovery_audit.json").read_text())
        assert recovery["cursor"]==4 and recovery["epoch"]==0
        assert all(recovery[k] for k in ("model_tensors_exact","optimizer_tensors_and_groups_exact","torch_cpu_rng_exact","selected_cuda_rng_exact"))
        import pandas as pd
        timing=pd.read_csv(out/"fit/training_timings.csv")
        assert timing.step.tolist()==list(range(8)) and timing.actual_study_encoder_calls.eq(2).all()
        assert (out/"fit/training_complete.json").exists()
        state.update(status="complete",wall_seconds=time.monotonic()-start,recovery=recovery,
                     all8case_cursors_once=True,model_accuracy_claimed=False,
                     wandb=(out/"fit/wandb_url.txt").read_text().strip())
    except Exception as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        state.update(status="failed",error_type=type(error).__name__,error=str(error),wall_seconds=time.monotonic()-start)
        raise
    finally:
        write_json(out/"process.json",state)
        print(json.dumps(state,indent=2),flush=True)


if __name__=="__main__":main()
