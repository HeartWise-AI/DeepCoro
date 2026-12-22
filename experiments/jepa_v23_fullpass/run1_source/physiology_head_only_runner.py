"""Explicit, externally bounded execution of a future frozen-body head stage.

No work is launched by importing this module or preparing a plan. Each explicit
launch binds the immutable plan and caps the cumulative elapsed wall time across
terminal attempts. Interrupted fitting resumes from a committed epoch boundary.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+".tmp");temporary.write_text(json.dumps(value,indent=2)+"\n");temporary.replace(path)


def ticks(pid):
    try:return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except FileNotFoundError:return None


def remaining_budget(root,limit):
    """An unresolved receipt never grants another allocation."""
    spent=0.
    for folder in sorted(Path(root).glob("attempt_*")):
        phase=folder/"terminal.json"
        if not phase.exists():
            if (folder/"spec.json").exists():
                raise RuntimeError("A staged launch lacks a terminal receipt; its allocation cannot be assumed free")
            continue
        receipt=json.loads(phase.read_text())
        if receipt["status"] not in ("complete","failed"):
            raise RuntimeError("A stage attempt lacks a terminal child.wait receipt; no duplicate or unaccounted retry")
        spent+=float(receipt["seconds"])
    remaining=float(limit)-spent
    if remaining<=0:raise TimeoutError("The cumulative stage budget is exhausted")
    return remaining,spent


def launch(a):
    plan_root=Path(a.plan).resolve();plan_path=plan_root/"plan.json";plan=json.loads(plan_path.read_text())
    source=Path(plan["source"])
    if sha(source/"source_manifest.json")!=plan["source_sha256"]:
        raise ValueError("Frozen head-only source manifest changed")
    for rel,digest in json.loads((source/"source_manifest.json").read_text()).items():
        if sha(source/rel)!=digest:raise ValueError("Frozen head-only implementation changed")
    if sha(__file__)!=json.loads((source/"source_manifest.json").read_text())["step3/physiology_head_only_runner.py"]:
        raise ValueError("Runner differs from the immutable head-only plan")
    out=Path(a.out).resolve();phases=Path(str(out)+"_phases");phases.mkdir(exist_ok=True)
    lock=open(phases/"launch.lock","a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (phases/"active.json").exists():
        prior=json.loads((phases/"active.json").read_text())
        if ticks(prior["supervisor_pid"])==prior["supervisor_start_ticks"]:
            raise RuntimeError("The previous stage supervisor is still live")
        if not Path(prior["terminal_receipt"]).exists():raise RuntimeError("Previous stage lacks its authentic exit receipt")
    budget_key="extraction_budget" if a.stage=="extract" else "head_training_budget"
    config=plan[budget_key];limit=config["proposed_external_cumulative_wall_limit_seconds"]
    remaining,spent=remaining_budget(phases,limit)
    if remaining<=11:raise TimeoutError("Insufficient remaining wall budget after reserving supervisor termination grace")
    attempt=phases/f"attempt_{len(list(phases.glob('attempt_*'))):03d}";attempt.mkdir()
    command=[sys.executable,str(source/"step3/physiology_head_only.py"),a.stage,"--plan",str(plan_root),"--out",str(out),
             "--cohort",str(Path(a.cohort).resolve()),"--device",a.device,"--memory-gb",str(config["proposed_memory_cap_gib"])]
    if a.stage=="extract":
        if not a.body_run:raise ValueError("Extraction requires the independently completed selected main-body run")
        observer=json.loads((Path(a.body_run)/"finalization_observer_state.json").read_text())
        if observer["state"]!="reporting_complete":raise ValueError("Main-body selection is not independently finalized")
        command.extend(["--body-run",str(Path(a.body_run).resolve())])
    else:
        if not a.cache:raise ValueError("Head fitting requires a complete bound own-feature cache")
        if json.loads((Path(a.cache)/"manifest.json").read_text())["state"]!="complete":raise ValueError("Feature cache is incomplete")
        command.extend(["--cache",str(Path(a.cache).resolve())])
    binding=dict(plan_sha256=sha(plan_path),source_sha256=plan["source_sha256"],stage=a.stage,output=str(out),
                 command=command,cumulative_limit_seconds=limit,memory_cap_gib=config["proposed_memory_cap_gib"])
    path=phases/"reproducibility_manifest.json"
    if path.exists() and json.loads(path.read_text())!=binding:raise ValueError("Stage resume plan/source/data/output arguments changed")
    write(path,binding)
    spec=dict(command=command,record=str(attempt/"terminal.json"),log=str(attempt/"worker.log"),timeout_seconds=remaining-11)
    write(attempt/"spec.json",spec)
    supervisor=source/"step3/physiology_phase_supervisor.py"
    env=os.environ.copy();env["PYTHONPATH"]=os.pathsep.join([str(source/"step3"),str(source/"echojepa")]);env["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
    with (attempt/"supervisor.log").open("a") as log:
        process=subprocess.Popen([sys.executable,str(supervisor),"--spec",str(attempt/"spec.json")],stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True,env=env)
    active=dict(supervisor_pid=process.pid,supervisor_start_ticks=ticks(process.pid),terminal_receipt=str(attempt/"terminal.json"),
                supervisor_source_sha256=sha(supervisor),spec_sha256=sha(attempt/"spec.json"),
                cumulative_spent_before_launch_seconds=spent,remaining_external_seconds=remaining,**binding)
    write(phases/"active.json",active);write(attempt/"launch.json",active)
    print(json.dumps(active,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("extract","train"))
    parser.add_argument("--plan",required=True);parser.add_argument("--out",required=True);parser.add_argument("--body-run");parser.add_argument("--cache")
    parser.add_argument("--cohort",default="physiology_canonical_geometry_v1");parser.add_argument("--device",default="cuda:2")
    launch(parser.parse_args())
