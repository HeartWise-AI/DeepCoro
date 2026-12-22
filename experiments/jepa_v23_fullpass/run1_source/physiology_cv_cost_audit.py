"""Read-only native phase wall-time accounting; no utilization assumptions."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ticks(pid):
    try:return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except FileNotFoundError:return None


def audit(root,now):
    rows=[];unresolved=[]
    for path in sorted((root/"phase_records").glob("*/*_terminal.json")):
        record=json.loads(path.read_text());command=record["command"]
        if "--device" not in command:continue
        device=command[command.index("--device")+1]
        if not device.startswith("cuda:"):continue
        state=record["status"]
        if state=="running":
            supervisor_live=ticks(record["supervisor_pid"])==record["supervisor_start_ticks"]
            child_live=ticks(record["child_pid"])==record["child_start_ticks"]
            if not supervisor_live or not child_live:
                unresolved.append(dict(path=str(path),supervisor_live=supervisor_live,child_live=child_live));continue
            seconds=(now-datetime.fromisoformat(record["started_utc"])).total_seconds()
            category="currently_running"
        else:
            seconds=record["seconds"];category="completed_successfully" if state=="complete" and record["exit_code"]==0 else "failed_or_canceled"
        if seconds<0:raise ValueError("Negative phase duration")
        rows.append(dict(path=str(path),sha256=sha(path),device=device,category=category,seconds=seconds,
                         status=state,child_pid=record["child_pid"],native_exit_code=record.get("exit_code"),
                         source_entrypoints=[c for c in command if c.endswith(".py")]))
    total=sum(row["seconds"] for row in rows)
    return dict(asof_utc=now.isoformat(),scope="Sum of CUDA-stage native-supervisor reserved wall intervals, including startup/I/O/calibration/checkpointing and failed/canceled attempts; not measured GPU utilization or energy.",
                stage_wall_hours=total/3600,category_hours={k:sum(row["seconds"] for row in rows if row["category"]==k)/3600 for k in ("completed_successfully","failed_or_canceled","currently_running")},
                device_hours={d:sum(row["seconds"] for row in rows if row["device"]==d)/3600 for d in sorted({row["device"] for row in rows})},
                failed_or_canceled_wall_includes_retained_committed_training=True,
                original_projection_gpu_hours=22,projection_is_observed_runtime=False,unresolved_phase_records=unresolved,
                rows=rows,includes_auxiliary_training_within_stage=True,includes_separate_preparation_and_smokes=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cv",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    report=audit(Path(a.cv).resolve(),datetime.now(timezone.utc));out=Path(a.out);out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)


if __name__=="__main__":main()
