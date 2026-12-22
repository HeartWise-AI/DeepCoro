"""Watch the exact existing trainer, then reuse its GPU for frozen raw val only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def start_ticks(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def write(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-out", default="physiology_integrated_canonical_mixed_v1")
    p.add_argument("--cohort", default="physiology_canonical_geometry_v1")
    p.add_argument("--protocol", default="physiology_raw_input_protocol_v2")
    p.add_argument("--out", default="physiology_raw_validation_v2")
    p.add_argument("--trainer-pid", type=int, default=1809325)
    p.add_argument("--trainer-start-ticks", required=True)
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--memory-gb", type=float, default=8)
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(exist_ok=True)
    lock = open(out / "watcher.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("This exact raw-validation output already has a watcher")
    manifest = json.loads((Path(a.protocol) / "manifest.json").read_text())
    assert manifest["state"] == "complete" and manifest["runtime_refill_allowed"] is False
    runner = Path(manifest["execution_snapshot"]) / "step3/physiology_raw_protocol_v2.py"
    state = dict(status="waiting_for_existing_training_allocation", watcher_pid=os.getpid(), started_utc=timestamp(),
                 trainer_pid=a.trainer_pid, trainer_start_ticks=a.trainer_start_ticks,
                 device=a.device, memory_gb=a.memory_gb, training_out=str(Path(a.training_out).resolve()),
                 protocol=str(Path(a.protocol).resolve()), test_inference=False, full_cv_launch=False,
                 source_runner=str(runner), argv=sys.argv)
    write(out / "watcher_state.json", state)
    while True:
        process = json.loads((Path(a.training_out) / "process.json").read_text())
        identity = start_ticks(a.trainer_pid)
        if process["status"] == "complete":
            if identity is not None:
                raise RuntimeError("Trainer reports completion before its original PID terminates")
            state.update(status="raw_validation_running", training_completed_utc=timestamp())
            write(out / "watcher_state.json", state)
            common = ["--training-out", str(Path(a.training_out).resolve()), "--cohort", str(Path(a.cohort).resolve()),
                      "--protocol", str(Path(a.protocol).resolve()), "--out", str(out), "--epochs", "0,1,2",
                      "--device", a.device, "--memory-gb", str(a.memory_gb), "--wandb"]
            for phase in ("evaluate", "select"):
                command = [sys.executable, str(runner), phase, *common]
                if phase == "evaluate":
                    command.append("--resume")
                with open(out / f"{phase}_watch.log", "w") as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    state.update(status="failed", phase=phase, exit_code=result.returncode, ended_utc=timestamp())
                    break
            else:
                state.update(status="complete", ended_utc=timestamp(), selected_checkpoint=str(out / "raw_selected.pt"))
            break
        if process["status"] == "failed":
            state.update(status="blocked_by_training_failure", training_process=process)
            break
        if identity != a.trainer_start_ticks:
            state.update(status="trainer_identity_terminated_without_completion", ended_utc=timestamp())
            break
        time.sleep(30)
    write(out / "watcher_state.json", state)
    print(json.dumps(state, indent=2), flush=True)
    if state["status"] != "complete":
        sys.exit(1)


if __name__ == "__main__":
    main()
