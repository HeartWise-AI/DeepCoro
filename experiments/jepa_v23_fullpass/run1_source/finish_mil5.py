"""Observe the already-running crop experiment and evaluate after successful exit.

This never restarts or kills a trainer. Linux PID start times prevent PID reuse
from being mistaken for the original job. Completion needs a successful exit
record AND all expected artifacts, not the launch script's unconditional DONE.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from experiment_protocol import write_json_atomic


def identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        # comm can contain whitespace/parentheses; fields after the last ')' start at state.
        fields = stat[stat.rfind(")") + 2:].split()
        return {"start_ticks": fields[19], "state": fields[0],
                "command": Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()}
    except FileNotFoundError:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pids", nargs=4, type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--cohort-manifest")
    p.add_argument("--cohort-sha256")
    p.add_argument("--resume", action="store_true", help="Resume a stopped observer with the same original process identities")
    a = p.parse_args()
    state_path = a.out.with_name(a.out.name + "_watch.json")
    lock = state_path.with_suffix(".lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another observer already holds this experiment lock")
    run_names = [f"ft_mil5_{letter}" for letter in "abcd"]
    if state_path.exists() and not a.resume:
        raise FileExistsError(f"{state_path} already exists; do not create duplicate evaluators")
    if a.resume:
        prior = json.loads(state_path.read_text())
        if prior.get("status") != "watching":
            raise RuntimeError("Resume only a stopped watcher; inspect evaluation or failure states manually")
        records = prior["jobs"]
        if [(r["pid"], r["run"]) for r in records] != list(zip(a.pids, run_names)):
            raise RuntimeError("Resume process identities differ from the original observer")
        old_observer = prior.get("observer", {})
        old_live = identity(old_observer.get("pid", -1))
        if old_live is not None and old_live["start_ticks"] == old_observer.get("start_ticks") and old_live["state"] != "Z":
            raise RuntimeError("Previous observer is still live; never restart on an observation timeout")
    else:
        records = []
        for pid, name in zip(a.pids, run_names):
            observed = identity(pid)
            if observed is None or f"--out {name}" not in observed["command"]:
                raise RuntimeError(f"PID {pid} is not the expected live trainer {name}; inspect it before starting a new observer")
            records.append({"pid": pid, "run": name, **observed})
    observer = {"pid": os.getpid(), "start_ticks": identity(os.getpid())["start_ticks"]}
    protocol = {"cohort_manifest": a.cohort_manifest, "cohort_sha256": a.cohort_sha256}
    if a.resume and prior.get("protocol") not in (None, protocol):
        raise RuntimeError("Observer resume would change the frozen evaluation protocol")
    def save(payload):
        write_json_atomic(state_path, {**payload, "observer": observer, "protocol": protocol})
    save({"status": "watching", "jobs": records})
    print("Observing existing jobs", [(x["pid"], x["run"]) for x in records], flush=True)
    while True:
        states = []
        for record in records:
            current = identity(record["pid"])
            live = current is not None and current["start_ticks"] == record["start_ticks"] and current["state"] != "Z"
            states.append({**record, "live": live})
        save({"status": "watching", "observed_at": time.time(), "jobs": states})
        if not any(x["live"] for x in states):
            break
        time.sleep(max(1, min(a.interval, 60)))
    # Shell parents may need a moment to append the exit line after process exit.
    failures = []
    for record in records:
        log = Path("../step2/logs") / (record["run"] + ".log")
        text = log.read_text() if log.exists() else ""
        exits = re.findall(r"^EXIT (\d+)\s*$", text, flags=re.MULTILINE)
        if not exits:
            for _ in range(10):
                time.sleep(1)
                text = log.read_text() if log.exists() else ""
                exits = re.findall(r"^EXIT (\d+)\s*$", text, flags=re.MULTILINE)
                if exits:
                    break
        required = ("best.pt", "val_video_preds.parquet", "test_video_preds.parquet", "test_metrics.csv")
        missing = [name for name in required if not (Path(record["run"]) / name).exists()]
        if not exits or exits[-1] != "0" or missing:
            failures.append({"run": record["run"], "exit_records": exits, "missing": missing})
    if failures:
        save({"status": "training_failed", "jobs": states, "failures": failures})
        raise RuntimeError(f"Experiments need inspection: {failures}")
    save({"status": "evaluating", "jobs": states})
    command = [sys.executable, "evaluate_study.py", "--runs", *run_names, "--out", str(a.out), "--bootstrap", "1000"]
    if a.cohort_manifest:
        command.extend(["--cohort-manifest", a.cohort_manifest])
        if a.cohort_sha256:
            command.extend(["--cohort-sha256", a.cohort_sha256])
    if a.wandb:
        command.append("--wandb")
    result = subprocess.run(command)
    save({"status": "complete" if result.returncode == 0 else "evaluation_failed",
          "jobs": states, "evaluation_exit": result.returncode})
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
