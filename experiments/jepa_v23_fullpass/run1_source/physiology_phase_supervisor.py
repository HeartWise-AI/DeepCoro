"""Detached phase supervisor committing exact child exit status independently."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def ticks(pid):
    try:return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except FileNotFoundError:return None


def write(path,data):
    temp=Path(str(path)+".tmp");temp.write_text(json.dumps(data,indent=2)+"\n");temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--spec",required=True);a=p.parse_args()
    spec=json.loads(Path(a.spec).read_text());record=Path(spec["record"])
    lock=open(str(record)+".lock","w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(status="running",supervisor_pid=os.getpid(),supervisor_start_ticks=ticks(os.getpid()),
               started_utc=datetime.now(timezone.utc).isoformat(),command=spec["command"])
    child=None;cancelled={"signal":None,"when":None};start=time.monotonic()
    def stop(sig,frame):
        cancelled.update(signal=sig,when=time.monotonic())
        if child is not None and child.poll() is None:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    with open(spec["log"],"a") as log:
        child=subprocess.Popen(spec["command"],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state.update(child_pid=child.pid,child_start_ticks=ticks(child.pid));write(record,state)
        timed_out=False
        while child.poll() is None:
            if time.monotonic()-start>spec["timeout_seconds"] and cancelled["signal"] is None:
                timed_out=True;stop(signal.SIGTERM,None)
            if cancelled["when"] is not None and time.monotonic()-cancelled["when"]>10:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            time.sleep(.1)
        code=child.wait()
    state.update(status="complete" if code==0 and not timed_out and cancelled["signal"] is None else "failed",
                 exit_code=code,timed_out=timed_out,signal=cancelled["signal"],seconds=time.monotonic()-start,
                 ended_utc=datetime.now(timezone.utc).isoformat())
    write(record,state)
    if state["status"]!="complete":raise SystemExit(1)


if __name__=="__main__":main()
