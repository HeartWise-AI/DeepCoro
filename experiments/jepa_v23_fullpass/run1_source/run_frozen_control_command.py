"""Detached child supervisor with source guards and observed native receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for value in iter(lambda:stream.read(8 << 20), b""):
            h.update(value)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text())
    root = job_path.parent
    if (root/"terminal.json").exists():
        raise FileExistsError("A supervised command result is immutable")
    for path, digest in job["file_guards"].items():
        if sha(path) != digest:
            raise ValueError("A frozen command input/source changed before launch")
    started, timed_out = time.monotonic(), False
    environment = dict(os.environ, **job["environment"])
    with (root/"output.log").open("a") as log:
        process = subprocess.Popen(job["command"], cwd=job["cwd"], env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        raw = Path(f"/proc/{process.pid}/stat").read_text()
        ticks = int(raw[raw.rfind(")")+2:].split()[19])
        atomic(root/"child_process.json", {"pid": process.pid, "start_ticks": ticks, "command": job["command"],
                                           "job_sha256": sha(job_path), "timeout_seconds": job["timeout_seconds"]})
        try:
            code = process.wait(timeout=job["timeout_seconds"])
        except subprocess.TimeoutExpired:
            timed_out = True
            # Only this supervisor's exact owned child/session is stopped.
            os.killpg(process.pid, signal.SIGTERM)
            try:
                code = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
    atomic(root/"terminal.json", {"native_returncode_observed": True, "returncode": code, "timed_out": timed_out,
                                  "seconds": time.monotonic()-started, "job_sha256": sha(job_path),
                                  "output_log_sha256": sha(root/"output.log"), "command": job["command"]})


if __name__ == "__main__":
    main()
