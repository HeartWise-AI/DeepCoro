"""Supervise the root-authorized five-minute immutable strict smoke only."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from physiology_raw_protocol_v2 import sha, write_json


def ticks(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def main():
    out = Path("physiology_strict_smoke_v1").resolve()
    plan = json.loads((out / "launch_plan.json").read_text())
    if (out / "process.json").exists():
        raise RuntimeError("Do not duplicate the authorized smoke")
    snapshot = Path(plan["snapshot"])
    assert sha(out / "execution_source_hashes.json") == plan["source_hashes_sha256"]
    assert all(sha(snapshot / p) == h for p, h in json.loads((out / "execution_source_hashes.json").read_text()).items())
    assert sha(plan["command"][plan["command"].index("--checkpoint")+1]) == plan["input_protocol"]["initial_bundle_sha256"]
    for key, filename in (("train_rows_sha256", "train_studies.parquet"), ("inner_val_rows_sha256", "select_studies.parquet")):
        assert sha(out / "inputs" / filename) == plan["input_protocol"][key]
    free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
    if free < (16+2)*1024:
        raise RuntimeError("Insufficient immediate capacity for approved cap16 plus physical headroom")
    preserve = {str(pid): ticks(pid) for pid in (1509572, 1809325, 2933056)}
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(snapshot / "step3"), str(snapshot / "echojepa")])
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "4"
    state = dict(status="running", supervisor_pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
                 command=plan["command"], immediate_cuda0_free_mib=free, cuda_cap_gib=16,
                 wall_budget_seconds=300, preservation_start_ticks=preserve,
                 source_snapshot_sha256=plan["source_hashes_sha256"], long_cv_launched=False,
                 model_accuracy_claimed=False)
    start = time.monotonic()
    with open(out / "process.log", "w") as log:
        child = subprocess.Popen(plan["command"], stdout=log, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
        state["pid"] = child.pid
        write_json(out / "process.json", state)
        try:
            code = child.wait(timeout=300)
            state.update(status="complete" if code == 0 else "failed", exit_code=code)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            state.update(status="failed", reason="approved five-minute wall budget exceeded", exit_code=child.returncode)
    state.update(wall_seconds=time.monotonic()-start, ended_utc=datetime.now(timezone.utc).isoformat(),
                 preserved_original_processes=all(ticks(int(pid)) == original for pid, original in preserve.items()))
    if (out / "fit/wandb_url.txt").exists():
        state["wandb"] = (out / "fit/wandb_url.txt").read_text().strip()
    write_json(out / "process.json", state)
    print(json.dumps(state, indent=2), flush=True)
    if state["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
