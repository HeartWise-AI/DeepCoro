"""Read-only proof that a specific allocator recovery passed its failure interval."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for value in iter(lambda:stream.read(8 << 20), b""):
            h.update(value)
    return h.hexdigest()


def atomic(path, value):
    temporary = Path(str(path)+".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n")
    temporary.replace(path)


def alive(pid, ticks):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        fields = raw[raw.rfind(")")+2:].split()
        return fields[0] != "Z" and int(fields[19]) == ticks
    except (OSError, ValueError):
        return False


def verify_commit(out, pointer, config):
    path = out/pointer["file"]
    if sha(path) != pointer["sha256"]:
        raise ValueError("Committed recovery state bytes do not match their pointer")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    progress = payload["progress"]
    if progress.get("pending_graphs", 0) or progress.get("optimizer_accumulated_studies", 0):
        raise ValueError("Recovered state was not saved at a complete optimizer boundary")
    if payload["bindings"]["source_snapshot_sha256"] != config["source_snapshot_sha256"]:
        raise ValueError("Recovery source binding changed")
    expected_config = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if payload["bindings"]["configuration_sha256"] != expected_config:
        raise ValueError("Recovery model/data/order/optimizer configuration changed")
    plan = json.loads(Path(config["sampling_plan"]).read_text())["study_uids_by_epoch"][0]
    first_epoch = [r for r in progress["timings"] if r["epoch"] == 0]
    if len(first_epoch) < 500 or [r["uid"] for r in first_epoch] != plan[:len(first_epoch)]:
        raise ValueError("Recovered committed study order differs from the frozen sampling plan")
    rng = payload["rng"]
    if not {"torch_cpu", "torch_cuda_selected", "numpy_legacy", "python", "mask_generator"}.issubset(rng):
        raise ValueError("Recovery checkpoint omits required random states")
    optimizer_states = payload["optimizer"]["state"]
    steps = [float(state["step"]) for state in optimizer_states.values() if "step" in state]
    if not steps or min(steps) <= 0:
        raise ValueError("Recovered checkpoint has no completed AdamW parameter updates")
    return {"committed_epoch0_study_visits": len(first_epoch), "optimizer_state_parameter_count": len(optimizer_states),
            "minimum_parameter_optimizer_step": min(steps), "maximum_parameter_optimizer_step": max(steps),
            "peak_torch_allocated_gib": max(r["peak_allocated_gib"] for r in first_epoch),
            "checkpoint_sha256": pointer["sha256"], "exact_order_verified": True,
            "complete_optimizer_boundary_verified": True, "all_RNG_states_present": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    process = json.loads((out/"process.json").read_text())
    config = json.loads((out/"run_config.json").read_text())
    log_offset = (out/"attempts/attempt_00_oom/training.log").stat().st_size
    while True:
        raw = (out/"training.log").read_bytes()[log_offset:].decode(errors="replace")
        events = []
        for line in raw.splitlines():
            if line.startswith('{"train/epoch"'):
                events.append(json.loads(line))
        latest = events[-1] if events else None
        pointer = json.loads((out/"resume_state.json").read_text())
        status = {"state": "waiting_for_committed_recovery", "worker_pid": process["pid"], "worker_start_ticks": process["start_ticks"],
                  "failed_interval_passed": bool(latest and latest["train/study_position"] >= 250),
                  "latest_recovery_training_event": latest, "resume_pointer": pointer,
                  "original_OOM_evidence": str(out/"attempts/attempt_00_oom/failure.json"),
                  "uncommitted_original_visits_retained": False, "memory_cap_gib": config["training"]["memory_gb"]}
        if pointer["sequence"] > 0 and (pointer["epoch"] > 0 or pointer["next_study"] >= 500):
            status.update(verify_commit(out, pointer, config), state="recovery_commit_verified", failed_interval_passed=True)
            atomic(out/"recovery_observer_state.json", status)
            print(json.dumps(status, indent=2), flush=True)
            return
        if not alive(process["pid"], process["start_ticks"]):
            status.update(state="recovery_failed_before_commit", active_failure=json.loads((out/"failure.json").read_text()))
            atomic(out/"recovery_observer_state.json", status)
            raise RuntimeError("Exact recovery worker terminated before its first committed periodic state")
        atomic(out/"recovery_observer_state.json", status)
        time.sleep(30)


if __name__ == "__main__":
    main()
