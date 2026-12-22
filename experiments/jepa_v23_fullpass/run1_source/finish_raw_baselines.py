"""Watch the two existing raw baseline jobs and evaluate their committed results.

This observer never starts, stops or retries inference. It requires the original
process identities to terminate and both completed manifests to match the exact
frozen study coverage and prediction bytes before starting the CPU comparison.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

from experiment_protocol import file_sha256, write_json_atomic
from finish_mil5 import identity


def verify_completed(directory, expected_studies):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("state") != "complete":
        raise RuntimeError(f"{directory.name}: inference manifest is not complete")
    prediction = directory / "test_predictions.parquet"
    digest = file_sha256(prediction)
    if digest != manifest.get("runtime", {}).get("predictions_sha256"):
        raise RuntimeError(f"{directory.name}: completed prediction hash mismatch")
    frame = pd.read_parquet(prediction)
    studies = frame.StudyInstanceUID if "StudyInstanceUID" in frame else frame.index
    if len(studies) != len(set(studies)) or set(studies) != expected_studies:
        raise RuntimeError(f"{directory.name}: incomplete or duplicate frozen study coverage")
    return {"studies": len(studies), "predictions_sha256": digest,
            "completed_manifest_sha256": file_sha256(directory / "manifest.json")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clip-pid", type=int, required=True)
    p.add_argument("--ej-pid", type=int, required=True)
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--ej-dir", type=Path, required=True)
    p.add_argument("--study-manifest", type=Path, required=True)
    p.add_argument("--cohort-manifest", type=Path, required=True)
    p.add_argument("--cohort-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    state_path = a.out.with_name(a.out.name + "_watch.json")
    lock = state_path.with_suffix(".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = {"study_manifest_sha256": file_sha256(a.study_manifest),
                "canonical_cohort_sha256": a.cohort_sha256,
                "clip_dir": str(a.clip_dir.resolve()), "ej_dir": str(a.ej_dir.resolve())}
    if (a.out / "summary.json").exists():
        raise FileExistsError("Completed comparison exists; do not evaluate it twice")
    if a.resume:
        prior = json.loads(state_path.read_text())
        if prior.get("status") != "watching" or prior.get("protocol") != protocol:
            raise ValueError("Only an unchanged stopped observer may resume")
        records = prior["jobs"]
        if [r["pid"] for r in records] != [a.clip_pid, a.ej_pid]:
            raise ValueError("Original inference process identities changed")
    else:
        if state_path.exists():
            raise FileExistsError("Observer state already exists; inspect it before resuming")
        records = []
        for name, pid in (("clip", a.clip_pid), ("echojepa", a.ej_pid)):
            actual = identity(pid)
            if actual is None or "reinfer_" not in actual["command"]:
                raise ValueError(f"{name}: expected original inference process is not live")
            records.append({"name": name, "pid": pid, **actual})
    observer = {"pid": os.getpid(), "start_ticks": identity(os.getpid())["start_ticks"]}
    def save(status, **fields):
        write_json_atomic(state_path, {"status": status, "observer": observer,
                                      "protocol": protocol, "jobs": records, **fields})
    print("Watching existing raw baseline processes", [r["pid"] for r in records], flush=True)
    while True:
        for record in records:
            actual = identity(record["pid"])
            record["live"] = bool(actual and actual["start_ticks"] == record["start_ticks"] and actual["state"] != "Z")
        save("watching", observed_at=time.time())
        if not any(r["live"] for r in records):
            break
        time.sleep(30)
    try:
        if file_sha256(a.study_manifest) != protocol["study_manifest_sha256"]:
            raise RuntimeError("Frozen input manifest changed during inference")
        expected = {r["StudyInstanceUID"] for r in json.loads(a.study_manifest.read_text())["studies"]}
        evidence = {"clip": verify_completed(a.clip_dir, expected), "echojepa": verify_completed(a.ej_dir, expected)}
    except Exception as exc:
        save("needs_inspection", error=str(exc))
        raise
    save("evaluating", completion_evidence=evidence,
         exit_status_note="Non-parent observer cannot reap exit codes; complete committed manifests, coverage and hashes verified")
    command = [sys.executable, "-u", "benchmark_study.py",
               "--model", f"echojepa={a.ej_dir / 'test_predictions.parquet'}",
               "--model", f"clip={a.clip_dir / 'test_predictions.parquet'}",
               "--manifest", f"echojepa={a.ej_dir / 'manifest.json'}",
               "--manifest", f"clip={a.clip_dir / 'manifest.json'}",
               "--study-manifest", str(a.study_manifest), "--cohort-manifest", str(a.cohort_manifest),
               "--cohort-sha256", a.cohort_sha256, "--out", str(a.out),
               "--protocol-name", "canonical-readable-raw-diagnostic-baselines", "--bootstrap", "1000", "--wandb"]
    result = subprocess.run(command)
    save("complete" if result.returncode == 0 else "evaluation_failed",
         completion_evidence=evidence, evaluation_exit=result.returncode)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
