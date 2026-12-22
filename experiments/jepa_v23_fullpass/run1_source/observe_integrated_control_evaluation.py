"""Arm one validation-selected stenosis-control evaluation after training ends.

The controller never trains/selects using test outcomes. A stable kernel flock
prevents duplicate controllers. Each child has a detached supervisor preserving
observed native return codes, source/data guards, deadlines and failure logs.
The GPU stage reuses only missing per-study commits from one fixed prediction
matrix; no repeated model variants, input refill, averaging or goal certification.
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
import time

import numpy as np
import pandas as pd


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


def alive(record):
    try:
        raw = Path(f"/proc/{record['pid']}/stat").read_text()
        fields = raw[raw.rfind(")")+2:].split()
        return fields[0] != "Z" and int(fields[19]) == record["start_ticks"]
    except (OSError, ValueError, KeyError):
        return False


def literal_cases(manifest):
    return [{"StudyInstanceUID": str(c["StudyInstanceUID"]), "FileNames": c["FileNames"]} for c in manifest["studies"]]


def verify_matrix(predictions, manifest_path, expected_cases, expected_checkpoint=None):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("state") != "complete" or literal_cases(manifest) != expected_cases:
        raise ValueError("Complete prediction artifact does not contain the exact fixed raw bags")
    if sha(predictions) != manifest["runtime"]["predictions_sha256"]:
        raise ValueError("Complete prediction bytes differ from the committed manifest")
    if expected_checkpoint and manifest["checkpoint_sha256"] != expected_checkpoint:
        raise ValueError("Prediction checkpoint differs from the validation-only lock")
    table = pd.read_parquet(predictions)
    if table.index.has_duplicates or set(table.index.astype(str)) != {c["StudyInstanceUID"] for c in expected_cases}:
        raise ValueError("Prediction matrix lacks full unique fixed-cohort coverage")
    severity = [c for c in table if c.endswith("_sev")]
    if len(severity) != 18 or not all(c[:-4]+"_bin" in table for c in severity):
        raise ValueError("Prediction matrix does not have all18 paired severity/probability outputs")
    required = severity+[c[:-4]+"_bin" for c in severity]
    if not np.isfinite(table[required].to_numpy(float)).all():
        raise ValueError("Prediction matrix contains nonfinite required outputs")
    if expected_checkpoint:
        audit = pd.read_csv(Path(predictions).parent/"test_pass_audit.csv")
        if (audit.StudyInstanceUID.astype(str).tolist() != [c["StudyInstanceUID"] for c in expected_cases]
                or not audit.measured_encoder_calls.isin([1, 2]).all()
                or not audit.encoder_passes.eq(audit.measured_encoder_calls).all()):
            raise ValueError("Actual per-study encoder calls/order do not verify the <=2 budget")
    return manifest


def verify_smoke(config):
    root = Path(config["smoke"])
    terminal = json.loads((root/"terminal_receipt.json").read_text())
    manifest = json.loads((root/"outputs/manifest.json").read_text())
    audit = pd.read_csv(root/"outputs/train_pass_audit.csv")
    if (terminal["returncode"] != 0 or terminal["seconds"] > 300 or manifest["state"] != "complete"
            or manifest["split"] != "train" or not manifest["engineering_smoke_only"] or manifest["selection_lock_used"]
            or manifest["protocol_sha256"] != config["protocol_sha256"] or len(audit) not in (3, 4)
            or audit.measured_encoder_calls.gt(2).any() or not audit.full_views.eq(12).any()
            or audit.peak_allocated_gib.max() > 8):
        raise ValueError("Required bounded TRAIN-only frontend smoke did not pass")


def producer_ready(config):
    root = Path(config["producer_run"])
    process = json.loads((root/"process.json").read_text())
    if alive(process):
        return False, "training worker is alive"
    pointer = json.loads((root/"resume_state.json").read_text())
    if pointer.get("phase") != "complete" or pointer.get("epoch") != 3:
        return False, "producer has not committed all three epochs"
    finalizer = json.loads((root/"finalization_observer/process.json").read_text())
    if (finalizer.get("training_pid"), finalizer.get("training_start_ticks")) != (process["pid"], process["start_ticks"]):
        return False, "finalizer is not bound to the latest exact worker"
    state = json.loads((root/"finalization_observer_state.json").read_text())
    if state.get("state") != "reporting_complete":
        return False, "strict finalization/artifact checks have not completed"
    if json.loads((root/"manifest.json").read_text()).get("state") != "complete":
        return False, "selected validation outputs are not complete"
    return True, "all epochs and strict finalizer completed"


def safe_cuda3(config):
    producer = json.loads((Path(config["producer_run"])/"process.json").read_text())
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    if str(producer["pid"]) in {s.strip() for s in rows.splitlines()}:
        return False
    free = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return float(free.strip()) >= 10*1024  # allocator8GiB plus CUDA overhead


def managed_command(config, name, command, timeout_seconds):
    root = Path(config["out"])/"jobs"/name
    root.mkdir(parents=True, exist_ok=True)
    job_path = root/"job.json"
    job = {"command": command, "cwd": config["source"], "timeout_seconds": timeout_seconds,
           "environment": {"PYTHONPATH": config["source"], "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
                           "MKL_NUM_THREADS": "4", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
           "file_guards": config["file_guards"]}
    if not job_path.exists():
        atomic(job_path, job)
        with (root/"supervisor.log").open("a") as log:
            process = subprocess.Popen([sys.executable, str(Path(config["source"])/"run_frozen_control_command.py"), "--job", str(job_path)],
                                       cwd=config["source"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        raw = Path(f"/proc/{process.pid}/stat").read_text()
        ticks = int(raw[raw.rfind(")")+2:].split()[19])
        atomic(root/"supervisor_process.json", {"pid": process.pid, "start_ticks": ticks, "job_sha256": sha(job_path)})
    elif json.loads(job_path.read_text()) != job:
        raise ValueError("A managed command's immutable configuration changed")
    terminal = root/"terminal.json"
    while not terminal.exists():
        supervisor = root/"supervisor_process.json"
        if not supervisor.exists() or not alive(json.loads(supervisor.read_text())):
            raise RuntimeError("Managed supervisor ended without an observed native terminal receipt; never infer success or silently rerun")
        atomic(Path(config["out"])/"state.json", {"state": "waiting_for_child", "stage": name,
               "supervisor": json.loads(supervisor.read_text()), "child": json.loads((root/"child_process.json").read_text()) if (root/"child_process.json").exists() else None,
               "combined_goal_certified": False})
        time.sleep(15)
    result = json.loads(terminal.read_text())
    if result["job_sha256"] != sha(job_path) or not result["native_returncode_observed"]:
        raise ValueError("Managed child receipt differs from its frozen command")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    args = parser.parse_args()
    if sha(args.config) != args.expected_config_sha256:
        raise ValueError("Detached observer configuration bytes changed")
    config = json.loads(Path(args.config).read_text())
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    with (out/"controller.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for path, expected in config["file_guards"].items():
                if sha(path) != expected:
                    raise ValueError("Frozen controller/source/protocol/baseline bytes changed")
            verify_smoke(config)
            bags = literal_cases(json.loads(Path(config["raw_bags"]).read_text()))
            for baseline in config["baselines"].values():
                verify_matrix(baseline["predictions"], baseline["manifest"], bags)
            while True:
                ready, reason = producer_ready(config)
                if ready and safe_cuda3(config):
                    break
                atomic(out/"state.json", {"state": "awaiting_training_and_finalizer", "reason": reason,
                       "test_inference_started": False, "checkpoint_selected": False, "combined_goal_certified": False})
                time.sleep(30)
            if sha(args.config) != args.expected_config_sha256:
                raise ValueError("Observer configuration changed while waiting for training")
            protocol = json.loads(Path(config["protocol"]).read_text())
            entrypoint = protocol["entrypoint"]
            selection_path = out/"validation_selection.json"
            select = managed_command(config, "selection", [sys.executable, entrypoint, "lock-selection", "--protocol", config["protocol"], "--out", str(selection_path)], 300)
            if select["returncode"]:
                raise RuntimeError("Validation-only selection lock failed; no test inference launched")
            selection = json.loads(selection_path.read_text())
            prediction_root = out/"predictions"
            prediction_path, manifest_path = prediction_root/"test_predictions.parquet", prediction_root/"manifest.json"
            command = [sys.executable, entrypoint, "predict", "--protocol", config["protocol"], "--selection-lock", str(selection_path),
                       "--out", str(prediction_root), "--device", "cuda:3", "--workers", "4", "--wandb"]
            spent, completed = 0., False
            for attempt in range(2):
                # One matrix/one selected checkpoint; exact per-study commits
                # skip already completed inputs if a bounded recovery is needed.
                remaining = 10800-spent
                if remaining < 60:
                    break
                result = managed_command(config, f"inference_{attempt:02d}", command, int(remaining))
                spent += result["seconds"]
                if result["returncode"] == 0:
                    verify_matrix(prediction_path, manifest_path, bags, selection["selected"]["checkpoint_sha256"])
                    completed = True
                    break
                failures = sorted(prediction_root.glob("failure_*.json"))
                latest = json.loads(failures[-1].read_text()) if failures else {}
                error = latest.get("error", "")
                if "OutOfMemory" in error or "Unreadable video" in error or "changed" in error or "corrupt" in error:
                    raise RuntimeError("Control inference failed a memory/data/integrity guard; review is required, no cohort/input changes or automatic retry")
                if result["timed_out"]:
                    break
            if not completed:
                raise RuntimeError("One fixed prediction matrix did not complete within its total3h bounded recovery budget")
            benchmark = [sys.executable, str(Path(config["source"])/"benchmark_study.py")]
            models = {**config["baselines"], "integrated_v2_control": {"predictions": str(prediction_path), "manifest": str(manifest_path)}}
            for name, model in models.items():
                benchmark += ["--model", f"{name}={model['predictions']}", "--manifest", f"{name}={model['manifest']}"]
            comparison_root = out/"canonical_comparison"
            benchmark += ["--study-manifest", config["raw_bags"], "--cohort-manifest", config["canonical_cohort"],
                          "--cohort-sha256", config["canonical_cohort_sha256"], "--out", str(comparison_root),
                          "--bootstrap", "1000", "--seed", "0", "--protocol-name", "canonical raw stenosis control", "--wandb"]
            result = managed_command(config, "canonical_comparison", benchmark, 3600)
            if result["returncode"]:
                raise RuntimeError("Canonical comparison failed; keep complete predictions unchanged")
            summary = json.loads((comparison_root/"summary.json").read_text())
            if not summary["input_protocol_audit"]["same_raw_video_bags_verified"]:
                raise ValueError("Canonical comparison did not verify actual matched input bags")
            atomic(out/"state.json", {"state": "stenosis_control_evaluation_complete", "selected_checkpoint": selection["selected"],
                   "prediction_sha256": sha(prediction_path), "canonical_summary_sha256": sha(comparison_root/"summary.json"),
                   "inference_WandB": (prediction_root/"wandb_url.txt").read_text().strip(), "comparison_WandB": summary.get("wandb_url"),
                   "one_fixed_prediction_matrix": True, "inference_seconds_total_including_recovery": spent,
                   "combined_goal_certified": False, "target_gates_claimed": False})
        except BaseException as exc:
            atomic(out/"failure_receipt.json", {"state": "requires_recovery_or_review", "error": repr(exc),
                   "no_test_based_reselection": True, "completed_per_study_outputs_preserved": True, "combined_goal_certified": False})
            raise


if __name__ == "__main__":
    main()
