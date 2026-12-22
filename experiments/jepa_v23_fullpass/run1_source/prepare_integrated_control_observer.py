"""Freeze and optionally arm the already-authorized delayed control evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from observe_integrated_control_evaluation import atomic, literal_cases, sha, verify_matrix, verify_smoke

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--smoke", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    protocol_path, out, smoke = Path(args.protocol).resolve(), Path(args.out).resolve(), Path(args.smoke).resolve()
    if (out/"config.json").exists():
        raise FileExistsError("Observer source/configuration is immutable; recover its exact stored command")
    protocol = json.loads(protocol_path.read_text())
    raw_bags = Path(protocol["raw_bags"])
    cases = literal_cases(json.loads(raw_bags.read_text()))
    baselines = {}
    for name, directory in (("clip_raw", "clip_raw_diagnostic_cap12"), ("echojepa_raw", "ej_ft_raw_diagnostic_cap12")):
        root = HERE.parent/"audit_20261029"/directory
        predictions, manifest = root/"test_predictions.parquet", root/"manifest.json"
        verify_matrix(predictions, manifest, cases)
        baselines[name] = {"predictions": str(predictions), "manifest": str(manifest)}
    out.mkdir(parents=True, exist_ok=True)
    source = out/"source"
    source.mkdir()
    for name in ("observe_integrated_control_evaluation.py", "run_frozen_control_command.py", "benchmark_study.py", "evaluate_study.py", "experiment_protocol.py"):
        shutil.copy2(HERE/name, source/name)
    source_guards = {str(p):sha(p) for p in sorted(source.glob("*.py"))}
    producer = Path(protocol["producer_run"])
    training = json.loads((producer/"run_config.json").read_text())
    canonical = Path(training["cohort_manifest"])
    guards = {str(protocol_path):sha(protocol_path), protocol["entrypoint"]:protocol["entrypoint_sha256"],
              str(raw_bags):protocol["raw_bags_sha256"], str(canonical):protocol["canonical_cohort_sha256"],
              str(producer/"run_config.json"):protocol["producer_run_config_sha256"],
              str(smoke/"terminal_receipt.json"):sha(smoke/"terminal_receipt.json"),
              str(smoke/"outputs/manifest.json"):sha(smoke/"outputs/manifest.json"),
              str(smoke/"outputs/train_predictions.parquet"):sha(smoke/"outputs/train_predictions.parquet"),
              str(smoke/"outputs/train_pass_audit.csv"):sha(smoke/"outputs/train_pass_audit.csv"), **source_guards}
    input_source = json.loads(raw_bags.read_text())
    guards[input_source["source_metadata"]] = protocol["authoritative_metadata_sha256"]
    for model in baselines.values():
        guards.update({model["predictions"]:sha(model["predictions"]), model["manifest"]:sha(model["manifest"])})
    config = {"schema": "deepcoro.delayed_stenosis_control.v1", "out": str(out), "source": str(source),
              "protocol": str(protocol_path), "protocol_sha256": protocol["protocol_sha256"], "smoke": str(smoke),
              "producer_run": str(producer), "canonical_cohort": str(canonical),
              "canonical_cohort_sha256": protocol["canonical_cohort_sha256"], "raw_bags": str(raw_bags),
              "baselines": baselines, "file_guards": guards, "GPU": "cuda:3 only after producer exits", "allocator_cap_gib": 8,
              "total_prediction_recovery_budget_seconds": 10800, "max_prediction_attempts": 2,
              "fixed_prediction_matrices": 1, "experiment_role": "stenosis_control", "combined_goal_certified": False,
              "authorization": "Root authorized delayed validation-only lock,one fixed raw control matrix with bounded per-study recovery,and canonical benchmark after bounded TRAIN smoke passed"}
    verify_smoke(config)
    config_path = out/"config.json"
    atomic(config_path, config)
    command = [sys.executable, str(source/"observe_integrated_control_evaluation.py"), "--config", str(config_path),
               "--expected-config-sha256", sha(config_path)]
    atomic(out/"preparation.json", {"state": "prepared", "config_sha256": sha(config_path), "source_hashes": source_guards,
                                   "command": command, "test_inference_started": False, "checkpoint_selected": False,
                                   "combined_goal_certified": False})
    if args.launch:
        environment = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with (out/"observer.log").open("a") as log:
            process = subprocess.Popen(command, cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        raw = Path(f"/proc/{process.pid}/stat").read_text()
        ticks = int(raw[raw.rfind(")")+2:].split()[19])
        atomic(out/"process.json", {"pid": process.pid, "start_ticks": ticks, "command": command,
                                   "config_sha256": sha(config_path), "log": str(out/"observer.log"),
                                   "runtime_environment": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
                                   "test_inference_started_at_launch": False, "combined_goal_certified": False})
        print(json.dumps(json.loads((out/"process.json").read_text()), indent=2), flush=True)
    else:
        print(json.dumps({"prepared": str(out), "launched": False}), flush=True)


if __name__ == "__main__":
    main()
